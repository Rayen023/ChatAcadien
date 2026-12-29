"""OpenRouter audio transcription helper with primary and fallback ASR models."""

import base64
import binascii
import logging

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, Field

from backend.core.config import get_env_str
from backend.core.limits import MAX_AUDIO_BASE64_CHARS, validate_audio_bytes
from backend.core.llm import OPENROUTER_DEFAULT_BASE_URL

logger = logging.getLogger(__name__)

DEFAULT_ASR_MODEL = "cohere/transcribe-2-nano"
DEFAULT_ASR_FALLBACK_MODEL = "qwen/qwen-audio-3.1-asr-flash"
ALLOWED_AUDIO_FORMATS = frozenset({"wav", "mp3", "ogg", "webm", "flac", "aac", "m4a"})
TRANSCRIBE_TIMEOUT_SECONDS = 45.0


class TranscribeRequest(BaseModel):
    audio_base64: str = Field(max_length=MAX_AUDIO_BASE64_CHARS)
    format: str = Field(default="wav", max_length=16)


class TranscribeResponse(BaseModel):
    text: str


def get_asr_models() -> tuple[str, ...]:
    primary = get_env_str("ASR_MODEL") or DEFAULT_ASR_MODEL
    fallback = get_env_str("ASR_FALLBACK_MODEL") or DEFAULT_ASR_FALLBACK_MODEL
    return tuple(dict.fromkeys(model for model in (primary, fallback) if model))


async def transcribe_audio_base64(audio_base64: str, audio_format: str = "wav") -> str:
    fmt = audio_format.strip().lower()
    if fmt not in ALLOWED_AUDIO_FORMATS:
        raise HTTPException(status_code=400, detail="Unsupported audio format.")

    try:
        raw = base64.b64decode(audio_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 audio.") from exc

    validate_audio_bytes(raw, fmt)

    api_key = get_env_str("OPENROUTER_API_KEY") or ""
    if not api_key:
        raise HTTPException(
            status_code=503, detail="Transcription service is not configured."
        )

    base_url = (
        get_env_str("OPENROUTER_BASE_URL") or OPENROUTER_DEFAULT_BASE_URL
    ).rstrip("/")
    url = f"{base_url}/audio/transcriptions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_error: Exception | None = None
    async with httpx.AsyncClient(timeout=TRANSCRIBE_TIMEOUT_SECONDS) as client:
        for model in get_asr_models():
            payload = {
                "model": model,
                "input_audio": {"data": audio_base64, "format": fmt},
            }
            try:
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
                text = data.get("text")
                if not isinstance(text, str):
                    raise ValueError("Missing text field in transcription response")
                return text.strip()
            except (httpx.HTTPError, ValueError) as exc:
                last_error = exc
                logger.warning(
                    "Transcription with %s failed (%s)", model, type(exc).__name__
                )

    raise HTTPException(
        status_code=502, detail="Audio transcription failed."
    ) from last_error
