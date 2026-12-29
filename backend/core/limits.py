"""In-memory sliding-window rate limits and audio duration/size guards."""

import io
import os
import time
import wave
from collections import deque
from collections.abc import Callable

from fastapi import HTTPException, Request


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


MAX_MESSAGE_CHARS = _env_int("MAX_MESSAGE_CHARS", 8000)
MAX_AUDIO_SECONDS = _env_int("MAX_AUDIO_SECONDS", 60)
MAX_AUDIO_BYTES = max(2_500_000, MAX_AUDIO_SECONDS * 42_000)
MAX_AUDIO_BASE64_CHARS = (MAX_AUDIO_BYTES * 4) // 3 + 64
CHAT_RATE_LIMITS = (
    (_env_int("CHAT_RATE_LIMIT_10M", 60), 10 * 60),
    (_env_int("CHAT_RATE_LIMIT_24H", 400), 24 * 60 * 60),
)
TRANSCRIBE_RATE_LIMITS = (
    (_env_int("TRANSCRIBE_RATE_LIMIT_10M", 30), 10 * 60),
    (_env_int("TRANSCRIBE_RATE_LIMIT_24H", 150), 24 * 60 * 60),
)


class RateLimiter:
    def __init__(
        self,
        limits: tuple[tuple[int, int], ...],
        clock: Callable[[], float] = time.monotonic,
    ):
        self._limits = limits
        self._longest_window = max(window for _, window in limits)
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}

    def check(self, key: str) -> int | None:
        now = self._clock()
        hits = self._hits.setdefault(key, deque())
        while hits and now - hits[0] >= self._longest_window:
            hits.popleft()
        for limit, window in self._limits:
            recent = [hit for hit in hits if now - hit < window]
            if len(recent) >= limit:
                return max(1, int(recent[-limit] + window - now) + 1)
        hits.append(now)
        return None


chat_rate_limiter = RateLimiter(CHAT_RATE_LIMITS)
transcribe_rate_limiter = RateLimiter(TRANSCRIBE_RATE_LIMITS)


def client_key(request: Request) -> str:
    if address := request.headers.get("cf-connecting-ip"):
        return address
    return request.client.host if request.client else "unknown"


async def enforce_chat_rate_limit(request: Request) -> None:
    retry_after = chat_rate_limiter.check(client_key(request))
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many messages. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )


async def enforce_transcribe_rate_limit(request: Request) -> None:
    retry_after = transcribe_rate_limiter.check(client_key(request))
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many voice requests. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )


def validate_audio_bytes(raw: bytes, audio_format: str) -> None:
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio clip.")
    if len(raw) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Audio exceeds the {MAX_AUDIO_SECONDS}-second size limit.",
        )
    if audio_format == "wav":
        try:
            with wave.open(io.BytesIO(raw), "rb") as wf:
                rate = wf.getframerate()
                frames = wf.getnframes()
        except (wave.Error, EOFError) as exc:
            raise HTTPException(status_code=400, detail="Invalid WAV audio.") from exc
        if rate <= 0:
            raise HTTPException(status_code=400, detail="Invalid WAV sample rate.")
        if frames / rate > MAX_AUDIO_SECONDS + 0.5:
            raise HTTPException(
                status_code=413,
                detail=f"Audio clip exceeds {MAX_AUDIO_SECONDS} seconds.",
            )
