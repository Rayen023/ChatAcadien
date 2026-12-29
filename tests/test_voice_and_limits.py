import base64
import io
import json
import wave
from functools import partial
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from backend.core.limits import RateLimiter
from backend.core.llm import get_chat_model, get_fallback_reasoning_effort
from backend.main import app


def _make_wav_base64(duration_seconds: float, sample_rate: int = 16000) -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(sample_rate * duration_seconds))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_transcribe_rejects_audio_over_60_seconds(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    with TestClient(app) as client:
        resp = client.post(
            "/api/transcribe",
            json={"audio_base64": _make_wav_base64(61.0), "format": "wav"},
        )
    assert resp.status_code == 413


def test_transcribe_falls_back_to_qwen(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.delenv("ASR_MODEL", raising=False)
    monkeypatch.delenv("ASR_FALLBACK_MODEL", raising=False)
    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_models.append(json.loads(request.content)["model"])
        if len(seen_models) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"text": "bonjour"})

    transport = httpx.MockTransport(handler)
    wav = _make_wav_base64(0.5)
    with (
        patch(
            "backend.core.limits.transcribe_rate_limiter",
            RateLimiter(((10, 60),)),
        ),
        patch(
            "backend.core.transcription.httpx.AsyncClient",
            new=partial(httpx.AsyncClient, transport=transport),
        ),
        TestClient(app) as client,
    ):
        resp = client.post(
            "/api/transcribe", json={"audio_base64": wav, "format": "wav"}
        )

    assert resp.status_code == 200
    assert resp.json() == {"text": "bonjour"}
    assert seen_models == [
        "cohere/transcribe-2-nano",
        "qwen/qwen-audio-3.1-asr-flash",
    ]


def test_transcribe_rate_limit(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, json={"text": "ok"})
    )
    wav = _make_wav_base64(0.3)
    with (
        patch(
            "backend.core.limits.transcribe_rate_limiter",
            RateLimiter(((1, 60),)),
        ),
        patch(
            "backend.core.transcription.httpx.AsyncClient",
            new=partial(httpx.AsyncClient, transport=transport),
        ),
        TestClient(app) as client,
    ):
        r1 = client.post(
            "/api/transcribe",
            json={"audio_base64": wav, "format": "wav"},
            headers={"CF-Connecting-IP": "9.9.9.9"},
        )
        r2 = client.post(
            "/api/transcribe",
            json={"audio_base64": wav, "format": "wav"},
            headers={"CF-Connecting-IP": "9.9.9.9"},
        )
    assert (r1.status_code, r2.status_code) == (200, 429)
    assert "Retry-After" in r2.headers


def test_chat_model_supports_separate_fallback_reasoning(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("REASONING_EFFORT", "low")
    monkeypatch.setenv("FALLBACK_REASONING_EFFORT", "medium")
    get_chat_model.cache_clear()
    primary = get_chat_model(model="~deepseek/deepseek-flash-latest")
    backup = get_chat_model(
        model="meta/muse-ember-1.1",
        reasoning_effort=get_fallback_reasoning_effort(),
    )
    assert primary.extra_body == {"reasoning": {"effort": "low"}}
    assert backup.extra_body == {"reasoning": {"effort": "medium"}}
