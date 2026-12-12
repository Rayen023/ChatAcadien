"""API integration tests for ChatAcadien FastAPI routes and core primitives."""

from fastapi.testclient import TestClient

from backend.core.sse import TurnRegistry
from backend.domain.tools import format_brave_results
from backend.main import app


def test_health_endpoints():
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}

    legacy = client.get("/_stcore/health")
    assert legacy.status_code == 200
    assert legacy.text == "ok"


def test_unknown_api_route_returns_json_404():
    client = TestClient(app)
    resp = client.get("/api/does-not-exist")
    assert resp.status_code == 404
    assert "Unknown API route" in resp.json()["detail"]


def test_chat_mock_streaming(monkeypatch):
    monkeypatch.setenv("CHAT_MOCK_AGENT", "1")
    monkeypatch.setenv("CHAT_DISABLE_LOGGING", "1")
    client = TestClient(app)

    with client.stream(
        "POST",
        "/api/chat",
        json={
            "turn_id": "turn-mock-1",
            "message": "Qui sont les LeBlanc ?",
            "language": "fr",
        },
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = "".join(resp.iter_text())

    assert "event: message.start" in body
    assert "event: status" in body
    assert "event: text.delta" in body
    assert "event: message.end" in body


def test_duplicate_active_turn_rejected(monkeypatch):
    from backend.domain.routes import turn_registry

    monkeypatch.setenv("CHAT_MOCK_AGENT", "1")
    monkeypatch.setenv("CHAT_DISABLE_LOGGING", "1")
    client = TestClient(app)

    assert turn_registry.acquire("dup-turn-1") is True
    try:
        resp = client.post(
            "/api/chat",
            json={"turn_id": "dup-turn-1", "message": "Bonjour"},
        )
        assert resp.status_code == 409
    finally:
        turn_registry.release("dup-turn-1")


def test_turn_registry_lifecycle():
    reg = TurnRegistry()
    assert reg.acquire("t1") is True
    assert reg.acquire("t1") is False
    assert "t1" in reg
    reg.release("t1")
    assert "t1" not in reg
    assert reg.acquire("t1") is True


def test_format_brave_results():
    formatted = format_brave_results(
        [
            {
                "title": "CEAAC",
                "url": "https://www.umoncton.ca/ceaac",
                "description": "Archives acadiennes",
            }
        ]
    )
    assert '"title": "CEAAC"' in formatted
    assert '"link": "https://www.umoncton.ca/ceaac"' in formatted
    assert '"snippet": "Archives acadiennes"' in formatted


def test_chat_validation_error():
    client = TestClient(app)
    resp = client.post(
        "/api/chat",
        json={"turn_id": "t1", "message": ""},
    )
    assert resp.status_code == 422


def test_feedback_endpoint_with_logging_disabled(monkeypatch):
    monkeypatch.setenv("CHAT_DISABLE_LOGGING", "1")
    client = TestClient(app)
    resp = client.post(
        "/api/feedback",
        json={
            "messages": [
                {"role": "user", "content": "Bonjour"},
                {"role": "assistant", "content": "Bonjour!"},
            ],
            "feedback_msg": "Test feedback",
        },
    )
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}


def test_serves_built_index_html():
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
