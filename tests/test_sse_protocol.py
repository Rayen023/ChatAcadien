"""Unit tests for SSE formatting and stream_agent_events."""

from types import SimpleNamespace

import pytest

from backend.core.sse import format_sse
from backend.domain.agent import stream_agent_events


class FakeAgentExecutor:
    def __init__(self, events):
        self._events = events

    async def astream_events(self, agent_input, config=None, version=None):
        for item in self._events:
            yield item


def _parse_sse_frames(raw_frames: list[str]) -> list[tuple[str, str]]:
    parsed = []
    for frame in raw_frames:
        lines = frame.strip().split("\n")
        event_name = lines[0].removeprefix("event: ").strip()
        data = lines[1].removeprefix("data: ").strip()
        parsed.append((event_name, data))
    return parsed


@pytest.mark.asyncio
async def test_stream_agent_events_normal_and_tool_reset():
    events = [
        {"event": "on_chat_model_start", "name": "ChatOpenAI", "data": {}},
        {
            "event": "on_chat_model_stream",
            "data": {"chunk": SimpleNamespace(text="Avant outil", response_metadata={})},
        },
        {"event": "on_tool_start", "run_id": "r1", "data": {}},
        {"event": "on_tool_end", "run_id": "r1", "data": {}},
        {"event": "on_chat_model_start", "name": "ChatOpenAI", "data": {}},
        {
            "event": "on_chat_model_stream",
            "data": {"chunk": SimpleNamespace(text="Réponse finale", response_metadata={})},
        },
        {
            "event": "on_chain_end",
            "name": "chat_turn",
            "data": {"output": {"output": "Réponse finale"}},
        },
    ]

    async def never_disconnected():
        return False

    completed = []
    frames = [
        frame
        async for frame in stream_agent_events(
            FakeAgentExecutor(events),
            {"input": "test", "chat_history": []},
            turn_id="t1",
            conversation_id="c1",
            is_disconnected=never_disconnected,
            on_complete=completed.append,
        )
    ]

    parsed = _parse_sse_frames(frames)
    event_names = [name for name, _ in parsed]
    assert event_names == [
        "message.start",
        "status",
        "status",
        "text.delta",
        "status",
        "text.reset",
        "status",
        "text.delta",
        "message.end",
    ]
    assert completed == ["Réponse finale"]


@pytest.mark.asyncio
async def test_stream_agent_events_error_finish_reason():
    events = [
        {
            "event": "on_chat_model_stream",
            "data": {
                "chunk": SimpleNamespace(
                    text="", response_metadata={"finish_reason": "error"}
                )
            },
        }
    ]

    async def never_disconnected():
        return False

    frames = [
        frame
        async for frame in stream_agent_events(
            FakeAgentExecutor(events),
            {"input": "test", "chat_history": []},
            turn_id="t2",
            conversation_id="c2",
            is_disconnected=never_disconnected,
        )
    ]
    parsed = _parse_sse_frames(frames)
    assert parsed[-1][0] == "error"
    assert '"response_failed"' in parsed[-1][1]


@pytest.mark.asyncio
async def test_stream_agent_events_empty_response():
    events = [
        {
            "event": "on_chain_end",
            "name": "chat_turn",
            "data": {"output": {"output": "   "}},
        }
    ]

    async def never_disconnected():
        return False

    frames = [
        frame
        async for frame in stream_agent_events(
            FakeAgentExecutor(events),
            {"input": "test", "chat_history": []},
            turn_id="t3",
            conversation_id="c3",
            is_disconnected=never_disconnected,
        )
    ]
    parsed = _parse_sse_frames(frames)
    assert parsed[-1][0] == "error"
    assert '"response_empty"' in parsed[-1][1]


@pytest.mark.asyncio
async def test_stream_agent_events_disconnect_stops_early():
    events = [
        {"event": "on_chat_model_start", "name": "ChatOpenAI", "data": {}},
        {
            "event": "on_chat_model_stream",
            "data": {"chunk": SimpleNamespace(text="hello", response_metadata={})},
        },
    ]

    async def always_disconnected():
        return True

    frames = [
        frame
        async for frame in stream_agent_events(
            FakeAgentExecutor(events),
            {"input": "test", "chat_history": []},
            turn_id="t4",
            conversation_id="c4",
            is_disconnected=always_disconnected,
        )
    ]
    parsed = _parse_sse_frames(frames)
    assert [name for name, _ in parsed] == ["message.start", "status"]


def test_format_sse_unicode():
    frame = format_sse("text.delta", {"turn_id": "t1", "text": "Acadie — éàç"})
    assert frame.startswith("event: text.delta\n")
    assert "Acadie — éàç" in frame
    assert frame.endswith("\n\n")
