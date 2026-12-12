"""Server-Sent Events formatting, turn deduplication, and streaming responses."""

import json
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

SSE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def format_sse(event: str, data: dict[str, Any]) -> str:
    """Format a single Server-Sent Event frame."""
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


class TurnRegistry:
    """Tracks in-flight turn IDs to reject duplicate concurrent submissions."""

    def __init__(self) -> None:
        self._active: set[str] = set()

    def acquire(self, turn_id: str) -> bool:
        """Mark a turn_id as active. Returns False if already active."""
        if turn_id in self._active:
            return False
        self._active.add(turn_id)
        return True

    def release(self, turn_id: str) -> None:
        """Release an active turn_id."""
        self._active.discard(turn_id)

    def __contains__(self, turn_id: str) -> bool:
        return turn_id in self._active


def stream_sse_response(
    turn_id: str,
    registry: TurnRegistry,
    producer: Callable[[], AsyncIterator[str]],
) -> StreamingResponse:
    """Acquire turn_id, stream SSE frames, and always release turn_id on exit."""
    if not registry.acquire(turn_id):
        raise HTTPException(status_code=409, detail="Turn is already in progress.")

    async def _guarded_stream() -> AsyncIterator[str]:
        try:
            async for frame in producer():
                yield frame
        finally:
            registry.release(turn_id)

    return StreamingResponse(
        _guarded_stream(),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )
