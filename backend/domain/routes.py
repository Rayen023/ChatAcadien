"""ChatAcadien FastAPI API router for chat streaming and feedback."""

import uuid
from typing import Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from backend.core.config import get_env_bool
from backend.core.limits import enforce_chat_rate_limit, enforce_transcribe_rate_limit
from backend.core.sse import TurnRegistry, stream_sse_response
from backend.core.transcription import (
    TranscribeRequest,
    TranscribeResponse,
    transcribe_audio_base64,
)
from backend.domain.agent import (
    get_agent_executor,
    get_fallback_agent_executor,
    stream_agent_events,
    stream_mock_events,
)
from backend.domain.storage import log_store

router = APIRouter(prefix="/api")
turn_registry = TurnRegistry()


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=50000)


class ChatRequest(BaseModel):
    turn_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=10000)
    conversation_id: str | None = Field(default=None, max_length=128)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=200)
    years_limit: int | None = Field(default=None, ge=1901, le=2100)


class FeedbackRequest(BaseModel):
    messages: list[HistoryMessage] = Field(min_length=1, max_length=20)
    feedback_msg: str = Field(default="", max_length=4000)


def _to_langchain_history(history: list[HistoryMessage]) -> list[AIMessage | HumanMessage]:
    return [
        HumanMessage(content=item.content)
        if item.role == "user"
        else AIMessage(content=item.content)
        for item in history
    ]


@router.post("/chat", dependencies=[Depends(enforce_chat_rate_limit)])
async def chat_endpoint(payload: ChatRequest, request: Request) -> StreamingResponse:
    conversation_id = (payload.conversation_id or "").strip() or str(uuid.uuid4())

    def _on_complete(final_text: str) -> None:
        snapshot = [
            *({"role": m.role, "content": m.content} for m in payload.history),
            {"role": "user", "content": payload.message},
            {"role": "assistant", "content": final_text},
        ]
        log_store.queue_conversation_log(conversation_id, snapshot)

    def _producer():
        if get_env_bool("CHAT_MOCK_AGENT"):
            return stream_mock_events(
                message=payload.message,
                turn_id=payload.turn_id,
                conversation_id=conversation_id,
                is_disconnected=request.is_disconnected,
                on_complete=_on_complete,
            )
        agent_executor = get_agent_executor(years_limit=payload.years_limit)
        fallback_executor = get_fallback_agent_executor(
            years_limit=payload.years_limit
        )
        agent_input = {
            "input": payload.message,
            "chat_history": _to_langchain_history(payload.history),
        }
        return stream_agent_events(
            agent_executor=agent_executor,
            agent_input=agent_input,
            turn_id=payload.turn_id,
            conversation_id=conversation_id,
            is_disconnected=request.is_disconnected,
            on_complete=_on_complete,
            fallback_executor=fallback_executor,
        )

    return stream_sse_response(payload.turn_id, turn_registry, _producer)


@router.post(
    "/transcribe",
    response_model=TranscribeResponse,
    dependencies=[Depends(enforce_transcribe_rate_limit)],
)
async def transcribe_endpoint(payload: TranscribeRequest) -> TranscribeResponse:
    text = await transcribe_audio_base64(payload.audio_base64, payload.format)
    return TranscribeResponse(text=text)


@router.post("/feedback")
async def feedback_endpoint(payload: FeedbackRequest) -> JSONResponse:
    serialized = [{"role": m.role, "content": m.content} for m in payload.messages]
    ok = await log_store.submit_feedback(serialized, payload.feedback_msg)
    if not ok:
        return JSONResponse(status_code=503, content={"ok": False})
    return JSONResponse(status_code=200, content={"ok": True})
