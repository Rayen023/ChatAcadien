"""LangChain agent construction and SSE event streaming for ChatAcadien."""

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from functools import lru_cache
from typing import Any

from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from backend.core.llm import (
    get_chat_model,
    get_fallback_reasoning_effort,
    get_reasoning_effort,
)
from backend.core.sse import format_sse
from backend.domain.config import (
    SUBJECT_TO_EMAIL,
    get_chat_max_output_tokens,
    get_default_model,
    get_fallback_model,
    get_openrouter_max_retries,
    get_openrouter_timeout,
)
from backend.domain.tools import get_static_retriever_tools, get_web_search_tool

logger = logging.getLogger(__name__)

DisconnectCheck = Callable[[], Awaitable[bool]]


def answer_text(content: Any) -> str:
    """Extract plain text from a LangChain message content payload."""
    if isinstance(content, (str, list)):
        return AIMessage(content=content).text
    return ""


def build_prompt_template() -> ChatPromptTemplate:
    """Build the CEAAC system prompt template."""
    contacts_text = "; ".join(f"{key}: {value}" for key, value in SUBJECT_TO_EMAIL.items())
    system_prompt = (
        "You are a virtual assistant for the Centre d'études acadiennes Anselme-Chiasson (CEAAC). "
        "Keep your answers short and concise. "
        "You have access to tools that provide specific information about the centre. "
        "For questions that need a tool call, use the most appropriate specific tool to answer the question "
        "and also call the ceaac-questions-frequemment-posees-index tool at the same time. Do not rely only on "
        "the frequently asked questions tool. Do not mention which tool you are using. "
        "The CEAAC documents are in French, so write the queries for their tools in French. "
        "If you cannot answer the user's request, direct them to the right email address for the subject, "
        f"using this directory: {contacts_text}. "
        "Give the user your sources when available. "
        "You can use the provided tools MORE THAN ONCE if the retrieved results are insufficient. "
        "In that case, REPHRASE your query with different terms or extra details "
        "(dates, places, parents' first names, etc.) to retrieve different information.\n\n"
        "CRITICAL RULES FOR GENEALOGY:\n"
        "- NEVER answer genealogical questions with a categorical 'yes' or 'no' without a thorough analysis.\n"
        "- ALWAYS analyze ALL retrieved sources before writing an answer.\n"
        "- If the sources contain CONTRADICTIONS, INCONSISTENCIES, or AMBIGUOUS information, you MUST:\n"
        "  1. NOT state an answer with confidence\n"
        "  2. Begin by saying that the available sources are confusing or contradictory\n"
        "  3. Present the DIFFERENT versions found in the sources\n"
        "  4. End by recommending that the user contact the centre for clarification\n"
        "- For genealogical questions, prefer a nuanced and careful answer over a direct assertion.\n\n"
        "ANSWER LANGUAGE:\n"
        "Answer in the same language as the user's latest question, even when the sources or earlier messages "
        "are in another language."
    )
    return ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("user", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )


@lru_cache(maxsize=16)
def get_agent_executor(
    years_limit: int | None = None,
    *,
    use_fallback: bool = False,
) -> AgentExecutor:
    """Return a cached LangChain AgentExecutor for the given year filter."""
    if use_fallback:
        model_name = get_fallback_model() or get_default_model()
        effort = get_fallback_reasoning_effort()
    else:
        model_name = get_default_model()
        effort = get_reasoning_effort()
    model = get_chat_model(
        model=model_name,
        fallback_model=None,
        temperature=0.1,
        max_output_tokens=get_chat_max_output_tokens(),
        timeout_seconds=get_openrouter_timeout(),
        max_retries=get_openrouter_max_retries(),
        reasoning_effort=effort,
    )
    tools = [
        get_web_search_tool(years_limit),
        *get_static_retriever_tools(),
    ]
    prompt_template = build_prompt_template()
    agent = create_tool_calling_agent(model, tools, prompt_template)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        return_intermediate_steps=False,
    )


def get_fallback_agent_executor(
    years_limit: int | None = None,
) -> AgentExecutor | None:
    fallback_model = get_fallback_model()
    if not fallback_model or fallback_model == get_default_model():
        return None
    return get_agent_executor(years_limit=years_limit, use_fallback=True)


async def stream_agent_events(
    agent_executor: Any,
    agent_input: dict[str, Any],
    turn_id: str,
    conversation_id: str,
    is_disconnected: DisconnectCheck,
    on_complete: Callable[[str], None] | None = None,
    fallback_executor: Any | None = None,
) -> AsyncIterator[str]:
    """Stream LangChain agent events as Chat_UI SSE frames."""
    yield format_sse(
        "message.start",
        {"turn_id": turn_id, "conversation_id": conversation_id},
    )
    yield format_sse("status", {"turn_id": turn_id, "phase": "thinking"})

    accumulated_text = ""
    final_text = ""
    error_code: str | None = None
    executors = [ex for ex in (agent_executor, fallback_executor) if ex is not None]

    for index, executor in enumerate(executors):
        active_tools: set[str] = set()
        current_phase = "thinking"
        if index > 0 and accumulated_text:
            accumulated_text = ""
            yield format_sse("text.reset", {"turn_id": turn_id})
        final_text = ""
        error_code = None

        try:
            async for event in executor.astream_events(
                agent_input,
                config={"run_name": "chat_turn"},
                version="v2",
            ):
                if await is_disconnected():
                    logger.info("Client disconnected during turn %s", turn_id)
                    return

                kind = event.get("event")
                if kind == "on_chat_model_start" and not active_tools:
                    if current_phase != "writing":
                        current_phase = "writing"
                        yield format_sse(
                            "status", {"turn_id": turn_id, "phase": "writing"}
                        )
                elif kind == "on_chat_model_stream":
                    chunk = event["data"]["chunk"]
                    if (
                        getattr(chunk, "response_metadata", {}).get("finish_reason")
                        == "error"
                    ):
                        raise RuntimeError("Model stream ended with an error")
                    content = getattr(chunk, "text", "")
                    if content:
                        accumulated_text += content
                        yield format_sse(
                            "text.delta", {"turn_id": turn_id, "text": content}
                        )
                elif kind == "on_tool_start":
                    if not active_tools:
                        if current_phase != "retrieval":
                            current_phase = "retrieval"
                            yield format_sse(
                                "status", {"turn_id": turn_id, "phase": "retrieval"}
                            )
                        if accumulated_text:
                            accumulated_text = ""
                            yield format_sse("text.reset", {"turn_id": turn_id})
                    active_tools.add(str(event.get("run_id", "")))
                elif kind == "on_tool_end":
                    active_tools.discard(str(event.get("run_id", "")))
                elif kind == "on_chain_end" and event.get("name") == "chat_turn":
                    output = event.get("data", {}).get("output", {})
                    if isinstance(output, dict):
                        final_text = answer_text(output.get("output"))
                    else:
                        final_text = answer_text(output)
            break
        except asyncio.CancelledError:
            logger.info("Turn %s cancelled", turn_id)
            return
        except Exception as error:
            if index + 1 < len(executors):
                logger.warning(
                    "Primary chat agent failed (%s); trying fallback model",
                    type(error).__name__,
                )
                continue
            logger.error("Chat response failed (%s)", type(error).__name__)
            error_code = "response_failed"

    if error_code is not None:
        yield format_sse("error", {"turn_id": turn_id, "code": error_code})
        return

    resolved_text = final_text if final_text.strip() else accumulated_text
    if not resolved_text.strip():
        yield format_sse("error", {"turn_id": turn_id, "code": "response_empty"})
        return

    if on_complete is not None:
        on_complete(resolved_text)

    yield format_sse(
        "message.end",
        {
            "turn_id": turn_id,
            "conversation_id": conversation_id,
            "text": resolved_text,
        },
    )


async def stream_mock_events(
    message: str,
    turn_id: str,
    conversation_id: str,
    is_disconnected: DisconnectCheck,
    on_complete: Callable[[str], None] | None = None,
) -> AsyncIterator[str]:
    """Deterministic mock stream for tests and container smoke checks."""
    yield format_sse(
        "message.start",
        {"turn_id": turn_id, "conversation_id": conversation_id},
    )
    yield format_sse("status", {"turn_id": turn_id, "phase": "thinking"})
    await asyncio.sleep(0.01)
    if await is_disconnected():
        return

    yield format_sse("status", {"turn_id": turn_id, "phase": "retrieval"})
    await asyncio.sleep(0.01)
    if await is_disconnected():
        return

    yield format_sse("status", {"turn_id": turn_id, "phase": "writing"})
    reply = (
        f"Réponse de test CEAAC pour : **{message}**.\n\n"
        "- Source simulée : Registres des 37 familles hôtesses."
    )
    for chunk in (reply[:28], reply[28:56], reply[56:]):
        if not chunk:
            continue
        if await is_disconnected():
            return
        yield format_sse("text.delta", {"turn_id": turn_id, "text": chunk})
        await asyncio.sleep(0.01)

    if on_complete is not None:
        on_complete(reply)

    yield format_sse(
        "message.end",
        {
            "turn_id": turn_id,
            "conversation_id": conversation_id,
            "text": reply,
        },
    )
