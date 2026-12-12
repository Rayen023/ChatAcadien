"""LangChain agent construction and SSE event streaming for ChatAcadien."""

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from functools import lru_cache
from typing import Any

from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from backend.core.llm import get_chat_model
from backend.core.sse import format_sse
from backend.domain.config import (
    SUBJECT_TO_EMAIL_EN,
    SUBJECT_TO_EMAIL_FR,
    get_chat_max_output_tokens,
    get_default_model,
    get_fallback_model,
    get_openrouter_max_retries,
    get_openrouter_timeout,
)
from backend.domain.tools import get_brave_search_tool, get_static_retriever_tools

logger = logging.getLogger(__name__)

DisconnectCheck = Callable[[], Awaitable[bool]]


def answer_text(content: Any) -> str:
    """Extract plain text from a LangChain message content payload."""
    if isinstance(content, (str, list)):
        return AIMessage(content=content).text
    return ""


def build_prompt_template(language: str = "fr") -> ChatPromptTemplate:
    """Build the CEAAC system prompt template for the active UI language."""
    subject_map = SUBJECT_TO_EMAIL_EN if language == "en" else SUBJECT_TO_EMAIL_FR
    contacts_text = "; ".join(f"{key}: {value}" for key, value in subject_map.items())
    system_prompt = (
        "Vous êtes un assistant virtuel du Centre d'études acadiennes Anselme-Chiasson (CEAAC). "
        "Répondez dans la même langue que l'utilisateur en anglais ou en français. "
        "Vos réponses doivent etre courtes et concises. "
        "Vous avez accès à des outils qui vous fournissent des informations spécifiques sur le centre. "
        "Pour les questions qui nécessitent un appel d'outil, utilisez l'outil spécifique le plus approprié "
        "pour répondre à la question et effectuez également un appel simultané à l'outil "
        "ceaac-questions-frequemment-posees-index. Ne vous limitez pas à utiliser uniquement l'outil des "
        "questions fréquentes. Ne mentionnez pas quel outil vous utilisez. "
        "Si vous n'êtes pas en mesure de répondre à la demande de l'utilisateur, orientez-le selon le sujet "
        f"vers l'adresse e-mail appropriée en vous référant à ce dictionnaire : {contacts_text}. "
        "Retournez à l'utilisateur vos sources quand disponible. "
        "Vous pouvez utiliser les outils fournies PLUS D'UNE FOIS si les résultats extraits sont insuffisants. "
        "Dans ce cas, REFORMULEZ votre requête avec des termes différents ou des détails supplémentaires "
        "(dates, lieux, prénoms des parents, etc.) pour obtenir différemment des informations.\n-\n\n"
        "RÈGLES CRITIQUES POUR LA GÉNÉALOGIE:\n"
        "- Ne JAMAIS répondre par 'oui' ou 'non' de manière catégorique aux questions généalogiques sans analyse approfondie.\n"
        "- TOUJOURS analyser TOUTES les sources récupérées avant de formuler une réponse.\n"
        "- Si les sources contiennent des CONTRADICTIONS, des INCOHÉRENCES, ou des informations AMBIGUËS, vous DEVEZ:\n"
        "  1. NE PAS affirmer une réponse avec confiance\n"
        "  2. Commencer par 'D'après les sources disponibles, il y a une confusion/des contradictions...'\n"
        "  3. Présenter les DIFFÉRENTES versions trouvées dans les sources\n"
        "  4. Terminer en recommandant de contacter le centre pour clarification \n"
        "- Pour les questions généalogiques, privilégiez une réponse nuancée et prudente plutôt qu'une affirmation directe."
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
    language: str = "fr",
    years_limit: int | None = None,
) -> AgentExecutor:
    """Return a cached LangChain AgentExecutor for the given language and year filter."""
    model = get_chat_model(
        model=get_default_model(),
        fallback_model=get_fallback_model(),
        temperature=0.1,
        max_output_tokens=get_chat_max_output_tokens(),
        timeout_seconds=get_openrouter_timeout(),
        max_retries=get_openrouter_max_retries(),
    )
    tools = [
        get_brave_search_tool(years_limit),
        *get_static_retriever_tools(),
    ]
    prompt_template = build_prompt_template(language)
    agent = create_tool_calling_agent(model, tools, prompt_template)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        return_intermediate_steps=False,
    )


async def stream_agent_events(
    agent_executor: Any,
    agent_input: dict[str, Any],
    turn_id: str,
    conversation_id: str,
    is_disconnected: DisconnectCheck,
    on_complete: Callable[[str], None] | None = None,
) -> AsyncIterator[str]:
    """Stream LangChain agent events as Chat_UI SSE frames."""
    yield format_sse(
        "message.start",
        {"turn_id": turn_id, "conversation_id": conversation_id},
    )
    yield format_sse("status", {"turn_id": turn_id, "phase": "thinking"})

    accumulated_text = ""
    active_tools: set[str] = set()
    current_phase = "thinking"
    final_text = ""
    error_code: str | None = None

    try:
        async for event in agent_executor.astream_events(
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
                    yield format_sse("status", {"turn_id": turn_id, "phase": "writing"})
            elif kind == "on_chat_model_stream":
                chunk = event["data"]["chunk"]
                if getattr(chunk, "response_metadata", {}).get("finish_reason") == "error":
                    raise RuntimeError("Model stream ended with an error")
                content = getattr(chunk, "text", "")
                if content:
                    accumulated_text += content
                    yield format_sse("text.delta", {"turn_id": turn_id, "text": content})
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
    except asyncio.CancelledError:
        logger.info("Turn %s cancelled", turn_id)
        return
    except Exception as error:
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
