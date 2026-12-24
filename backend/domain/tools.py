"""Retrieval tools and async Exa web search for ChatAcadien."""

import json
import sys
from datetime import datetime
from functools import lru_cache, partial
from typing import Any

import httpx
from langchain_classic.retrievers import (
    ContextualCompressionRetriever,
    ParentDocumentRetriever,
)
from langchain_classic.retrievers.document_compressors import DocumentCompressorPipeline
from langchain_classic.storage import LocalFileStore
from langchain_classic.storage._lc_store import create_kv_docstore
from langchain_core.tools import BaseTool
from langchain_core.tools.retriever import create_retriever_tool
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field, SecretStr
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_random

from backend.core.config import get_env_int, get_env_str
from backend.domain.config import REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from local_search import LocalFirstVectorStore  # noqa: E402
from voyage_search import SearchEmbeddings, SearchReranker  # noqa: E402

EXA_SEARCH_URL = "https://api.exa.ai/search"

_async_http_client: httpx.AsyncClient | None = None


def _get_async_http_client() -> httpx.AsyncClient:
    global _async_http_client
    if _async_http_client is None or _async_http_client.is_closed:
        _async_http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(8.0, connect=3.0),
        )
    return _async_http_client


async def close_tool_clients() -> None:
    """Close shared async HTTP clients on application shutdown."""
    global _async_http_client
    if _async_http_client is not None and not _async_http_client.is_closed:
        await _async_http_client.aclose()
        _async_http_client = None


def _retryable_httpx_error(error: BaseException) -> bool:
    if isinstance(error, (httpx.ConnectError, httpx.TimeoutException)):
        return True
    if isinstance(error, httpx.HTTPStatusError):
        code = error.response.status_code
        return code in (408, 429) or 500 <= code < 600
    return False


def format_search_results(results: list[dict[str, Any]]) -> str:
    """Normalize Exa web results into a compact JSON string for the LLM."""
    cleaned = [
        {
            "title": item.get("title"),
            "link": item.get("url"),
            "snippet": " ".join(item.get("highlights") or []),
        }
        for item in results
    ]
    return json.dumps(cleaned, ensure_ascii=False)


class WebSearchInput(BaseModel):
    query: str = Field(description="Search query string.")


class AsyncExaSearchTool(BaseTool):
    """Non-blocking Exa search tool backed by a shared httpx.AsyncClient."""

    name: str = "web_search"
    description: str = (
        "A web search engine for questions about current events or specific topics "
        "such as Acadian heritage (history of Acadia, recipes, Acadian cooking or "
        "music...). The input must be a search query."
    )
    args_schema: type[BaseModel] = WebSearchInput
    api_key: SecretStr
    search_kwargs: dict[str, Any] = Field(default_factory=dict)

    def _build_payload(self, query: str) -> dict[str, Any]:
        return {**self.search_kwargs, "query": query, "contents": {"highlights": True}}

    def _build_headers(self) -> dict[str, str]:
        return {"x-api-key": self.api_key.get_secret_value()}

    @retry(
        retry=retry_if_exception(_retryable_httpx_error),
        stop=stop_after_attempt(2),
        wait=wait_random(0.4, 0.8),
        reraise=True,
    )
    async def _fetch_async(self, query: str) -> list[dict[str, Any]]:
        client = _get_async_http_client()
        response = await client.post(
            EXA_SEARCH_URL,
            json=self._build_payload(query),
            headers=self._build_headers(),
        )
        response.raise_for_status()
        return response.json().get("results", [])

    def _run(self, query: str) -> str:
        with httpx.Client(timeout=httpx.Timeout(8.0, connect=3.0)) as client:
            response = client.post(
                EXA_SEARCH_URL,
                json=self._build_payload(query),
                headers=self._build_headers(),
            )
            response.raise_for_status()
            results = response.json().get("results", [])
            return format_search_results(results)

    async def _arun(self, query: str) -> str:
        results = await self._fetch_async(query)
        return format_search_results(results)


def get_web_search_tool(years_limit: int | None = None) -> AsyncExaSearchTool:
    """Create an Exa search tool optionally constrained by a starting year."""
    search_kwargs: dict[str, Any] = {"numResults": 3, "type": "auto"}
    if years_limit:
        search_kwargs["startPublishedDate"] = f"{years_limit}-01-01"
        search_kwargs["endPublishedDate"] = datetime.now().strftime("%Y-%m-%d")

    return AsyncExaSearchTool(
        api_key=SecretStr(get_env_str("EXA_API_KEY") or ""),
        search_kwargs=search_kwargs,
    )


def _build_parent_retriever_tool(
    index_name: str,
    top_n: int,
    description: str,
    embeddings_model: SearchEmbeddings,
) -> Any:
    vectorstore = LocalFirstVectorStore(
        index_name,
        partial(PineconeVectorStore, index_name=index_name, embedding=embeddings_model),
    )

    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1024,
        separators=["\n\n", "\n", " ", ".", ",", "\n---\n"],
        chunk_overlap=20,
        length_function=len,
    )

    fs = LocalFileStore(str(REPO_ROOT / "store_location_c"))
    store = create_kv_docstore(fs)
    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=child_splitter,
    )

    compressor = SearchReranker(top_k=top_n)
    pipeline_compressor = DocumentCompressorPipeline(transformers=[compressor])
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=pipeline_compressor,
        base_retriever=retriever,
    )
    return create_retriever_tool(compression_retriever, index_name, description)


def _build_similarity_retriever_tool(
    index_name: str,
    k: int,
    top_n: int,
    description: str,
    embeddings_model: SearchEmbeddings,
) -> Any:
    vectorstore = LocalFirstVectorStore(
        index_name,
        partial(PineconeVectorStore, index_name=index_name, embedding=embeddings_model),
    )
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
    compressor = SearchReranker(top_k=top_n)
    pipeline_compressor = DocumentCompressorPipeline(transformers=[compressor])
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=pipeline_compressor,
        base_retriever=retriever,
    )
    return create_retriever_tool(compression_retriever, index_name, description)


@lru_cache(maxsize=1)
def get_static_retriever_tools() -> tuple[Any, ...]:
    """Build and cache the three static CEAAC/genealogy retriever tools."""
    faq_search_k = get_env_int("FAQ_SEARCH_K", 12, minimum=1)
    faq_rerank_top_k = get_env_int("FAQ_RERANK_TOP_K", 3, minimum=1)
    if faq_rerank_top_k > faq_search_k:
        raise ValueError("Set 1 <= FAQ_RERANK_TOP_K <= FAQ_SEARCH_K.")

    voyageai_embeddings = SearchEmbeddings(model="voyage-3")

    ceaac_retriever_tool = _build_similarity_retriever_tool(
        index_name="ceaac-general-info-index",
        k=3,
        top_n=2,
        description=(
            "Use this tool for questions about the CEAAC (fees, services, opening "
            "hours, archive consultation policies)."
        ),
        embeddings_model=voyageai_embeddings,
    )

    ceaac_faq_tool = _build_similarity_retriever_tool(
        index_name="ceaac-questions-frequemment-posees-index",
        k=faq_search_k,
        top_n=faq_rerank_top_k,
        description=(
            "This tool contains frequently asked questions with the answers suggested "
            "by the CEAAC. Use it in parallel with the other tools."
        ),
        embeddings_model=voyageai_embeddings,
    )

    genealogie_retriever_tool = _build_parent_retriever_tool(
        index_name="genealogie-acadienne-index-c",
        top_n=5,
        description="""Tool for questions about genealogy and Acadian families.

STRICT RULES OF USE:
1. ANALYZE ALL retrieved documents before answering
2. CHECK consistency between sources: names, dates, family relationships
3. If you find CONTRADICTIONS (e.g. different children for the same parents, inconsistent dates, different marriages):
   - NEVER say 'yes' or 'no' directly
   - Begin by saying that the sources are confusing or contradictory
   - LIST every contradictory version found
   - RECOMMEND contacting nadine.morin@umoncton.ca
4. Genealogical information is sensitive: several people can share the same name
5. NEVER answer without a clear and consistent justification from the sources
6. When in doubt, admit uncertainty instead of answering with confidence
7. If needed, ask the user for more information to narrow the search (dates, places, parents' first names, etc.)""",
        embeddings_model=voyageai_embeddings,
    )

    return (ceaac_faq_tool, ceaac_retriever_tool, genealogie_retriever_tool)
