"""Retrieval tools and async Brave web search for ChatAcadien."""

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

BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"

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


def format_brave_results(results: list[dict[str, Any]]) -> str:
    """Normalize Brave Search web results into a compact JSON string for the LLM."""
    cleaned = [
        {
            "title": item.get("title"),
            "link": item.get("url"),
            "snippet": item.get("description"),
        }
        for item in results
    ]
    return json.dumps(cleaned, ensure_ascii=False)


class BraveSearchInput(BaseModel):
    query: str = Field(description="Search query string.")


class AsyncBraveSearchTool(BaseTool):
    """Non-blocking Brave Search tool backed by a shared httpx.AsyncClient."""

    name: str = "brave_search"
    description: str = (
        "Un moteur de recherche web utile pour répondre à des questions sur des "
        "événements actuels ou des sujets spécifiques, comme le patrimoine acadien "
        "(histoire de l'Acadie, recettes, cuisine ou musique acadienne...). "
        "L'entrée doit être une requête de recherche."
    )
    args_schema: type[BaseModel] = BraveSearchInput
    api_key: SecretStr
    search_kwargs: dict[str, Any] = Field(default_factory=dict)

    def _build_params(self, query: str) -> dict[str, Any]:
        return {**self.search_kwargs, "q": query, "extra_snippets": True}

    def _build_headers(self) -> dict[str, str]:
        return {
            "X-Subscription-Token": self.api_key.get_secret_value(),
            "Accept": "application/json",
        }

    @retry(
        retry=retry_if_exception(_retryable_httpx_error),
        stop=stop_after_attempt(2),
        wait=wait_random(0.4, 0.8),
        reraise=True,
    )
    async def _fetch_async(self, query: str) -> list[dict[str, Any]]:
        client = _get_async_http_client()
        response = await client.get(
            BRAVE_SEARCH_URL,
            params=self._build_params(query),
            headers=self._build_headers(),
        )
        response.raise_for_status()
        return response.json().get("web", {}).get("results", [])

    def _run(self, query: str) -> str:
        with httpx.Client(timeout=httpx.Timeout(8.0, connect=3.0)) as client:
            response = client.get(
                BRAVE_SEARCH_URL,
                params=self._build_params(query),
                headers=self._build_headers(),
            )
            response.raise_for_status()
            results = response.json().get("web", {}).get("results", [])
            return format_brave_results(results)

    async def _arun(self, query: str) -> str:
        results = await self._fetch_async(query)
        return format_brave_results(results)


def get_brave_search_tool(years_limit: int | None = None) -> AsyncBraveSearchTool:
    """Create a Brave Search tool optionally constrained by a starting year."""
    search_kwargs: dict[str, Any] = {"count": 3, "summary": True}
    if years_limit:
        start_date = f"{years_limit}-01-01"
        end_date = datetime.now().strftime("%Y-%m-%d")
        search_kwargs["freshness"] = f"{start_date}to{end_date}"

    return AsyncBraveSearchTool(
        api_key=SecretStr(get_env_str("BRAVE_API_KEY") or ""),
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
            "Pour les questions relatives à la ceaac (tarifs, services, Horaires, "
            "politiques de consultation des archives), vous devez utiliser cet outil."
        ),
        embeddings_model=voyageai_embeddings,
    )

    ceaac_faq_tool = _build_similarity_retriever_tool(
        index_name="ceaac-questions-frequemment-posees-index",
        k=faq_search_k,
        top_n=faq_rerank_top_k,
        description=(
            "Cet outil contient des questions fréquemment posées avec les réponses "
            "suggérées par le centre CEAAC. Utilisez cet outil en parallèle avec les "
            "autres outils."
        ),
        embeddings_model=voyageai_embeddings,
    )

    genealogie_retriever_tool = _build_parent_retriever_tool(
        index_name="genealogie-acadienne-index-c",
        top_n=5,
        description="""Outil pour les questions de généalogie et familles acadiennes. 

RÈGLES STRICTES D'UTILISATION:
1. ANALYSEZ TOUS les documents récupérés avant de répondre
2. VÉRIFIEZ la cohérence entre les sources - noms, dates, relations familiales
3. Si vous trouvez des CONTRADICTIONS (ex: enfants différents pour mêmes parents, dates incohérentes, mariages différents):
   - NE DITES JAMAIS 'oui' ou 'non' directement
   - Commencez par "D'après les sources, il y a confusion/contradictions..."
   - LISTEZ toutes les versions contradictoires trouvées
   - RECOMMANDEZ de contacter nadine.morin@umoncton.ca
4. Les informations généalogiques sont sensibles - plusieurs personnes peuvent avoir le même nom
5. Ne répondez JAMAIS sans justification claire et cohérente des sources
6. En cas de doute, préférez admettre l'incertitude plutôt que d'affirmer avec confiance
7. Demandez à l'utilisateur, si nécessaire, la possibilité d'obtenir plus d'informations pour préciser sa recherche (dates, lieux, prénoms des parents, etc.)""",
        embeddings_model=voyageai_embeddings,
    )

    return (ceaac_faq_tool, ceaac_retriever_tool, genealogie_retriever_tool)
