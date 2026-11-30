import asyncio
import logging
import os
from typing import cast

from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.utils import secret_from_env
from langchain_voyageai import VoyageAIEmbeddings
from openai import OpenAI, OpenAIError, omit
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    model_validator,
)
from voyageai.client import Client
from voyageai.client_async import AsyncClient
from voyageai.error import (
    APIConnectionError,
    RateLimitError,
    ServerError,
    ServiceUnavailableError,
    Timeout,
)
from voyageai.util import get_default_base_url

# Voyage's client counts the initial request in max_retries.
VOYAGE_TIMEOUT_SECONDS = 12
VOYAGE_ATTEMPTS = 2
TRANSIENT_VOYAGE_ERRORS = (
    APIConnectionError,
    RateLimitError,
    ServerError,
    ServiceUnavailableError,
    Timeout,
)
logger = logging.getLogger(__name__)


def _openrouter_client(key):
    return OpenAI(
        api_key=key,
        base_url=os.getenv("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1",
        timeout=VOYAGE_TIMEOUT_SECONDS,
        max_retries=0,
    )


class RerankResult(BaseModel):
    index: int = Field(ge=0, strict=True)
    relevance_score: float = Field(ge=0, le=1)


class RerankUsage(BaseModel):
    total_tokens: int | None = Field(default=None, ge=0)


class RerankResponse(BaseModel):
    results: list[RerankResult]
    usage: RerankUsage | None = None


class SearchEmbeddings(VoyageAIEmbeddings):
    @model_validator(mode="after")
    def validate_environment(self):
        options = {
            "api_key": self.voyage_api_key.get_secret_value(),
            "base_url": self.base_url,
            "timeout": VOYAGE_TIMEOUT_SECONDS,
            "max_retries": VOYAGE_ATTEMPTS,
        }
        self._client = Client(**options)
        self._aclient = AsyncClient(**options)
        return self


class Voyage4Embeddings(SearchEmbeddings):
    _fallback_client: OpenAI | None = PrivateAttr(default=None)
    _fallback_model: str = PrivateAttr(default="")

    @model_validator(mode="after")
    def configure_embedding_fallback(self):
        key = os.getenv("OPENROUTER_API_KEY", "").strip()
        self._fallback_model = os.getenv("OPENROUTER_EMBEDDING_FALLBACK_MODEL", "").strip()
        if self._fallback_model and self._fallback_model != "mongodb/voyage-4":
            raise ValueError("The local indexes require mongodb/voyage-4 for query fallback")
        if key and self._fallback_model:
            self._fallback_client = _openrouter_client(key)
        return self

    def embed_query(self, text):
        try:
            result = self._client.embed(
                [text], model=self.model, input_type="query",
                truncation=self.truncation, output_dimension=self.output_dimension,
            )
            return cast(list[float], result.embeddings[0])
        except TRANSIENT_VOYAGE_ERRORS as error:
            return self._embed_query_with_openrouter(text, error)

    async def aembed_query(self, text):
        try:
            result = await self._aclient.embed(
                [text], model=self.model, input_type="query",
                truncation=self.truncation, output_dimension=self.output_dimension,
            )
            return result.embeddings[0]
        except TRANSIENT_VOYAGE_ERRORS as error:
            return await asyncio.to_thread(self._embed_query_with_openrouter, text, error)

    def _embed_query_with_openrouter(self, text, primary_error):
        if self._fallback_client is None:
            raise primary_error
        logger.info("Voyage 4 query embedding unavailable. Trying OpenRouter.")
        try:
            result = self._fallback_client.embeddings.create(
                model=self._fallback_model,
                input=text,
                dimensions=self.output_dimension if self.output_dimension is not None else omit,
                encoding_format="float",
                extra_body={"input_type": "search_query"},
            )
            if len(result.data) != 1 or result.data[0].index != 0:
                raise ValueError("Invalid Voyage 4 embedding response")
            return result.data[0].embedding
        except OpenAIError as error:
            raise primary_error from error


class SearchReranker(BaseDocumentCompressor):
    """Try each reranking route once and keep the original order if none respond."""

    model_config = ConfigDict(populate_by_name=True)
    model: str = Field(default_factory=lambda: os.getenv("VOYAGE_RERANK_MODEL") or "rerank-3")
    top_k: int | None = Field(default=None, ge=1)
    voyage_api_key: SecretStr = Field(
        alias="api_key", default_factory=secret_from_env("VOYAGE_API_KEY")
    )
    _voyage_client: OpenAI = PrivateAttr()
    _router_client: OpenAI | None = PrivateAttr(default=None)
    _fallback_models: tuple[str, ...] = PrivateAttr(default=())

    @model_validator(mode="after")
    def configure_rerank_clients(self):
        voyage_key = self.voyage_api_key.get_secret_value()
        self._voyage_client = OpenAI(
            api_key=voyage_key,
            base_url=get_default_base_url(voyage_key),
            timeout=VOYAGE_TIMEOUT_SECONDS,
            max_retries=0,
        )
        router_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        first = os.getenv("OPENROUTER_RERANK_FALLBACK_MODEL", "").strip()
        second = os.getenv("OPENROUTER_RERANK_SECONDARY_FALLBACK_MODEL", "").strip()
        self._fallback_models = tuple(dict.fromkeys(model for model in (first, second) if model))
        if router_key and self._fallback_models:
            self._router_client = _openrouter_client(router_key)
        return self

    def compress_documents(self, documents, query, callbacks=None):
        if not documents:
            return []
        top_n = min(self.top_k or len(documents), len(documents))
        texts = [doc.page_content for doc in documents]
        routes = [(self._voyage_client, self.model)]
        if self._router_client is not None:
            routes.extend((self._router_client, model) for model in self._fallback_models)

        for client, model in routes:
            body = {"model": model, "query": query, "documents": texts}
            direct = client is self._voyage_client
            if direct:
                body.update(top_k=top_n, truncation=True)
            else:
                body["top_n"] = top_n
            try:
                payload = client.post("/rerank", body=body, cast_to=dict)
                if direct:
                    payload = {"results": payload["data"], "usage": payload.get("usage")}
                response = RerankResponse.model_validate(payload)
                indices = {result.index for result in response.results}
                if (
                    len(response.results) != top_n
                    or len(indices) != top_n
                    or any(index >= len(documents) for index in indices)
                ):
                    raise ValueError("Invalid rerank result indices")
            except (OpenAIError, KeyError, TypeError, ValueError) as error:
                logger.warning("Rerank with %s failed (%s).", model, type(error).__name__)
                continue

            ranked = []
            for result in response.results:
                doc = documents[result.index].model_copy(deep=True)
                doc.metadata["relevance_score"] = result.relevance_score
                if response.usage is not None and response.usage.total_tokens is not None:
                    doc.metadata["total_tokens"] = response.usage.total_tokens
                ranked.append(doc)
            return ranked

        logger.warning("Rerank routes exhausted. Using search order.")
        return documents[:top_n]

    async def acompress_documents(self, documents, query, callbacks=None):
        return await asyncio.to_thread(self.compress_documents, documents, query, callbacks)
