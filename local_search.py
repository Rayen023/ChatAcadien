import json
import logging
import os
from functools import cached_property
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from voyage_search import TRANSIENT_VOYAGE_ERRORS, Voyage4Embeddings

logger = logging.getLogger(__name__)
LOCAL_EMBEDDING_MODEL = "voyage-4"
EMBEDDING_DIMENSION = 1024


class LocalFirstVectorStore(VectorStore):
    """Search a private read-only snapshot, with a separately embedded legacy store."""

    def __init__(self, name, fallback_store, voyage_api_key=None):
        self.name = name
        root = Path(os.getenv("LOCAL_INDEX_DIR") or Path(__file__).parent / ".local-indexes")
        self.path = root / f"{name}.npz"
        self.fallback_store = fallback_store
        self.voyage_api_key = voyage_api_key

    @cached_property
    def _fallback(self):
        return self.fallback_store()

    @cached_property
    def _embeddings(self):
        settings = {"voyage_api_key": self.voyage_api_key} if self.voyage_api_key else {}
        return Voyage4Embeddings(
            model=LOCAL_EMBEDDING_MODEL, output_dimension=EMBEDDING_DIMENSION, **settings
        )

    @cached_property
    def _snapshot(self):
        try:
            with np.load(self.path, allow_pickle=False) as data:
                manifest = json.loads(data["manifest"].item())
                vectors = data["vectors"]
            if (manifest["format"], manifest["name"], manifest["model"]) != (
                1, self.name, LOCAL_EMBEDDING_MODEL,
            ):
                raise ValueError("Snapshot identity or embedding model is incompatible")
            documents = [
                Document(id=row["id"], page_content=row["text"], metadata=row["metadata"])
                for row in manifest["documents"]
            ]
            if (
                not documents
                or vectors.shape != (len(documents), EMBEDDING_DIMENSION)
                or vectors.dtype != np.float32
                or not np.isfinite(vectors).all()
            ):
                raise ValueError("Snapshot vectors are invalid")
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if np.any(norms <= 0):
                raise ValueError("Snapshot contains a zero vector")
            return vectors / norms, documents
        except (OSError, BadZipFile, EOFError, TypeError, ValueError, KeyError) as error:
            logger.warning("Local snapshot for %s unavailable (%s).", self.name, type(error).__name__)
            return None

    def _search_local(self, query_vector, k, filters):
        snapshot = self._snapshot
        if snapshot is None:
            raise ValueError("Local snapshot is unavailable")
        vectors, documents = snapshot
        query = np.asarray(query_vector, dtype=np.float32)
        if query.shape != (EMBEDDING_DIMENSION,) or not np.isfinite(query).all():
            raise ValueError("Invalid Voyage 4 query vector")
        norm = np.linalg.norm(query)
        if norm == 0:
            raise ValueError("Voyage 4 returned a zero query vector")
        scores = (vectors @ (query / norm)).clip(-1, 1)
        results = []
        for index in np.argsort(-scores, kind="stable"):
            doc = documents[index]
            if filters and any(doc.metadata.get(key) != value for key, value in filters.items()):
                continue
            results.append((doc.model_copy(deep=True), float(scores[index])))
            if len(results) == k:
                break
        return results

    def similarity_search_with_score(self, query, k=4, **kwargs):
        if k < 1:
            return []
        if self._snapshot is not None:
            try:
                vector = self._embeddings.embed_query(query)
                return self._search_local(vector, k, kwargs.get("filter"))
            except (*TRANSIENT_VOYAGE_ERRORS, ValueError) as error:
                logger.warning("Local search for %s failed (%s).", self.name, type(error).__name__)
        return self._fallback.similarity_search_with_score(query, k=k, **kwargs)

    async def asimilarity_search_with_score(self, query, k=4, **kwargs):
        if k < 1:
            return []
        if self._snapshot is not None:
            try:
                vector = await self._embeddings.aembed_query(query)
                return self._search_local(vector, k, kwargs.get("filter"))
            except (*TRANSIENT_VOYAGE_ERRORS, ValueError) as error:
                logger.warning("Local search for %s failed (%s).", self.name, type(error).__name__)
        return await self._fallback.asimilarity_search_with_score(query, k=k, **kwargs)

    def similarity_search(self, query, k=4, **kwargs):
        return [doc for doc, _ in self.similarity_search_with_score(query, k=k, **kwargs)]

    async def asimilarity_search(self, query, k=4, **kwargs):
        return [doc for doc, _ in await self.asimilarity_search_with_score(query, k=k, **kwargs)]

    def _select_relevance_score_fn(self):
        # Same score normalization as the Pinecone cosine indexes.
        return self._cosine_similarity_relevance

    @staticmethod
    def _cosine_similarity_relevance(score):
        return (score + 1) / 2

    @classmethod
    def from_texts(cls, texts, embedding, metadatas=None, **kwargs):
        raise NotImplementedError("Build local snapshots with the index rebuild script.")
