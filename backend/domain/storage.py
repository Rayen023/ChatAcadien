"""MongoDB persistence for ChatAcadien conversation logs and feedback."""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache
from typing import Any

from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi

from backend.core.config import get_env_bool, get_env_str

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_mongo_client(mongo_uri: str) -> MongoClient[dict[str, Any]]:
    """Return a cached MongoDB client."""
    return MongoClient(mongo_uri, server_api=ServerApi("1"), timeoutMS=4000)


class MongoLogStore:
    """Ordered background MongoDB writer for conversation snapshots and feedback."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="chatacadien-mongo",
        )

    @staticmethod
    def _build_payload(messages: list[dict[str, Any]], **fields: Any) -> dict[str, Any]:
        return {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "messages": [
                {"role": m["role"], "content": m["content"]}
                for m in messages
                if not m.get("error")
            ],
            **fields,
        }

    @staticmethod
    def _write(
        mongo_uri: str,
        collection_name: str,
        payload: dict[str, Any],
        chat_id: str | None,
    ) -> bool:
        try:
            collection = get_mongo_client(mongo_uri)["chatdb"][collection_name]
            if chat_id is None:
                collection.insert_one(payload)
            else:
                collection.update_one({"_id": chat_id}, {"$set": payload}, upsert=True)
            return True
        except Exception as error:
            logger.error("MongoDB %s write failed (%s)", collection_name, type(error).__name__)
            return False

    def queue_conversation_log(self, chat_id: str, messages: list[dict[str, Any]]) -> None:
        """Queue a non-blocking MongoDB write for the conversation snapshot."""
        if get_env_bool("CHAT_DISABLE_LOGGING"):
            return
        mongo_uri = get_env_str("MONGO_URI")
        if not mongo_uri:
            return
        payload = self._build_payload(messages)
        self._executor.submit(self._write, mongo_uri, "conversation_logs", payload, chat_id)

    async def submit_feedback(self, messages: list[dict[str, Any]], feedback_msg: str) -> bool:
        """Persist user feedback to MongoDB and return whether it succeeded."""
        if get_env_bool("CHAT_DISABLE_LOGGING"):
            return True
        mongo_uri = get_env_str("MONGO_URI")
        if not mongo_uri:
            return False
        payload = self._build_payload(messages, feedback_msg=feedback_msg)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            self._write,
            mongo_uri,
            "feedback_logs",
            payload,
            None,
        )

    def close(self) -> None:
        """Flush queued writes on shutdown without blocking indefinitely."""
        self._executor.shutdown(wait=False)


log_store = MongoLogStore()
