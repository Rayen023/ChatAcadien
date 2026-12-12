"""FastAPI application composition root for ChatAcadien."""

import logging

from dotenv import load_dotenv

from backend.core.app_factory import create_chat_app
from backend.domain.config import CLIENT_BUILD_DIR
from backend.domain.routes import router as chat_router
from backend.domain.storage import log_store
from backend.domain.tools import close_tool_clients

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

app = create_chat_app(
    title="ChatAcadien",
    version="0.3.0",
    client_build_dir=CLIENT_BUILD_DIR,
    api_routers=(chat_router,),
    on_shutdown=(close_tool_clients, log_store.close),
)
