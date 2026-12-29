"""Reusable FastAPI application factory for SPA-served chatbot backends."""

from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse

ShutdownHook = Callable[[], Awaitable[None] | None]


def _resolve_static_file(build_dir: Path, relative_path: str) -> Path | None:
    if not relative_path:
        return None
    candidate = (build_dir / relative_path).resolve()
    try:
        candidate.relative_to(build_dir.resolve())
    except ValueError:
        return None
    if candidate.is_file():
        return candidate
    return None


def create_chat_app(
    *,
    title: str,
    version: str,
    client_build_dir: Path,
    api_routers: Sequence[APIRouter],
    on_shutdown: Sequence[ShutdownHook] = (),
) -> FastAPI:
    """Create a FastAPI app with health probes, API routers, and SPA static serving."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            for hook in on_shutdown:
                result = hook()
                if result is not None:
                    await result

    app = FastAPI(title=title, version=version, lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/_stcore/health", response_class=PlainTextResponse)
    async def legacy_health() -> str:
        return "ok"

    for router in api_routers:
        app.include_router(router)

    @app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def api_not_found(path: str) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": f"Unknown API route: /api/{path}"})

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        if not client_build_dir.is_dir():
            return JSONResponse(
                status_code=503,
                content={"detail": "Frontend build not found. Run pnpm --dir frontend build."},
            )

        static_file = _resolve_static_file(client_build_dir, full_path)
        if static_file is not None:
            headers = (
                {"Cache-Control": "public, max-age=31536000, immutable"}
                if full_path.startswith("vad/")
                else None
            )
            return FileResponse(static_file, headers=headers)

        index_file = client_build_dir / "index.html"
        if not index_file.is_file():
            return JSONResponse(status_code=503, content={"detail": "Frontend index.html missing."})

        return FileResponse(index_file)

    return app
