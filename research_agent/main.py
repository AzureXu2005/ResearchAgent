"""FastAPI application factory; run `uvicorn research_agent.main:app --reload`."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from research_agent import api, auth
from research_agent.config import Settings, get_settings
from research_agent.db import Base, create_database
from research_agent.jobs import JobManager


def create_app(settings: Settings | None = None, runner=None) -> FastAPI:
    settings = settings or get_settings()
    engine, sessions = create_database(settings)

    @asynccontextmanager
    async def lifespan(app):
        # Initial local schema. Versioned evolution is managed by Alembic (see README).
        Base.metadata.create_all(engine)
        from research_agent.maintenance import restore_upload_extensions

        restore_upload_extensions(settings, sessions)
        app.state.jobs.recover()
        app.state.jobs.start("scratch-maintenance", app.state.jobs.maintain_scratch())
        yield
        await app.state.jobs.close()
        engine.dispose()

    app = FastAPI(title="ResearchAgent", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.session_factory = sessions
    app.state.auth_limiter = auth.AuthLimiter()
    app.state.jobs = JobManager(settings, sessions, runner)
    origins = {
        settings.frontend_origin,
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    }
    app.add_middleware(
        CORSMiddleware,
        allow_origins=sorted(origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        request_id = str(uuid4())
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            if origin and origin not in origins:
                return JSONResponse({"detail": "请求来源不受信任"}, status_code=403)
            if request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse({"detail": "不允许跨站修改请求"}, status_code=403)
        try:
            response = await call_next(request)
        except Exception as exc:
            logging.getLogger(__name__).error(
                "Request %s failed: %s", request_id, type(exc).__name__
            )
            response = JSONResponse(
                {"detail": "服务暂时异常，请重试", "request_id": request_id}, 500
            )
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["X-Frame-Options"] = "DENY"
        if request.url.path.startswith("/api"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.get("/api/health", tags=["health"])
    def health():
        return {
            "status": "ok",
            "services": {
                "model": bool(settings.deepseek_api_key),
                "knowledge": all(
                    (
                        settings.qdrant_url,
                        settings.qdrant_api_key,
                        settings.embedding_base_url,
                        settings.embedding_api_key,
                        settings.embedding_model,
                    )
                ),
            },
        }

    app.include_router(auth.router)
    app.include_router(api.router)
    frontend = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if frontend.is_dir():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
    return app


app = create_app()
