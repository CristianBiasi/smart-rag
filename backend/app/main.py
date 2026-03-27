from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.chat import router as chat_router
from app.api.upload import router as upload_router
from app.core.config import ensure_directories


def create_app() -> FastAPI:
    ensure_directories()

    app = FastAPI(title="RAG PDF API", version="0.1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def healthcheck() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(upload_router, prefix="/api", tags=["upload"])
    app.include_router(chat_router, prefix="/api", tags=["chat"])

    return app


app = create_app()
