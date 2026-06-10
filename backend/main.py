import logging

from fastapi import FastAPI

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")

from backend.api.routes import router


def create_app() -> FastAPI:
    app = FastAPI(
        title="Agentic-RAG Intelligent Search Engine",
        version="0.1.0",
        description="Phase 1 scaffold with mock search and upload endpoints.",
    )
    app.include_router(router)
    return app


app = create_app()
