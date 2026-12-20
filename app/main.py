from fastapi import FastAPI

from app import __version__
from app.api.document import router as document_router
from app.api.health import router as health_router
from app.services.llm import get_llm

app = FastAPI(
    title="AI Study Assistant",
    description=(
        "Turn lecture notes into summaries, multiple-choice questions and exam questions, "
        "and ask questions answered from your own notes with cited sources (RAG)."
    ),
    version=__version__,
)


@app.get("/", tags=["meta"])
async def read_root():
    return {
        "message": "Welcome to the AI Study Assistant API",
        "docs": "/docs",
        "llm_mode": "llm" if get_llm() else "offline",
    }


app.include_router(document_router)
app.include_router(health_router)
