"""Application settings, read from environment variables (and `.env` if present)."""
import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional at runtime
    pass


@dataclass(frozen=True)
class Settings:
    hf_token: str | None
    hf_model: str
    hf_base_url: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    request_timeout: float
    database_path: str


def get_settings() -> Settings:
    return Settings(
        hf_token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_API_KEY") or None,
        hf_model=os.getenv("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
        hf_base_url=os.getenv("HF_BASE_URL", "https://router.huggingface.co/v1"),
        chunk_size=int(os.getenv("CHUNK_SIZE", "120")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "30")),
        top_k=int(os.getenv("TOP_K", "4")),
        request_timeout=float(os.getenv("REQUEST_TIMEOUT", "60")),
        database_path=os.getenv("DATABASE_PATH") or "data/study.db",
    )
