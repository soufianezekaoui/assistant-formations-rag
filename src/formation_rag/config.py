"""Settings, read from environment variables or from the local .env file."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
CATALOGUE_DIR = ROOT / "data" / "catalogue"


@dataclass(frozen=True)
class Settings:
    llm_base_url: str = ""
    llm_model: str = "mistral"
    llm_api_key: str = field(default="", repr=False)  # never printed
    retriever: str = "hybrid"
    top_k: int = 4


def load_settings() -> Settings:
    load_dotenv(ROOT / ".env")
    return Settings(
        llm_base_url=os.getenv("LLM_BASE_URL", "").strip(),
        llm_model=os.getenv("LLM_MODEL", "").strip() or "mistral",
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        retriever=os.getenv("RETRIEVER", "").strip() or "hybrid",
        top_k=int(os.getenv("TOP_K", "").strip() or 4),
    )
