"""Validated environment configuration for the employee handbook assistant."""

import os
from pathlib import Path

from dotenv import load_dotenv

from hr_assist_lg_proj.constants.app_constants import (
    DEFAULT_CHAT_MODELS,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBEDDING_MODELS,
    DEFAULT_HANDBOOK_FILENAME,
    DEFAULT_LANGSMITH_PROJECT,
    DEFAULT_LOG_LEVEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_RETRIEVER_K,
    DEFAULT_TEMPERATURE,
    DEFAULT_ADMIN_PASSWORD,
    DEFAULT_ADMIN_USERNAME,
    DEFAULT_USER_PASSWORD,
    DEFAULT_USER_USERNAME,
    DEFAULT_WEB_HOST,
    DEFAULT_WEB_PORT,
    GEMINI_API_KEY_ENV,
    GOOGLE_API_KEY_ENV,
    OPENAI_API_KEY_ENV,
)
from hr_assist_lg_proj.enums.model_provider import ModelProvider

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")

OPENAI_API_KEY = os.getenv(OPENAI_API_KEY_ENV)
GOOGLE_API_KEY = os.getenv(GOOGLE_API_KEY_ENV) or os.getenv(GEMINI_API_KEY_ENV)
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false").strip().lower()
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", DEFAULT_LANGSMITH_PROJECT)
LOG_LEVEL = os.getenv("LOG_LEVEL", DEFAULT_LOG_LEVEL).strip().upper()

LLM_PROVIDER = ModelProvider.from_value(
    os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER.value)
)
EMBEDDING_PROVIDER = ModelProvider.from_value(
    os.getenv("EMBEDDING_PROVIDER", LLM_PROVIDER.value)
)

LLM_MODEL = os.getenv("LLM_MODEL", DEFAULT_CHAT_MODELS[LLM_PROVIDER])
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODELS[EMBEDDING_PROVIDER]
)
TEMPERATURE = float(os.getenv("TEMPERATURE", str(DEFAULT_TEMPERATURE)))

_handbook_path = Path(
    os.getenv(
        "HANDBOOK_PATH",
        str(PROJECT_ROOT / "data" / "source" / DEFAULT_HANDBOOK_FILENAME),
    )
).expanduser()
HANDBOOK_PATH = (
    _handbook_path if _handbook_path.is_absolute() else PROJECT_ROOT / _handbook_path
)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", str(DEFAULT_CHUNK_SIZE)))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", str(DEFAULT_CHUNK_OVERLAP)))
RETRIEVER_K = int(os.getenv("RETRIEVER_K", str(DEFAULT_RETRIEVER_K)))

ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", DEFAULT_ADMIN_USERNAME)
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", DEFAULT_ADMIN_PASSWORD)
USER_USERNAME = os.getenv("USER_USERNAME", DEFAULT_USER_USERNAME)
USER_PASSWORD = os.getenv("USER_PASSWORD", DEFAULT_USER_PASSWORD)
SESSION_SECRET = os.getenv("SESSION_SECRET")
SESSION_COOKIE_SECURE = (
    os.getenv("SESSION_COOKIE_SECURE", "false").strip().lower()
    in {"true", "1", "yes", "on"}
)
WEB_HOST = os.getenv("WEB_HOST", DEFAULT_WEB_HOST)
WEB_PORT = int(os.getenv("WEB_PORT", str(DEFAULT_WEB_PORT)))

DATABASE_PATH = PROJECT_ROOT / "data" / "hr_assistant.sqlite3"
PROCESSED_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "processed"
CHROMA_DB_PATH = PROJECT_ROOT / "artifacts" / "vector_db"


def _api_key_for(provider: ModelProvider) -> str | None:
    if provider is ModelProvider.OPENAI:
        return OPENAI_API_KEY
    if provider is ModelProvider.GEMINI:
        return GOOGLE_API_KEY
    raise ValueError(f"Unsupported provider {provider!r}.")


def check_config() -> None:
    """Validate selected providers, API credentials, and handbook settings."""
    for provider in (LLM_PROVIDER, EMBEDDING_PROVIDER):
        if not _api_key_for(provider):
            variable = (
                OPENAI_API_KEY_ENV
                if provider is ModelProvider.OPENAI
                else GOOGLE_API_KEY_ENV
            )
            raise RuntimeError(
                f"{variable} is required for the selected {provider.value} provider."
            )

    if LANGSMITH_TRACING in {"true", "1", "yes", "on"} and not LANGSMITH_API_KEY:
        raise RuntimeError(
            "LANGSMITH_TRACING is enabled but LANGSMITH_API_KEY is not set."
        )
    if not HANDBOOK_PATH.is_file():
        raise FileNotFoundError(
            f"Employee Handbook not found at {HANDBOOK_PATH}. "
            "Set HANDBOOK_PATH to the handbook PDF."
        )
    if CHUNK_SIZE <= 0 or CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError(
            "Chunk settings must satisfy 0 <= CHUNK_OVERLAP < CHUNK_SIZE."
        )
    if RETRIEVER_K <= 0:
        raise ValueError("RETRIEVER_K must be greater than zero.")
