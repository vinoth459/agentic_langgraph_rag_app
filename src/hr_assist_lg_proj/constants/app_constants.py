"""Stable defaults and identifiers for the employee guide assistant."""

from typing import Final

from hr_assist_lg_proj.enums.model_provider import ModelProvider

APP_NAME: Final = "PROITBRIDGE Employee Guide Assistant"
DEFAULT_LANGSMITH_PROJECT: Final = "employee-guide-assistant"

DEFAULT_LLM_PROVIDER: Final = ModelProvider.OPENAI
DEFAULT_CHAT_MODELS: Final[dict[ModelProvider, str]] = {
    ModelProvider.OPENAI: "gpt-4.1-mini",
    ModelProvider.GEMINI: "gemini-2.5-flash",
}
DEFAULT_EMBEDDING_MODELS: Final[dict[ModelProvider, str]] = {
    ModelProvider.OPENAI: "text-embedding-3-small",
    ModelProvider.GEMINI: "models/gemini-embedding-001",
}

OPENAI_API_KEY_ENV: Final = "OPENAI_API_KEY"
GOOGLE_API_KEY_ENV: Final = "GOOGLE_API_KEY"
GEMINI_API_KEY_ENV: Final = "GEMINI_API_KEY"

DEFAULT_LOG_LEVEL: Final = "INFO"
DEFAULT_TEMPERATURE: Final = 0.0
DEFAULT_HANDBOOK_FILENAME: Final = "PROITBRIDGE_Employee_Handbook_2026_1.pdf"
DEFAULT_CHUNK_SIZE: Final = 1000
DEFAULT_CHUNK_OVERLAP: Final = 150
DEFAULT_RETRIEVER_K: Final = 4
DEFAULT_ADMIN_USERNAME: Final = "admin"
DEFAULT_ADMIN_PASSWORD: Final = "admin"
DEFAULT_USER_USERNAME: Final = "user"
DEFAULT_USER_PASSWORD: Final = "user"
DEFAULT_WEB_HOST: Final = "127.0.0.1"
DEFAULT_WEB_PORT: Final = 8000
MAX_UPLOAD_BYTES: Final = 25 * 1024 * 1024
MAX_CONTEXT_MESSAGES: Final = 40
