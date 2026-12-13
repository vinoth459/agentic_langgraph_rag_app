"""Embedding model factory for supported providers."""

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from hr_assist_lg_proj.config.settings import (
    EMBEDDING_MODEL,
    EMBEDDING_PROVIDER,
    GOOGLE_API_KEY,
    OPENAI_API_KEY,
)
from hr_assist_lg_proj.constants.app_constants import (
    GOOGLE_API_KEY_ENV,
    OPENAI_API_KEY_ENV,
)
from hr_assist_lg_proj.enums.model_provider import ModelProvider


def create_embeddings() -> Embeddings:
    """Create the configured OpenAI or Gemini embedding model."""
    if EMBEDDING_PROVIDER is ModelProvider.OPENAI:
        if not OPENAI_API_KEY:
            raise RuntimeError(f"{OPENAI_API_KEY_ENV} is required for OpenAI.")
        return OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            api_key=SecretStr(OPENAI_API_KEY),
        )
    if EMBEDDING_PROVIDER is ModelProvider.GEMINI:
        if not GOOGLE_API_KEY:
            raise RuntimeError(f"{GOOGLE_API_KEY_ENV} is required for Gemini.")
        return GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL,
            api_key=SecretStr(GOOGLE_API_KEY),
        )
    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER: {EMBEDDING_PROVIDER.value!r}."
    )
