"""Chat model factory for supported LLM providers."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from hr_assist_lg_proj.config.settings import (
    GOOGLE_API_KEY,
    LLM_MODEL,
    LLM_PROVIDER,
    OPENAI_API_KEY,
    TEMPERATURE,
)
from hr_assist_lg_proj.constants.app_constants import (
    DEFAULT_CHAT_MODELS,
    GOOGLE_API_KEY_ENV,
    OPENAI_API_KEY_ENV,
)
from hr_assist_lg_proj.enums.model_provider import ModelProvider


def create_chat_model(provider: ModelProvider | None = None) -> BaseChatModel:
    """Create a chat model for the configured or requested provider."""
    selected_provider = provider or LLM_PROVIDER
    model = (
        LLM_MODEL
        if selected_provider is LLM_PROVIDER
        else DEFAULT_CHAT_MODELS[selected_provider]
    )
    if selected_provider is ModelProvider.OPENAI:
        if not OPENAI_API_KEY:
            raise RuntimeError(f"{OPENAI_API_KEY_ENV} is required for OpenAI.")
        return ChatOpenAI(
            model=model,
            temperature=TEMPERATURE,
            api_key=SecretStr(OPENAI_API_KEY),
        )
    if selected_provider is ModelProvider.GEMINI:
        if not GOOGLE_API_KEY:
            raise RuntimeError(f"{GOOGLE_API_KEY_ENV} is required for Gemini.")
        return ChatGoogleGenerativeAI(
            model=model,
            temperature=TEMPERATURE,
            api_key=SecretStr(GOOGLE_API_KEY),
        )
    raise ValueError(f"Unsupported chat provider: {selected_provider!r}.")
