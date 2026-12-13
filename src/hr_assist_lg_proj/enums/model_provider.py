"""LLM provider identifiers supported by chat and embedding factories."""

from enum import Enum


class ModelProvider(str, Enum):
    """Supported provider identifiers from application configuration."""

    OPENAI = "openai"
    GEMINI = "gemini"

    @classmethod
    def from_value(cls, value: str) -> "ModelProvider":
        try:
            return cls(value.strip().lower())
        except ValueError as exc:
            supported = ", ".join(provider.value for provider in cls)
            raise ValueError(
                f"Unsupported model provider {value!r}. "
                f"Choose one of: {supported}."
            ) from exc
