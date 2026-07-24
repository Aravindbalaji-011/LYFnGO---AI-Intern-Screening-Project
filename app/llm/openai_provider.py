"""OpenAI GPT provider."""

from __future__ import annotations

from app.config import settings
from app.llm.openai_compatible import OpenAICompatibleProvider

_SIGNUP_HINT = "Create a key at https://platform.openai.com/api-keys (paid account required)."


class OpenAIProvider(OpenAICompatibleProvider):
    """Generative answers via the OpenAI chat-completions API."""

    provider_name = "openai"

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        super().__init__(
            api_key=api_key if api_key is not None else settings.openai_api_key,
            model=model or settings.openai_model,
            base_url=None,  # SDK default
            credential_env_var="OPENAI_API_KEY",
            signup_hint=_SIGNUP_HINT,
        )
