"""NVIDIA NIM provider.

NIM hosts open models (Llama, Mistral, Nemotron, Qwen) behind an
OpenAI-compatible endpoint, and hands out a free API key with no credit card —
which makes it the recommended default for running this project.

Get a key:
  1. https://build.nvidia.com  -> sign in with Google/email
  2. open any model, e.g. meta/llama-3.1-8b-instruct
  3. click "Get API Key" and copy the `nvapi-...` value into NVIDIA_API_KEY
"""

from __future__ import annotations

from app.config import settings
from app.llm.openai_compatible import OpenAICompatibleProvider

_SIGNUP_HINT = (
    "Get a free key at https://build.nvidia.com (sign in, open any model, "
    '"Get API Key") — no credit card required.'
)


class NvidiaNIMProvider(OpenAICompatibleProvider):
    """Generative answers via NVIDIA NIM's hosted inference API."""

    provider_name = "nvidia_nim"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
    ) -> None:
        super().__init__(
            api_key=api_key if api_key is not None else settings.nvidia_api_key,
            model=model or settings.nvidia_model,
            base_url=base_url or settings.nvidia_base_url,
            credential_env_var="NVIDIA_API_KEY",
            signup_hint=_SIGNUP_HINT,
        )
