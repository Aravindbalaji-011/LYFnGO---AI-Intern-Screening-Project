"""Provider selection.

One place that turns the `LLM_PROVIDER` env var into a concrete provider, so
adding a vendor means registering it here and nothing else changes.
"""

from __future__ import annotations

import threading

from app.config import LLMProviderName, settings
from app.llm.base import BaseLLMProvider
from app.llm.huggingface import HuggingFaceProvider
from app.llm.nvidia_nim import NvidiaNIMProvider
from app.llm.openai_provider import OpenAIProvider
from app.utils.exceptions import LLMError
from app.utils.logging import get_logger

logger = get_logger(__name__)

_PROVIDERS: dict[str, type[BaseLLMProvider]] = {
    "nvidia_nim": NvidiaNIMProvider,
    "openai": OpenAIProvider,
    "huggingface": HuggingFaceProvider,
}

AVAILABLE_PROVIDERS = tuple(_PROVIDERS)

_provider: BaseLLMProvider | None = None
_lock = threading.Lock()


def build_provider(name: LLMProviderName | str | None = None) -> BaseLLMProvider:
    """Construct a provider by name (uncached)."""
    resolved = (name or settings.llm_provider).strip().lower()

    provider_class = _PROVIDERS.get(resolved)
    if provider_class is None:
        raise LLMError(
            f"Unknown LLM provider {resolved!r}.",
            detail=f"Set LLM_PROVIDER to one of: {', '.join(AVAILABLE_PROVIDERS)}.",
        )

    return provider_class()


def get_llm_provider() -> BaseLLMProvider:
    """Return the process-wide provider singleton.

    Cached because HuggingFaceProvider holds a multi-hundred-MB model and the
    HTTP clients keep pooled connections.
    """
    global _provider
    if _provider is None:
        with _lock:
            if _provider is None:
                _provider = build_provider()
                logger.info(
                    "LLM provider selected",
                    extra={
                        "provider": _provider.provider_name,
                        "model": _provider.model_name,
                    },
                )
    return _provider


def reset_llm_provider() -> None:
    """Drop the cached singleton. Used by tests to inject a stub provider."""
    global _provider
    with _lock:
        _provider = None
