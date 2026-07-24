"""Shared implementation for OpenAI-wire-compatible providers.

NVIDIA NIM exposes the exact OpenAI chat-completions contract, so both it and
OpenAI itself are the same client with a different `base_url` and key. Keeping
that in one place means retry, timeout and error-mapping behaviour can never
drift between the two.
"""

from __future__ import annotations

from typing import Any

from app.config import settings
from app.llm.base import SYSTEM_PROMPT, BaseLLMProvider, LLMResponse
from app.utils.exceptions import LLMError
from app.utils.logging import get_logger

logger = get_logger(__name__)


class OpenAICompatibleProvider(BaseLLMProvider):
    """Chat-completions client for any OpenAI-compatible endpoint."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
        credential_env_var: str = "API_KEY",
        signup_hint: str = "",
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url
        self._credential_env_var = credential_env_var
        self._signup_hint = signup_hint
        self._client: Any | None = None

    @property
    def model_name(self) -> str:
        return self._model

    # -- internals ------------------------------------------------------------

    def _require_client(self) -> Any:
        if not self._api_key:
            raise LLMError(
                f"{self._credential_env_var} is not set.",
                detail=(
                    f"Set {self._credential_env_var} in your .env file. {self._signup_hint} "
                    "Alternatively set LLM_PROVIDER=huggingface to run a local model "
                    "with no API key at all."
                ).strip(),
            )

        if self._client is None:
            try:
                from openai import OpenAI

                kwargs: dict[str, Any] = {
                    "api_key": self._api_key,
                    "timeout": settings.llm_timeout_seconds,
                    "max_retries": 2,
                }
                if self._base_url:
                    kwargs["base_url"] = self._base_url
                self._client = OpenAI(**kwargs)
            except Exception as exc:
                raise LLMError(
                    "Could not initialise the LLM client.",
                    detail=f"{type(exc).__name__}: {exc}",
                ) from exc

        return self._client

    # -- API ------------------------------------------------------------------

    def generate(
        self,
        question: str,
        context_passages: list[str],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        client = self._require_client()
        prompt = self.build_prompt(question, context_passages)

        try:
            completion = client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=(
                    settings.llm_temperature if temperature is None else temperature
                ),
                max_tokens=max_tokens or settings.llm_max_tokens,
            )
        except Exception as exc:
            raise self._map_error(exc) from exc

        if not completion.choices:
            raise LLMError(
                "The model returned no choices.",
                detail=f"Model {self._model!r} responded with an empty choice list.",
            )

        text = (completion.choices[0].message.content or "").strip()
        if not text:
            raise LLMError(
                "The model returned an empty answer.",
                detail=(
                    f"Model {self._model!r} produced no content. It may have hit the "
                    "token limit before emitting text — try raising LLM_MAX_TOKENS."
                ),
            )

        usage = None
        if completion.usage is not None:
            usage = {
                "prompt_tokens": completion.usage.prompt_tokens,
                "completion_tokens": completion.usage.completion_tokens,
                "total_tokens": completion.usage.total_tokens,
            }

        logger.info(
            "Generated answer",
            extra={
                "provider": self.provider_name,
                "model": self._model,
                "passages": len(context_passages),
                "usage": usage,
            },
        )

        return LLMResponse(
            text=text, model=self._model, provider=self.provider_name, usage=usage
        )

    def _map_error(self, exc: Exception) -> LLMError:
        """Turn SDK exceptions into actionable messages."""
        try:
            from openai import (
                APIConnectionError,
                APITimeoutError,
                AuthenticationError,
                NotFoundError,
                RateLimitError,
            )
        except ImportError:
            return LLMError("LLM request failed.", detail=f"{type(exc).__name__}: {exc}")

        if isinstance(exc, AuthenticationError):
            return LLMError(
                "The API key was rejected.",
                detail=(
                    f"{self._credential_env_var} is set but invalid or expired. "
                    f"{self._signup_hint}"
                ).strip(),
            )
        if isinstance(exc, RateLimitError):
            return LLMError(
                "Rate limit or quota exceeded.",
                detail=(
                    "The provider is throttling requests or the free credits are used up. "
                    "Wait and retry, or set LLM_PROVIDER=huggingface to run locally."
                ),
            )
        if isinstance(exc, NotFoundError):
            return LLMError(
                f"Model {self._model!r} was not found.",
                detail="Check the model ID for this provider and update your .env.",
            )
        if isinstance(exc, APITimeoutError):
            return LLMError(
                "The LLM request timed out.",
                detail=f"No response within {settings.llm_timeout_seconds}s.",
            )
        if isinstance(exc, APIConnectionError):
            return LLMError(
                "Could not reach the LLM provider.",
                detail=f"Network error contacting {self._base_url or 'the API'}: {exc}",
            )
        return LLMError("LLM request failed.", detail=f"{type(exc).__name__}: {exc}")

    def health(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model": self._model,
            "base_url": self._base_url,
            "configured": bool(self._api_key),
            "credential_env_var": self._credential_env_var,
        }
