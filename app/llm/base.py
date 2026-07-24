"""Generative AI provider interface.

The task allows GPT, Hugging Face Transformers, or NVIDIA NIM. Rather than
picking one, each is implemented behind this interface and selected by the
`LLM_PROVIDER` env var — so switching model vendors is a config change, not a
code change, and the RAG service never learns which vendor it is talking to.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

SYSTEM_PROMPT = (
    "You are a precise question-answering assistant. Answer the user's question "
    "using ONLY the numbered context passages provided. "
    "If the context does not contain the answer, say so plainly instead of guessing. "
    "Cite the passages you used as [1], [2], and so on. Keep the answer concise."
)

_PROMPT_TEMPLATE = """Context passages:
{context}

Question: {question}

Answer using only the context above, citing passages as [1], [2], etc."""


@dataclass(slots=True)
class LLMResponse:
    """A generated answer plus the metadata needed to display and debug it."""

    text: str
    model: str
    provider: str
    usage: dict[str, Any] | None = None


class BaseLLMProvider(ABC):
    """Base class for generative AI providers."""

    provider_name: str

    @abstractmethod
    def generate(
        self,
        question: str,
        context_passages: list[str],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Answer `question` grounded in `context_passages`.

        Raises:
            LLMError: the provider is misconfigured or the call failed.
        """

    @abstractmethod
    def health(self) -> dict[str, Any]:
        """Report configuration/reachability without raising."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """The active model identifier."""

    @staticmethod
    def build_prompt(question: str, context_passages: list[str]) -> str:
        """Render the retrieval context and question into a single prompt."""
        if context_passages:
            context = "\n\n".join(
                f"[{i}] {passage.strip()}" for i, passage in enumerate(context_passages, start=1)
            )
        else:
            context = "(no relevant passages were retrieved)"
        return _PROMPT_TEMPLATE.format(context=context, question=question.strip())
