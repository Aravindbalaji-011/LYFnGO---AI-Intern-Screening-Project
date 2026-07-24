"""Local Hugging Face Transformers provider — the zero-API-key option.

Runs an instruction-tuned model on the local CPU, so the full pipeline is
demonstrable with no account, no key and no network. The default
`Qwen/Qwen2.5-0.5B-Instruct` downloads ~1 GB on first use and answers in a few seconds.

Generation goes through `AutoTokenizer` + `model.generate()` rather than
`transformers.pipeline`. The high-level pipeline task names are not stable
across major releases — v5 removed `text2text-generation` outright — whereas
this API has been unchanged for years and works for encoder-decoder (T5, BART)
and decoder-only (Llama, Qwen, GPT) models alike.

Answers are noticeably shorter and blunter than a hosted 8B+ model's. For the
best quality use `LLM_PROVIDER=nvidia_nim` (also free); this provider exists so
the project never *depends* on a key.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from app.config import settings
from app.llm.base import BaseLLMProvider, LLMResponse
from app.utils.exceptions import LLMError
from app.utils.logging import get_logger

logger = get_logger(__name__)

# Small local models degrade badly on long inputs, so context is capped well
# below the model's window rather than relying on truncation alone.
_MAX_CONTEXT_CHARS = 3500

# Fallback input window when the tokenizer does not report a sane one. Some
# tokenizers report a sentinel of 1e30 for "unbounded".
_DEFAULT_INPUT_TOKENS = 512
_MAX_INPUT_TOKENS = 2048

LOCAL_SYSTEM_PROMPT = (
    "You answer questions using only the context you are given. "
    "Answer in one or two complete sentences. "
    "If the context does not contain the answer, say you do not know."
)


class HuggingFaceProvider(BaseLLMProvider):
    """Generative answers from a locally-run Transformers model."""

    provider_name = "huggingface"

    def __init__(self, model: str | None = None) -> None:
        self._model_name = model or settings.huggingface_model
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._is_encoder_decoder = False
        self._max_input_tokens = _DEFAULT_INPUT_TOKENS
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    # -- lifecycle ------------------------------------------------------------

    def load(self) -> None:
        """Download and instantiate the model. Idempotent and thread-safe."""
        if self._model is not None:
            return

        with self._lock:
            if self._model is not None:
                return

            started = time.perf_counter()
            try:
                from transformers import (
                    AutoConfig,
                    AutoModelForCausalLM,
                    AutoModelForSeq2SeqLM,
                    AutoTokenizer,
                )

                config = AutoConfig.from_pretrained(self._model_name)
                self._is_encoder_decoder = bool(getattr(config, "is_encoder_decoder", False))

                tokenizer = AutoTokenizer.from_pretrained(self._model_name)
                loader = (
                    AutoModelForSeq2SeqLM if self._is_encoder_decoder else AutoModelForCausalLM
                )
                model = loader.from_pretrained(self._model_name)
                model.eval()

                self._tokenizer = tokenizer
                self._model = model
                self._max_input_tokens = self._resolve_input_window(tokenizer, config)
            except Exception as exc:
                raise LLMError(
                    "Could not load the local Hugging Face model.",
                    detail=(
                        f"{self._model_name!r} failed to load: {type(exc).__name__}: {exc}. "
                        "The first run downloads the model, so check network access and "
                        "free disk space, or switch to LLM_PROVIDER=nvidia_nim."
                    ),
                ) from exc

            logger.info(
                "Loaded local Hugging Face model",
                extra={
                    "model": self._model_name,
                    "encoder_decoder": self._is_encoder_decoder,
                    "max_input_tokens": self._max_input_tokens,
                    "load_seconds": round(time.perf_counter() - started, 2),
                },
            )

    @staticmethod
    def _resolve_input_window(tokenizer: Any, config: Any) -> int:
        """Largest input length we are willing to feed the model."""
        candidates = [
            getattr(tokenizer, "model_max_length", None),
            getattr(config, "max_position_embeddings", None),
            getattr(config, "n_positions", None),
        ]
        for value in candidates:
            # Tokenizers signal "no limit" with an absurd sentinel value.
            if isinstance(value, int) and 0 < value <= 1_000_000:
                return min(value, _MAX_INPUT_TOKENS)
        return _DEFAULT_INPUT_TOKENS

    # -- API ------------------------------------------------------------------

    def generate(
        self,
        question: str,
        context_passages: list[str],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.load()
        assert self._model is not None and self._tokenizer is not None  # load() raises otherwise

        import torch

        prompt = self._build_local_prompt(question, context_passages)
        resolved_temperature = (
            settings.llm_temperature if temperature is None else temperature
        )

        inputs = self._encode(prompt)

        kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens or settings.llm_max_tokens,
            "pad_token_id": self._pad_token_id(),
        }
        # temperature is only meaningful when sampling; passing it with
        # do_sample=False is a warning at best and an error at worst.
        if resolved_temperature > 0:
            kwargs.update(do_sample=True, temperature=resolved_temperature, top_p=0.9)
        else:
            kwargs["do_sample"] = False

        try:
            with torch.no_grad():
                output = self._model.generate(**inputs, **kwargs)
        except Exception as exc:
            raise LLMError(
                "Local model inference failed.",
                detail=f"{self._model_name!r} raised {type(exc).__name__}: {exc}",
            ) from exc

        text = self._decode(output, inputs)
        if not text:
            raise LLMError(
                "The local model returned an empty answer.",
                detail=(
                    f"{self._model_name!r} produced no text. Small local models sometimes "
                    "fail on long context — try a lower top_k, or LLM_PROVIDER=nvidia_nim."
                ),
            )

        logger.info(
            "Generated answer",
            extra={
                "provider": self.provider_name,
                "model": self._model_name,
                "passages": len(context_passages),
                "prompt_tokens": int(inputs["input_ids"].shape[1]),
            },
        )

        return LLMResponse(
            text=text,
            model=self._model_name,
            provider=self.provider_name,
            usage={"prompt_tokens": int(inputs["input_ids"].shape[1])},
        )

    def _encode(self, prompt: str) -> Any:
        """Tokenise the prompt, using the model's chat template when it has one.

        Instruction-tuned decoder-only models (Qwen, Llama, Phi) are trained
        with specific role markers and answer poorly without them. T5-style
        models have no template and take the raw string.
        """
        assert self._tokenizer is not None

        template = getattr(self._tokenizer, "chat_template", None)
        if template and not self._is_encoder_decoder:
            try:
                rendered = self._tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": LOCAL_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                return self._tokenizer(
                    rendered,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self._max_input_tokens,
                )
            except Exception as exc:
                # A malformed template must not make the provider unusable.
                logger.warning(
                    "Chat template failed; falling back to a plain prompt",
                    extra={"model": self._model_name, "error": str(exc)},
                )

        return self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self._max_input_tokens,
        )

    def _pad_token_id(self) -> int | None:
        """Decoder-only models often lack a pad token; fall back to EOS."""
        assert self._tokenizer is not None
        return self._tokenizer.pad_token_id or self._tokenizer.eos_token_id

    def _decode(self, output: Any, inputs: Any) -> str:
        """Turn generated token ids into text.

        Decoder-only models echo the prompt back in their output, so those have
        to be sliced off; encoder-decoder models return only the answer.
        """
        assert self._tokenizer is not None

        sequence = output[0]
        if not self._is_encoder_decoder:
            sequence = sequence[inputs["input_ids"].shape[1] :]

        return self._tokenizer.decode(sequence, skip_special_tokens=True).strip()

    def _build_local_prompt(self, question: str, context_passages: list[str]) -> str:
        """Prompt shaped for small instruction-tuned models.

        Deliberately *not* the shared `build_prompt`. Models this size follow
        the citation instruction literally and answer with "[2], [3]" instead of
        prose, so the local prompt drops the citation ask and states the task in
        one plain sentence. Sources still reach the caller — the API returns
        them alongside the answer regardless of what the model cites.
        """
        trimmed: list[str] = []
        budget = _MAX_CONTEXT_CHARS
        for passage in context_passages:
            if budget <= 0:
                break
            snippet = passage.strip()[:budget]
            trimmed.append(snippet)
            budget -= len(snippet)

        context = "\n".join(trimmed) if trimmed else "(no context available)"
        return (
            "Read the context and answer the question in a complete sentence. "
            "Use only the context. If the answer is not there, say you do not know.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question.strip()}\n\n"
            "Answer:"
        )

    def health(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model": self._model_name,
            "base_url": None,
            # Runs locally: never blocked on a missing credential.
            "configured": True,
            "credential_env_var": None,
            "loaded": self._model is not None,
            "note": "Runs locally on CPU; no API key required.",
        }
