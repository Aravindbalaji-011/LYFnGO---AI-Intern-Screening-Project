"""Pluggable generative AI providers: NVIDIA NIM, OpenAI, local Hugging Face."""

from app.llm.base import BaseLLMProvider, LLMResponse
from app.llm.factory import (
    AVAILABLE_PROVIDERS,
    build_provider,
    get_llm_provider,
    reset_llm_provider,
)
from app.llm.huggingface import HuggingFaceProvider
from app.llm.nvidia_nim import NvidiaNIMProvider
from app.llm.openai_provider import OpenAIProvider

__all__ = [
    "AVAILABLE_PROVIDERS",
    "BaseLLMProvider",
    "HuggingFaceProvider",
    "LLMResponse",
    "NvidiaNIMProvider",
    "OpenAIProvider",
    "build_provider",
    "get_llm_provider",
    "reset_llm_provider",
]
