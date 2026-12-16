"""LLM clients. Add a provider by implementing :class:`LLMClient` and registering it below."""

from __future__ import annotations

import os
from typing import Any

from legalai.llm.base import LLMClient, LLMError
from legalai.llm.parsing import parse_json

__all__ = ["LLMClient", "LLMError", "create_llm", "parse_json"]


def create_llm(config: dict[str, Any]) -> LLMClient:
    """Build the LLM client described by the ``llm`` config section."""
    provider = str(config.get("provider", "gemini")).lower()
    if provider == "gemini":
        from legalai.llm.gemini import GeminiClient

        key_envs = config.get("api_key_env") or ["GEMINI_API_KEY"]
        if isinstance(key_envs, str):
            key_envs = [key_envs]
        return GeminiClient(
            model=config.get("model", "gemini-2.5-flash"),
            api_keys=[os.getenv(name, "") for name in key_envs],
            max_retries=int(config.get("max_retries", 3)),
            retry_delay=float(config.get("retry_delay", 2.0)),
        )
    raise ValueError(
        f"Unsupported LLM provider '{provider}'. Implement legalai.llm.base.LLMClient "
        "and register it in legalai.llm.create_llm."
    )
