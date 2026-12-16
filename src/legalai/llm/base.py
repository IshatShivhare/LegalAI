"""Provider-agnostic LLM interface used by every data-generation stage."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


class LLMError(RuntimeError):
    """Raised when an LLM request fails after all retries."""


@runtime_checkable
class LLMClient(Protocol):
    """Anything with this method can drive the pipeline (Gemini, a local model, a test fake)."""

    def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.2,
        max_output_tokens: int | None = None,
    ) -> str:
        """Return the model's text completion for ``prompt``."""
        ...
