"""Google Gemini client with retries and API-key rotation."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence

from legalai.llm.base import LLMError

logger = logging.getLogger(__name__)


def _is_rate_limit(error: Exception) -> bool:
    text = str(error)
    return "429" in text or "RESOURCE_EXHAUSTED" in text or "rate limit" in text.lower()


class GeminiClient:
    """Thin wrapper over ``google-genai``. Switches to the next API key when one is rate-limited."""

    def __init__(
        self,
        model: str,
        api_keys: Sequence[str],
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ):
        keys = [key for key in api_keys if key]
        if not keys:
            raise LLMError(
                "No Gemini API key configured. Set GEMINI_API_KEY in .env (see .env.example)."
            )
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise LLMError("google-genai is not installed: pip install -e '.[datagen]'") from exc

        self.model = model
        self.max_retries = max(1, max_retries)
        self.retry_delay = retry_delay
        self._types = types
        self._clients = [genai.Client(api_key=key) for key in keys]
        self._active = 0

    def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.2,
        max_output_tokens: int | None = None,
    ) -> str:
        config = self._types.GenerateContentConfig(
            temperature=temperature, max_output_tokens=max_output_tokens
        )
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            client = self._clients[self._active]
            try:
                response = client.models.generate_content(
                    model=self.model, contents=prompt, config=config
                )
                text = getattr(response, "text", None)
                if not text or not text.strip():
                    raise LLMError("Gemini returned an empty response")
                return text
            except Exception as exc:  # the SDK raises several unrelated exception types
                last_error = exc
                if _is_rate_limit(exc) and len(self._clients) > 1:
                    self._active = (self._active + 1) % len(self._clients)
                    logger.warning("Rate limited; switching to API key #%d", self._active + 1)
                else:
                    logger.warning(
                        "Gemini attempt %d/%d failed: %s", attempt + 1, self.max_retries, exc
                    )
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2**attempt))
        raise LLMError(
            f"Gemini request failed after {self.max_retries} attempts: {last_error}"
        ) from last_error
