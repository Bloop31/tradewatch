"""Provider-agnostic LLM client.

The narrator only depends on the LLMClient protocol. Gemini is the default
provider; tests use FakeLLM so CI never needs an API key or network access.
"""

from __future__ import annotations

from typing import Protocol

from tradewatch.common.config import Settings


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    name: str

    def generate_json(self, prompt: str) -> str:
        """Return the model's raw JSON text. Raise LLMError on failure."""
        ...


class GeminiClient:
    def __init__(self, api_key: str, model: str) -> None:
        from google import genai  # imported lazily so tests don't need it configured

        if not api_key or not model:
            raise LLMError("GEMINI_API_KEY and LLM_MODEL must be set in .env")
        self._client = genai.Client(api_key=api_key)
        self.model = model
        self.name = f"gemini:{model}"

    def generate_json(self, prompt: str) -> str:
        try:
            resp = self._client.models.generate_content(
                model=self.model, contents=prompt,
                config={"response_mime_type": "application/json", "temperature": 0.2},
            )
        except Exception as exc:  # network errors, 429 rate limits, etc.
            raise LLMError(str(exc)) from exc
        if not resp.text:
            raise LLMError("empty response")
        return resp.text


class FakeLLM:
    """Returns a canned response. Used in tests."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.name = "fake"
        self.calls = 0

    def generate_json(self, prompt: str) -> str:
        self.calls += 1
        return self.response


def make_client(settings: Settings) -> LLMClient | None:
    """None means 'no LLM': every alert gets the deterministic template narrative."""
    if settings.llm_provider.lower() == "gemini":
        return GeminiClient(settings.gemini_api_key, settings.llm_model)
    return None
