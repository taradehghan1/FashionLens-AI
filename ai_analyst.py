"""
ai_analyst.py
-------------
Connection to the Large Language Model (Google Gemini API, official
`google-genai` Python SDK).

* `LLMClient.generate()` sends one prompt and returns an `LLMResult` with the
  text, response time, token usage and model name.
* Errors (missing key, rate limits, server errors) are handled with retries
  and clear messages instead of crashing the app.
* Without an API key the client runs in DEMO MODE: it returns a clearly
  labelled placeholder message instead of a fake AI answer.
* Identical requests are cached in memory to avoid paying twice.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import config
from prompts import SYSTEM_INSTRUCTION

DEMO_MESSAGE = (
    "**DEMO MODE - this is not an AI response.**\n\n"
    "No LLM API key is configured, so no request was sent to the model. "
    "Add `LLM_API_KEY` to your `.env` file (see README) and restart the app to "
    "generate real responses. The prompt that *would* be sent is shown above."
)


@dataclass
class LLMResult:
    """Everything we want to record about one LLM call."""

    text: str
    model: str
    is_live: bool
    response_time_s: float = 0.0
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    error: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    @property
    def ok(self) -> bool:
        return self.is_live and self.error is None


class LLMClient:
    """Thin wrapper around the Gemini API with retries, caching and demo mode."""

    def __init__(self, api_key: str | None = None, model: str | None = None,
                 temperature: float | None = None, max_output_tokens: int | None = None) -> None:
        self.api_key = api_key if api_key is not None else config.LLM_API_KEY
        self.model = model or config.LLM_MODEL
        self.temperature = config.LLM_TEMPERATURE if temperature is None else temperature
        self.max_output_tokens = max_output_tokens or config.LLM_MAX_OUTPUT_TOKENS
        self._cache: dict[str, LLMResult] = {}
        self._client = None
        self.demo_mode = not (self.api_key and "your_api_key" not in self.api_key.lower())
        if not self.demo_mode:
            from google import genai  # imported lazily so tests run without it

            self._client = genai.Client(api_key=self.api_key)

    def _cache_key(self, prompt: str, system: str) -> str:
        raw = f"{self.model}|{self.temperature}|{self.max_output_tokens}|{system}|{prompt}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def generate(self, prompt: str, system: str = SYSTEM_INSTRUCTION, use_cache: bool = True,
                 json_output: bool = False) -> LLMResult:
        """Send a prompt to the model and return an LLMResult (never raises)."""
        if self.demo_mode:
            return LLMResult(text=DEMO_MESSAGE, model=self.model, is_live=False)

        key = self._cache_key(prompt, system)
        if use_cache and key in self._cache:
            return self._cache[key]

        from google.genai import errors, types

        cfg = types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            response_mime_type="application/json" if json_output else None,
        )
        last_error = ""
        for attempt in range(1, config.LLM_MAX_RETRIES + 1):
            start = time.perf_counter()
            try:
                response = self._client.models.generate_content(model=self.model, contents=prompt, config=cfg)
                elapsed = time.perf_counter() - start
                usage = getattr(response, "usage_metadata", None)
                text = response.text or ""
                if not text:
                    text = "(The model returned an empty response - it may have been blocked by safety filters.)"
                result = LLMResult(
                    text=text,
                    model=self.model,
                    is_live=True,
                    response_time_s=round(elapsed, 2),
                    prompt_tokens=getattr(usage, "prompt_token_count", None),
                    output_tokens=getattr(usage, "candidates_token_count", None),
                    total_tokens=getattr(usage, "total_token_count", None),
                )
                self._cache[key] = result
                return result
            except errors.APIError as exc:
                code = getattr(exc, "code", None)
                last_error = f"API error {code}: {getattr(exc, 'message', exc)}"
                # 429 = rate limit, 5xx = temporary server problem -> retry with back-off.
                if code == 429 or (isinstance(code, int) and code >= 500):
                    time.sleep(min(2 ** attempt * 2, 30))
                    continue
                break  # 400/401/403/404: retrying will not help (bad key, wrong model name...)
            except Exception as exc:  # network problems etc.
                last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(2 * attempt)
        hint = ""
        if "404" in last_error:
            hint = " Check that LLM_MODEL in .env is a currently available model name."
        elif "401" in last_error or "403" in last_error or "API key" in last_error:
            hint = " Check that LLM_API_KEY in .env is correct."
        return LLMResult(text=f"Request failed. {last_error}.{hint}", model=self.model, is_live=True, error=last_error)


def format_history(messages: list[dict[str, str]], max_turns: int = 3) -> str:
    """Keep only the last few chat turns to control context length."""
    recent = messages[-max_turns * 2:]
    return "\n".join(f"{m['role'].upper()}: {m['content'][:800]}" for m in recent)
