"""Keep hosted-model SDK traffic behind one provider boundary and expose offline fallback."""

from __future__ import annotations

import importlib.util
import json
import math
import re
from dataclasses import dataclass
from typing import Protocol

import structlog

from nidan.agent.offline import OfflineReasoner
from nidan.config.settings import settings

_LOG = structlog.get_logger(__name__)
_JSON_START = re.compile(r"\{", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Carry provider output and usage so the runner can account for each call."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    model: str
    cost_inr: float


@dataclass(frozen=True, slots=True)
class TokenPricing:
    """Supply dated per-token rates only when the experiment has approved model pricing."""

    input_usd_per_million: float
    output_usd_per_million: float
    usd_to_inr: float

    def cost_inr(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Translate token usage using the run's fixed rates rather than a live FX lookup."""
        rates = (self.input_usd_per_million, self.output_usd_per_million, self.usd_to_inr)
        if any(not math.isfinite(value) or value < 0 for value in rates):
            raise ValueError("pricing rates must be finite and nonnegative")
        usd = (prompt_tokens * self.input_usd_per_million + completion_tokens * self.output_usd_per_million) / 1_000_000
        return usd * self.usd_to_inr


class Provider(Protocol):
    """Describe the shared provider contract used by all reasoning nodes."""

    name: str
    family: str

    def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse: ...


class OfflineProvider:
    """Wrap rule-based reasoning in the same response shape as hosted providers."""

    name = "offline"
    family = "rules"

    def __init__(self, reasoner: OfflineReasoner | None = None) -> None:
        self._reasoner = reasoner or OfflineReasoner()

    def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
        """Return deterministic output with zero token cost for a local rule-based call."""
        del cheap
        text = self._reasoner.complete(system, user)
        return LLMResponse(text, 0, 0, "offline-rules-v1", 0.0)


class AnthropicProvider:
    """Call Claude through the approved SDK while preserving model and cost accounting."""

    name = "anthropic"
    family = "claude"

    def __init__(
        self,
        *,
        client: object | None = None,
        model: str | None = None,
        cheap_model: str | None = None,
        pricing: TokenPricing | None = None,
        cheap_pricing: TokenPricing | None = None,
    ) -> None:
        self.model = model or settings.llm_model_version or settings.llm_model
        self.cheap_model = cheap_model or settings.llm_model_cheap_version or settings.llm_model_cheap
        self._pricing = pricing
        self._cheap_pricing = cheap_pricing
        if self._pricing is None:
            raise RuntimeError("pricing for the selected Anthropic model must be pinned before provider setup")
        if client is None:
            try:
                from anthropic import Anthropic
            except ImportError as exc:
                raise RuntimeError(
                    "Anthropic SDK is not installed; use the offline provider or install the approved SDK"
                ) from exc
            if not settings.anthropic_api_key.get_secret_value():
                raise RuntimeError("NIDAN_ANTHROPIC_API_KEY is required for hosted inference")
            client = Anthropic(api_key=settings.anthropic_api_key.get_secret_value())
        self._client = client

    def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
        """Use the configured model and return exact token usage for deterministic costing."""
        if cheap and self._cheap_pricing is None:
            raise RuntimeError("pricing for the selected cheap Anthropic model must be pinned before a paid run")
        model = self.cheap_model if cheap else self.model
        pricing = self._cheap_pricing if cheap else self._pricing
        result = self._client.messages.create(
            model=model,
            max_tokens=4096,
            temperature=settings.llm_temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(str(block.text) for block in result.content if hasattr(block, "text"))
        prompt_tokens = int(result.usage.input_tokens)
        completion_tokens = int(result.usage.output_tokens)
        return LLMResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=model,
            cost_inr=_priced_cost(pricing, prompt_tokens, completion_tokens, model),
        )


class OpenAIProvider:
    """Call the independent GPT family through the approved SDK for later judge work."""

    name = "openai"
    family = "gpt"

    def __init__(
        self,
        *,
        client: object | None = None,
        model: str | None = None,
        pricing: TokenPricing | None = None,
    ) -> None:
        self.model = model or settings.judge_deployment
        if not self.model:
            raise ValueError("judge_deployment must name a pinned OpenAI model")
        self._pricing = pricing
        if self._pricing is None:
            raise RuntimeError(f"pricing for {self.model} must be pinned before provider setup")
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError("OpenAI SDK is not installed; install the approved SDK before judge runs") from exc
            if not settings.openai_api_key.get_secret_value():
                raise RuntimeError("NIDAN_OPENAI_API_KEY is required for hosted judging")
            client = OpenAI(api_key=settings.openai_api_key.get_secret_value())
        self._client = client

    def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
        """Return one deterministic chat completion with its provider-reported usage."""
        del cheap
        if self._pricing is None:
            raise RuntimeError(f"pricing for {self.model} must be pinned before a paid judge call")
        result = self._client.chat.completions.create(
            model=self.model,
            temperature=settings.llm_temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        choice = result.choices[0]
        text = choice.message.content
        if not isinstance(text, str):
            raise TypeError("OpenAI returned a non-text completion")
        prompt_tokens = int(result.usage.prompt_tokens)
        completion_tokens = int(result.usage.completion_tokens)
        return LLMResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=self.model,
            cost_inr=_priced_cost(self._pricing, prompt_tokens, completion_tokens, self.model),
        )


def build_provider() -> Provider:
    """Select a configured generator, falling back to rules when hosted access is absent."""
    if settings.llm_provider == "offline":
        return OfflineProvider()
    if settings.llm_provider == "anthropic":
        return _hosted_generator()
    if importlib.util.find_spec("anthropic") is None or not settings.anthropic_api_key.get_secret_value():
        return OfflineProvider()
    return _hosted_generator()


def configured_pricing(model: str) -> TokenPricing:
    """Refuse fabricated rates so every paid experiment has explicit, fingerprinted cost inputs."""
    rates = settings.token_pricing.get(model)
    if rates is None or any(not math.isfinite(value) or value < 0 for value in rates) or settings.usd_to_inr is None:
        raise RuntimeError(f"NIDAN_TOKEN_PRICING must contain approved nonnegative rates for {model}")
    return TokenPricing(rates[0], rates[1], settings.usd_to_inr)


def build_judge_provider() -> Provider | None:
    """Keep no-key runs free while refusing an explicitly requested but unconfigured judge."""
    if not settings.openai_api_key.get_secret_value():
        if settings.judge_provider == "openai":
            raise RuntimeError("NIDAN_OPENAI_API_KEY is required for the selected judge")
        return None
    if not re.search(r"\d{4}-\d{2}-\d{2}", settings.judge_deployment):
        raise ValueError("judge_deployment must be a dated model version")
    return OpenAIProvider(pricing=configured_pricing(settings.judge_deployment))


def _hosted_generator() -> Provider:
    for model in (settings.llm_model_version, settings.llm_model_cheap_version):
        if not re.search(r"(?:\d{4}-\d{2}-\d{2}|\d{8})", model):
            raise ValueError("both generator models must be pinned to dated versions")
    return AnthropicProvider(
        pricing=configured_pricing(settings.llm_model_version),
        cheap_pricing=configured_pricing(settings.llm_model_cheap_version),
    )


class MeteredProvider:
    """Expose per-node token totals without adding usage fields to the frozen verdict contract."""

    def __init__(self, provider: Provider) -> None:
        self.provider = provider
        self.name = provider.name
        self.family = provider.family
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cost_inr = 0.0

    def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
        response = self.provider.complete(system, user, cheap=cheap)
        self.prompt_tokens += response.prompt_tokens
        self.completion_tokens += response.completion_tokens
        self.cost_inr += response.cost_inr
        return response


def extract_json_object(text: str) -> dict[str, object]:
    """Extract one JSON object from plain or fenced model output without trusting prose."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.IGNORECASE)
    for match in _JSON_START.finditer(stripped):
        end = _matching_brace(stripped, match.start())
        if end is None:
            continue
        try:
            result = json.loads(stripped[match.start() : end + 1])
        except json.JSONDecodeError:
            continue
        if isinstance(result, dict):
            return result
    raise ValueError("provider response did not contain a valid JSON object")


def _matching_brace(text: str, start: int) -> int | None:
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        character = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return index
    return None


def _priced_cost(
    pricing: TokenPricing | None,
    prompt_tokens: int,
    completion_tokens: int,
    model: str,
) -> float:
    if pricing is None:
        raise RuntimeError(f"pricing for {model} must be pinned before a paid run")
    return pricing.cost_inr(prompt_tokens, completion_tokens)
