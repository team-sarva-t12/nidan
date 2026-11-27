"""Keep hosted-model SDK traffic behind one provider boundary and expose offline fallback.

All model calls in the project go through this module (baseline non-negotiable: one module may
import a model SDK). Providers are selected purely from settings, so switching between the
offline reasoner, Anthropic, OpenAI, or any OpenAI-compatible endpoint is a .env change.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import time
from dataclasses import dataclass
from typing import Protocol

import structlog

from nidan.agent.offline import OfflineReasoner
from nidan.config.settings import settings

_LOG = structlog.get_logger(__name__)


def describe_error(exc: BaseException, limit: int = 300) -> str:
    """A short, readable cause for a failed model or tool call: the class, HTTP status and the provider's own
    message (e.g. Anthropic's "Your credit balance is too low ..." on a 400), never the request or a key."""
    body = getattr(exc, "body", None)
    detail = None
    if isinstance(body, dict):
        error = body.get("error")
        detail = error.get("message") if isinstance(error, dict) else body.get("message")
    detail = str(detail or getattr(exc, "message", None) or exc or "").strip()
    status = getattr(exc, "status_code", None)
    text = type(exc).__name__ + (f" (HTTP {status})" if isinstance(status, int) else "")
    text += f": {detail}" if detail else ""
    return text if len(text) <= limit else text[: limit - 1] + "…"
_JSON_START = re.compile(r"\{", re.MULTILINE)
# Every reasoning request is compact JSON with a "task" field; reading it names the trace generation.
_TASK_FIELD = re.compile(r'"task":\s*"([a-z_]+)"')


class ModelVersionMismatchError(RuntimeError):
    """A reply came from a different model snapshot than the one this run is pinned to.

    Raised rather than recorded: continuing would silently mix two models in one result. It is a
    RuntimeError, so reasoning nodes do not treat it as a malformed reply; the runner fails the case.
    """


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


@dataclass(frozen=True, slots=True)
class ModelRoute:
    """What to request, which snapshot replies must report, and how to price it.

    Separating the requested name from the pinned snapshot lets a run stay pinned on endpoints
    that accept only an alias: the alias is requested and every reply's reported model is checked.
    """

    request: str
    snapshot: str | None
    pricing: TokenPricing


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
        snapshot: str | None = None,
        cheap_snapshot: str | None = None,
    ) -> None:
        self.model = model or settings.llm_model_version or settings.llm_model
        self.cheap_model = cheap_model or settings.llm_model_cheap_version or settings.llm_model_cheap or self.model
        self._snapshot = snapshot
        self._cheap_snapshot = cheap_snapshot
        self._pricing = pricing
        self._cheap_pricing = cheap_pricing
        if self._pricing is None:
            raise RuntimeError("pricing for the selected Anthropic model must be pinned before provider setup")
        if client is None:
            try:
                from anthropic import Anthropic
            except ImportError as exc:
                raise RuntimeError(
                    "Anthropic SDK is not installed; install requirements-hosted.txt or use the offline provider"
                ) from exc
            if not settings.anthropic_api_key.get_secret_value():
                raise RuntimeError("NIDAN_ANTHROPIC_API_KEY is required for hosted inference")
            client = Anthropic(
                api_key=settings.anthropic_api_key.get_secret_value(),
                base_url=settings.anthropic_base_url or None,
                timeout=settings.llm_timeout_s,
                max_retries=settings.llm_max_retries,
            )
        self._client = client

    def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
        """Use the configured model and return exact token usage for deterministic costing."""
        if cheap and self._cheap_pricing is None:
            raise RuntimeError("pricing for the selected cheap Anthropic model must be pinned before a paid run")
        model = self.cheap_model if cheap else self.model
        pricing = self._cheap_pricing if cheap else self._pricing
        # No temperature/top_p/top_k: current Claude models reject sampling parameters (API version
        # 2026-10-21 rejects them on every model). Determinism comes from the pinned model plus fixed
        # effort and thinking settings, all of which are in the ablation fingerprint.
        request: dict[str, object] = {
            "model": model,
            "max_tokens": settings.llm_max_output_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        thinking = _anthropic_thinking(model)
        if thinking is not None:
            request["thinking"] = thinking
        if settings.llm_effort:
            request["output_config"] = {"effort": settings.llm_effort}
        result = self._client.messages.create(**request)
        snapshot = self._cheap_snapshot if cheap else self._snapshot
        reported = _verified_model(getattr(result, "model", None), model, snapshot)
        stop_reason = getattr(result, "stop_reason", None)
        if stop_reason in {"max_tokens", "refusal"}:
            # Logged by reason only (never content); the reasoning node then records the unusable reply.
            _LOG.warning("model_reply_incomplete", model=model, stop_reason=stop_reason)
        # Read only text blocks: thinking models return thinking blocks first, whose text is not the answer.
        text = "".join(
            str(block.text)
            for block in result.content
            if getattr(block, "type", "text") == "text" and hasattr(block, "text")
        )
        prompt_tokens = int(result.usage.input_tokens)
        completion_tokens = int(result.usage.output_tokens)
        return LLMResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=reported,
            cost_inr=_priced_cost(pricing, prompt_tokens, completion_tokens, model),
        )


class OpenAIProvider:
    """Call any OpenAI-compatible chat endpoint: OpenAI itself, or a proxy set by openai_base_url.

    The same class serves as the generator (llm_provider=openai) and as the independent judge;
    family 'gpt' lets the judge guard refuse a judge from the generator's own family.
    """

    name = "openai"
    family = "gpt"

    def __init__(
        self,
        *,
        client: object | None = None,
        model: str | None = None,
        pricing: TokenPricing | None = None,
        cheap_model: str | None = None,
        cheap_pricing: TokenPricing | None = None,
        snapshot: str | None = None,
        cheap_snapshot: str | None = None,
        json_mode: bool = False,
        seed: int | None = None,
    ) -> None:
        self.model = model or settings.judge_deployment
        if not self.model:
            raise ValueError("an OpenAI model name is required (NIDAN_LLM_MODEL or NIDAN_JUDGE_DEPLOYMENT)")
        self.cheap_model = cheap_model or self.model
        self._pricing = pricing
        self._cheap_pricing = cheap_pricing or (pricing if self.cheap_model == self.model else None)
        self._snapshot = snapshot
        self._cheap_snapshot = cheap_snapshot if cheap_model else snapshot
        self._json_mode = json_mode
        self._seed = seed
        if self._pricing is None:
            raise RuntimeError(f"pricing for {self.model} must be pinned before provider setup")
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError("OpenAI SDK is not installed; install requirements-hosted.txt") from exc
            if not settings.openai_api_key.get_secret_value():
                raise RuntimeError("NIDAN_OPENAI_API_KEY is required for OpenAI-compatible inference")
            client = OpenAI(
                api_key=settings.openai_api_key.get_secret_value(),
                base_url=settings.openai_base_url or None,
                timeout=settings.llm_timeout_s,
                max_retries=settings.llm_max_retries,
            )
        self._client = client

    def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
        """Return one deterministic chat completion with its provider-reported usage."""
        if cheap and self._cheap_pricing is None:
            raise RuntimeError(f"pricing for the cheap model {self.cheap_model} must be pinned before a paid run")
        model = self.cheap_model if cheap else self.model
        pricing = self._cheap_pricing if cheap else self._pricing
        if pricing is None:
            raise RuntimeError(f"pricing for {model} must be pinned before a paid call")
        request: dict[str, object] = {
            "model": model,
            "temperature": settings.llm_temperature,
            "max_tokens": settings.llm_max_output_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self._json_mode:
            # Guarantees a syntactically valid JSON object; the schema itself is stated in the prompt.
            request["response_format"] = {"type": "json_object"}
        if self._seed is not None:
            request["seed"] = self._seed
        result = self._client.chat.completions.create(**request)
        snapshot = self._cheap_snapshot if cheap else self._snapshot
        reported = _verified_model(getattr(result, "model", None), model, snapshot)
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
            model=reported,
            cost_inr=_priced_cost(pricing, prompt_tokens, completion_tokens, model),
        )


def build_provider() -> Provider:
    """Select the generator from settings; 'auto' prefers a configured hosted provider, else offline."""
    if settings.llm_provider == "offline":
        return OfflineProvider()
    if settings.llm_provider == "anthropic":
        return _anthropic_generator()
    if settings.llm_provider == "openai":
        return _openai_generator()
    if importlib.util.find_spec("anthropic") is not None and settings.anthropic_api_key.get_secret_value():
        return _anthropic_generator()
    if importlib.util.find_spec("openai") is not None and settings.openai_api_key.get_secret_value():
        return _openai_generator()
    return OfflineProvider()


def configured_pricing(model: str) -> TokenPricing:
    """Refuse fabricated rates so every paid experiment has explicit, fingerprinted cost inputs."""
    rates = settings.token_pricing.get(model)
    if rates is None or any(not math.isfinite(value) or value < 0 for value in rates) or settings.usd_to_inr is None:
        raise RuntimeError(
            f"NIDAN_TOKEN_PRICING must contain approved nonnegative rates for {model}, and NIDAN_USD_TO_INR must be set"
        )
    return TokenPricing(rates[0], rates[1], settings.usd_to_inr)


def model_route(model: str, version: str, *, label: str) -> ModelRoute:
    """Resolve what to request, the snapshot replies must report, and the price to charge.

    A pinned run names the exact model id every reply must report. That id need not contain a date:
    Anthropic's current ids (e.g. claude-sonnet-5-5) are fixed versions without one. The guarantee is
    the per-reply check in _verified_model, so pinning a moving alias fails on the first reply rather
    than passing silently. An unpinned run needs the explicit testing switch (allow_unpinned_model),
    which is part of the fingerprint, so such runs stay identifiable. Pricing is looked up by the
    pinned id when set, otherwise by the requested name.
    """
    snapshot = version or None
    if snapshot is None and not settings.allow_unpinned_model:
        raise ValueError(
            f"{label} must be pinned: set its _VERSION setting to the exact model id replies report "
            "(e.g. gpt-4o-mini-2024-07-18 or claude-sonnet-5-5), or NIDAN_ALLOW_UNPINNED_MODEL=true for testing"
        )
    return ModelRoute(request=model, snapshot=snapshot, pricing=configured_pricing(snapshot or model))


def build_judge_provider() -> Provider | None:
    """Keep no-key runs free while refusing an explicitly requested but unconfigured judge.

    With judge_provider 'auto', a judge is used only when both a key and a judge model are set;
    the generator may share the OpenAI key, which alone must not switch a judge on.
    """
    configured = settings.openai_api_key.get_secret_value() and settings.judge_deployment
    if not configured:
        if settings.judge_provider == "openai":
            missing = "NIDAN_OPENAI_API_KEY" if not settings.openai_api_key.get_secret_value() else "deployment"
            raise RuntimeError(f"the selected judge is not configured: missing {missing}")
        return None
    route = model_route(settings.judge_deployment, settings.judge_model_version or settings.judge_deployment,
                        label="judge model")
    return OpenAIProvider(model=route.request, pricing=route.pricing, snapshot=route.snapshot, json_mode=True)


def _anthropic_generator() -> Provider:
    main, cheap = _generator_routes()
    return AnthropicProvider(
        model=main.request,
        cheap_model=cheap.request,
        pricing=main.pricing,
        cheap_pricing=cheap.pricing,
        snapshot=main.snapshot,
        cheap_snapshot=cheap.snapshot,
    )


def _openai_generator() -> Provider:
    main, cheap = _generator_routes()
    return OpenAIProvider(
        model=main.request,
        cheap_model=cheap.request,
        pricing=main.pricing,
        cheap_pricing=cheap.pricing,
        snapshot=main.snapshot,
        cheap_snapshot=cheap.snapshot,
        json_mode=settings.llm_json_mode,
        seed=settings.llm_seed,
    )


def _generator_routes() -> tuple[ModelRoute, ModelRoute]:
    """The planner (cheap) route defaults to the main model when no separate cheap model is set."""
    main = model_route(settings.llm_model, settings.llm_model_version, label="generator model")
    if not settings.llm_model_cheap:
        return main, main
    cheap = model_route(settings.llm_model_cheap, settings.llm_model_cheap_version, label="cheap model")
    return main, cheap


def _anthropic_thinking(model: str) -> dict[str, str] | None:
    """Translate llm_thinking into the request field the given Claude model accepts.

    'default' sends nothing, so the model uses its own default (adaptive thinking on current models).
    'off' differs by model: Claude Sonnet 5.5 rejects {"type": "disabled"} and turns thinking off with
    {"type": "between_tools"}, which no other model accepts. Models that cannot turn thinking off at
    all (e.g. Claude Opus 5.5) reject either form, and that 400 surfaces as a failed case, not silently.
    """
    if settings.llm_thinking == "adaptive":
        return {"type": "adaptive"}
    if settings.llm_thinking == "off":
        return {"type": "between_tools"} if model.startswith("claude-sonnet-5-5") else {"type": "disabled"}
    return None


def _verified_model(reported: object, requested: str, snapshot: str | None) -> str:
    """Return the model a reply reports, failing if it is not the pinned snapshot."""
    actual = reported if isinstance(reported, str) and reported else requested
    if snapshot is not None and actual != snapshot:
        raise ModelVersionMismatchError(
            f"reply came from {actual!r} but this run is pinned to {snapshot!r}; refusing to mix models"
        )
    return actual


class MeteredProvider:
    """Expose per-node token totals without adding usage fields to the frozen verdict contract.

    With record_calls on, each call is also kept as an event (timing, task, model, usage, cost,
    failure) for trace export. Prompt and reply text are kept only when capture_text is on, so
    content never leaves the process unless tracing is explicitly configured to send it.
    """

    def __init__(self, provider: Provider, *, record_calls: bool = False, capture_text: bool = False) -> None:
        self.provider = provider
        self.name = provider.name
        self.family = provider.family
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cost_inr = 0.0
        self.models: set[str] = set()
        self.calls: list[dict[str, object]] = []
        self._record_calls = record_calls
        self._capture_text = capture_text

    def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
        started_ns = time.time_ns()
        try:
            response = self.provider.complete(system, user, cheap=cheap)
        except Exception as exc:
            # Recorded, then re-raised unchanged: tracing must not alter how a failure is handled.
            self._remember(started_ns, system, user, cheap, None, error=describe_error(exc))
            raise
        self.prompt_tokens += response.prompt_tokens
        self.completion_tokens += response.completion_tokens
        self.cost_inr += response.cost_inr
        self.models.add(response.model)
        self._remember(started_ns, system, user, cheap, response)
        return response

    def _remember(
        self,
        started_ns: int,
        system: str,
        user: str,
        cheap: bool,
        response: LLMResponse | None,
        *,
        error: str | None = None,
    ) -> None:
        if not self._record_calls:
            return
        task = _TASK_FIELD.search(user)
        event: dict[str, object] = {
            "started_unix_ns": started_ns,
            "ended_unix_ns": time.time_ns(),
            "task": task.group(1) if task else "unknown",
            "cheap": cheap,
            "model": response.model if response else None,
            "prompt_tokens": response.prompt_tokens if response else 0,
            "completion_tokens": response.completion_tokens if response else 0,
            "cost_inr": response.cost_inr if response else 0.0,
            "error": error,
        }
        if self._capture_text:
            event.update({"system": system, "user": user, "output": response.text if response else None})
        self.calls.append(event)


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
