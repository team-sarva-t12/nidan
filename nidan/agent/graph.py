"""Wire the investigation and its deterministic gates into the approved LangGraph state machine."""

from __future__ import annotations

import json
import operator
import threading
import time
import re
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, TypedDict

import httpx
import structlog
from langgraph.graph import END, START, StateGraph

from nidan.access.registry import ToolRegistry
from nidan.access.tools import build_fixture_tools
from nidan.agent.llm import MeteredProvider, Provider, build_provider
from nidan.agent.nodes import ReasoningNodes
from nidan.config.settings import settings
from nidan.knowledge.store import KnowledgeStore, application_services
from nidan.models import (
    Anomaly,
    Claim,
    EntityLink,
    Hypothesis,
    Observation,
    RemediationAction,
    ServiceEdge,
    ToolError,
    ValidationFinding,
    Verdict,
)
from nidan.verify.validators import (
    mentions_name,
    validate_entity_links,
    validate_remediation,
    verify_claims,
)

_LOG = structlog.get_logger(__name__)
# India Standard Time is a fixed UTC+05:30 (no daylight saving), so no tz database is needed on Windows.
_IST = timezone(timedelta(hours=5, minutes=30), "IST")


class InvestigationTelemetry:
    """Keep bounded operational counters separate from scoring-only ground truth."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.counts: Counter[tuple[str, str]] = Counter()
        self.duration_buckets: Counter[tuple[str, float]] = Counter()
        self.duration_sums: defaultdict[str, float] = defaultdict(float)
        self.cost_inr = 0.0
        self.tokens = 0

    def record(self, stage: str, seconds: float, cost: float, tokens: int, error: bool) -> None:
        with self.lock:
            self.counts[("stage", stage)] += 1
            self.counts[("stage_error", stage)] += int(error)
            self.duration_sums[stage] += seconds
            for bound in (0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 15.0, 60.0, float("inf")):
                self.duration_buckets[(stage, bound)] += int(seconds <= bound)
            self.cost_inr += cost
            self.tokens += tokens

    def finish(self, verdict: Verdict) -> None:
        with self.lock:
            self.counts[("investigation", "completed")] += 1
            self.counts[("abstention", "total")] += int("abstain" in verdict.answer.lower())
            self.counts[("links", "accepted")] += len(verdict.entity_map)
            for finding in verdict.validation:
                if finding.severity == "block":
                    self.counts[("validator_rejection", finding.check)] += 1


telemetry = InvestigationTelemetry()


def langfuse_configured() -> bool:
    """Tracing is on only when an endpoint and both keys are set; otherwise nothing is recorded or sent."""
    return bool(
        settings.langfuse_endpoint
        and settings.langfuse_public_key.get_secret_value()
        and settings.langfuse_secret_key.get_secret_value()
    )


def export_spans(spans: Sequence[Mapping[str, object]], *, transport: httpx.BaseTransport | None = None) -> bool:
    """Send one investigation's spans to Langfuse as OTLP/HTTP JSON in a single request.

    httpx is used rather than an OpenTelemetry or Langfuse SDK because the dependency stack is closed.
    Export never raises: a tracing outage must not change a verdict, so a failure is logged with the
    HTTP status or error type only (never the payload, which may hold captured content).
    """
    if not spans or not langfuse_configured():
        return False
    payload = {
        "resourceSpans": [
            {
                "resource": {"attributes": [_attribute("service.name", "nidan")]},
                "scopeSpans": [{"scope": {"name": "nidan.agent"}, "spans": list(spans)}],
            }
        ]
    }
    try:
        with httpx.Client(timeout=settings.langfuse_timeout_s, transport=transport) as client:
            response = client.post(
                _otlp_traces_url(settings.langfuse_endpoint),
                auth=(settings.langfuse_public_key.get_secret_value(), settings.langfuse_secret_key.get_secret_value()),
                # Without this header Langfuse may delay directly ingested OTel data by up to ten minutes.
                headers={"x-langfuse-ingestion-version": "4"},
                json=payload,
            )
        if response.status_code >= 300:
            _LOG.warning("trace_export_failed", status=response.status_code)
            return False
        rejected = response.json().get("partialSuccess", {}).get("rejectedSpans", 0) if response.content else 0
        if rejected:
            _LOG.warning("trace_export_rejected", rejected=rejected)
            return False
        return True
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        _LOG.warning("trace_export_failed", error_type=type(exc).__name__)
        return False


def _otlp_traces_url(endpoint: str) -> str:
    """Accept a Langfuse base URL, its /api/public/otel base, or the full traces URL."""
    base = endpoint.rstrip("/")
    if base.endswith("/v1/traces"):
        return base
    if base.endswith("/api/public/otel"):
        return base + "/v1/traces"
    return base + "/api/public/otel/v1/traces"


def _attribute(key: str, value: object) -> dict[str, object]:
    """Encode one OTLP attribute; Langfuse reads lists as arrays and everything else by JSON type."""
    if isinstance(value, bool):
        encoded: dict[str, object] = {"boolValue": value}
    elif isinstance(value, int):
        encoded = {"intValue": str(value)}
    elif isinstance(value, float):
        encoded = {"doubleValue": value}
    elif isinstance(value, (list, tuple)):
        encoded = {"arrayValue": {"values": [{"stringValue": str(item)} for item in value]}}
    else:
        encoded = {"stringValue": str(value)}
    return {"key": key, "value": encoded}


def _span_id() -> str:
    return uuid.uuid4().hex[:16]


def _captured(text: object) -> str:
    """Return content for a trace under langfuse_capture_content ('full' or 'truncated' only)."""
    value = text if isinstance(text, str) else json.dumps(text, default=str)
    if settings.langfuse_capture_content == "full":
        return value
    limit = settings.langfuse_content_chars
    return value if len(value) <= limit else f"{value[:limit]}... [+{len(value) - limit} chars]"


class TraceRecorder:
    """Build one Langfuse trace per investigation: a root, its stages, LLM generations and tool calls.

    Spans are collected in memory and sent once, when the case finishes or fails, instead of one
    request per stage: a slow tracing endpoint then costs one round trip per case, and a crash still
    sends everything recorded so far. Trace-level attributes (name, session, tags, environment,
    version) go on every span, as Langfuse recommends for filtering.
    """

    def __init__(self, case_id: str, trace_id: str, context: Mapping[str, object] | None = None) -> None:
        self.enabled = langfuse_configured()
        self.case_id = case_id
        self.trace_id = trace_id
        self.root_id = _span_id()
        self.started_ns = time.time_ns()
        self.spans: list[dict[str, object]] = []
        self.flushed = False
        details = dict(context or {})
        # Readable in the Langfuse list: "INC-086 | 14:58 IST | 27-11-2026". The incident (or application)
        # comes from the caller when it knows one; the case id stays searchable as trace metadata.
        started = datetime.now(_IST)
        label = str(details.get("incident") or case_id)
        self.name = f"{label} | {started:%H:%M} IST | {started:%d-%m-%Y}"
        self._common = [
            _attribute("langfuse.trace.name", self.name),
            _attribute("langfuse.session.id", str(details.get("session_id") or "adhoc")),
            _attribute("langfuse.environment", settings.langfuse_environment),
            _attribute("langfuse.version", settings.prompt_version),
        ]
        tags = [str(tag) for tag in details.get("tags", []) if tag]
        if tags:
            self._common.append(_attribute("langfuse.trace.tags", tags))
        self._trace_metadata = {"case_id": case_id}
        self._trace_metadata.update({str(key): value for key, value in dict(details.get("metadata") or {}).items()})

    def stage(
        self,
        name: str,
        started_ns: int,
        ended_ns: int,
        *,
        failed: bool,
        cost_inr: float,
        tokens: int,
        tool_calls: int,
        calls: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]],
    ) -> None:
        """Record one graph stage with the model calls and tool calls made inside it."""
        if not self.enabled:
            return
        stage_id = _span_id()
        self.spans.append(
            self._span(stage_id, self.root_id, name, started_ns, ended_ns, failed, [
                _attribute("langfuse.observation.type", "span"),
                _attribute("langfuse.observation.metadata.cost_inr", float(cost_inr)),
                _attribute("langfuse.observation.metadata.tokens", int(tokens)),
                _attribute("langfuse.observation.metadata.tool_calls", int(tool_calls)),
            ])
        )
        self.spans.extend(self._generation(stage_id, call) for call in calls)
        for tool in tools:
            self.spans.extend(self._tool(stage_id, tool))

    def flush(self, verdict: Verdict | None = None, *, failed: bool = False) -> bool:
        """Close the root span with a case summary and send the whole trace once."""
        if not self.enabled or self.flushed:
            return False
        self.flushed = True
        attributes = [_attribute("langfuse.observation.type", "agent")]
        attributes.extend(
            _attribute(f"langfuse.trace.metadata.{key}", str(value)) for key, value in self._trace_metadata.items()
        )
        if verdict is not None:
            summary = {
                "abstained": "abstain" in verdict.answer.lower(),
                "claims_drafted": len(verdict.claims),
                "claims_verified": sum(claim.verified for claim in verdict.claims),
                "links_accepted": len(verdict.entity_map),
                "remediation_class": verdict.remediation.action_class if verdict.remediation else "none",
                "remediation_blocked": any(item.severity == "block" for item in verdict.validation),
                "retry_fired": verdict.retry_fired,
                "cost_inr": float(verdict.cost_inr),
            }
            attributes.extend(
                _attribute(f"langfuse.observation.metadata.{key}", value) for key, value in summary.items()
            )
            if settings.langfuse_capture_content != "none":
                attributes.append(_attribute("langfuse.observation.output", _captured(verdict.answer)))
        if failed:
            attributes.append(_attribute("langfuse.observation.level", "ERROR"))
            attributes.append(_attribute("langfuse.observation.status_message", "investigation raised an exception"))
        self.spans.append(
            # Named like the trace: Langfuse v4 lists traces by their root observation.
            self._span(self.root_id, None, self.name, self.started_ns, time.time_ns(), failed, attributes)
        )
        return export_spans(self.spans)

    def _generation(self, parent: str, call: Mapping[str, object]) -> dict[str, object]:
        prompt_tokens = int(call.get("prompt_tokens") or 0)
        completion_tokens = int(call.get("completion_tokens") or 0)
        cost_inr = float(call.get("cost_inr") or 0.0)
        attributes = [
            _attribute("langfuse.observation.type", "generation"),
            _attribute("langfuse.observation.usage_details", json.dumps(
                {"input": prompt_tokens, "output": completion_tokens, "total": prompt_tokens + completion_tokens}
            )),
            _attribute("gen_ai.usage.input_tokens", prompt_tokens),
            _attribute("gen_ai.usage.output_tokens", completion_tokens),
            _attribute("langfuse.observation.model.parameters", json.dumps(
                # Provider-specific: OpenAI uses temperature/seed/json_mode, Claude uses effort/thinking.
                {"provider": settings.llm_provider, "temperature": settings.llm_temperature,
                 "seed": settings.llm_seed, "json_mode": settings.llm_json_mode,
                 "effort": settings.llm_effort or "model-default", "thinking": settings.llm_thinking}
            )),
            _attribute("langfuse.observation.metadata.task", str(call.get("task"))),
            _attribute("langfuse.observation.metadata.cheap_model", bool(call.get("cheap"))),
            _attribute("langfuse.observation.metadata.cost_inr", cost_inr),
        ]
        if call.get("model"):
            attributes.append(_attribute("langfuse.observation.model.name", str(call["model"])))
        if settings.usd_to_inr:
            # Langfuse reports cost in USD; the project's own metric stays in INR (metadata above).
            usd = cost_inr / settings.usd_to_inr
            attributes.append(_attribute("langfuse.observation.cost_details", json.dumps({"total": usd})))
        elif cost_inr == 0:
            attributes.append(_attribute("langfuse.observation.cost_details", json.dumps({"total": 0.0})))
        if call.get("error"):
            attributes.append(_attribute("langfuse.observation.level", "ERROR"))
            attributes.append(_attribute("langfuse.observation.status_message", str(call["error"])))
        if settings.langfuse_capture_content != "none" and "user" in call:
            messages = [
                {"role": "system", "content": call.get("system")},
                {"role": "user", "content": call.get("user")},
            ]
            attributes.append(_attribute("langfuse.observation.input", _captured(messages)))
            attributes.append(_attribute("langfuse.observation.output", _captured(call.get("output") or "")))
        return self._span(
            _span_id(), parent, f"llm.{call.get('task')}",
            int(call["started_unix_ns"]), int(call["ended_unix_ns"]), bool(call.get("error")), attributes,
        )

    def _tool(self, parent: str, record: Mapping[str, object]) -> list[dict[str, object]]:
        """The agent tool call, then one child span per request it sent to Splunk, Prometheus or Tempo."""
        started = int(record.get("started_unix_ns") or time.time_ns())
        ended = started + int(float(record.get("elapsed_ms") or 0.0) * 1_000_000)
        vendor_calls = [call for call in record.get("vendor_calls") or [] if isinstance(call, Mapping)]
        attributes = [
            _attribute("langfuse.observation.type", "tool"),
            _attribute("langfuse.observation.metadata.success", bool(record.get("success"))),
            _attribute("langfuse.observation.metadata.vendor_calls", len(vendor_calls)),
        ]
        backends = sorted({str(call.get("backend")) for call in vendor_calls})
        if backends:
            attributes.append(_attribute("langfuse.observation.metadata.backends", ", ".join(backends)))
        if record.get("error"):
            # Expected tool failures (wrong namespace, budget) are warnings: the agent is meant to react.
            attributes.append(_attribute("langfuse.observation.level", "WARNING"))
            attributes.append(_attribute("langfuse.observation.status_message", str(record["error"])))
        if "input" in record:
            attributes.append(_attribute("langfuse.observation.input", _captured(record["input"])))
        if "output" in record:
            attributes.append(_attribute("langfuse.observation.output", _captured(record["output"])))
        tool_id = _span_id()
        spans = [self._span(tool_id, parent, str(record.get("tool")), started, ended, False, attributes)]
        spans.extend(self._vendor(tool_id, call) for call in vendor_calls)
        return spans

    def _vendor(self, parent: str, call: Mapping[str, object]) -> dict[str, object]:
        """One real backend request, named e.g. 'splunk · splunk_run_query' or 'prometheus · GET /api/v1/...'."""
        started = int(call.get("started_unix_ns") or time.time_ns())
        ended = started + int(float(call.get("elapsed_ms") or 0.0) * 1_000_000)
        attributes = [
            _attribute("langfuse.observation.type", "span"),
            _attribute("langfuse.observation.metadata.backend", str(call.get("backend"))),
            _attribute("langfuse.observation.metadata.transport", str(call.get("transport"))),
            _attribute("langfuse.observation.metadata.operation", str(call.get("operation"))),
            _attribute("langfuse.observation.metadata.success", bool(call.get("success"))),
            _attribute("langfuse.observation.metadata.response_bytes", int(call.get("response_bytes") or 0)),
        ]
        if call.get("error"):
            attributes.append(_attribute("langfuse.observation.level", "WARNING"))
            attributes.append(_attribute("langfuse.observation.status_message", str(call["error"])))
        if "request" in call:
            attributes.append(_attribute("langfuse.observation.input", _captured(call["request"])))
        if call.get("response"):
            attributes.append(_attribute("langfuse.observation.output", _captured(call["response"])))
        name = f"{call.get('backend')} · {call.get('operation')}"
        return self._span(_span_id(), parent, name, started, ended, False, attributes)

    def _span(
        self,
        span_id: str,
        parent: str | None,
        name: str,
        started_ns: int,
        ended_ns: int,
        failed: bool,
        attributes: Sequence[Mapping[str, object]],
    ) -> dict[str, object]:
        span: dict[str, object] = {
            "traceId": self.trace_id,
            "spanId": span_id,
            "name": name,
            "kind": 1,
            "startTimeUnixNano": str(started_ns),
            "endTimeUnixNano": str(max(ended_ns, started_ns)),
            "status": {"code": 2 if failed else 1},
            "attributes": [*self._common, *attributes],
        }
        if parent is not None:
            span["parentSpanId"] = parent
        return span


class InvestigationState(TypedDict, total=False):
    """Carry only values produced by investigation nodes, with reducers on repeated writes."""

    case_id: str
    observations: Annotated[list[Observation], operator.add]
    known_services: list[str]
    anomalies: list[Anomaly]
    topology: list[ServiceEdge]
    entity_map: dict[str, EntityLink]
    hypotheses: list[Hypothesis]
    draft_claims: list[Claim]
    # The model's explicit candidate order from propagate; decide grounds it before publishing.
    ranking: list[dict[str, str]]
    claims: list[Claim]
    answer: str
    remediation: RemediationAction | None
    validation: list[ValidationFinding]
    entity_findings: list[ValidationFinding]
    remediation_valid: bool
    remediation_would_work: bool
    retry_fired: bool
    repair_fired: bool
    tool_errors: Annotated[list[str], operator.add]
    # Malformed model replies, kept apart from backend failures so the two failure classes are measurable.
    reasoning_errors: Annotated[list[str], operator.add]
    tool_usage: Annotated[list[dict[str, object]], operator.add]
    cost_inr: Annotated[float, operator.add]
    started_at: float
    latency_s: float
    verdict: Verdict


def build_investigation_graph(
    case: Mapping[str, object],
    *,
    provider: Provider | None = None,
    knowledge_store: KnowledgeStore | None = None,
    trace_context: Mapping[str, object] | None = None,
) -> Any:
    """Create a fixture or benchmark investigation whose tools never receive scoring labels.

    trace_context (session id, tags, metadata) groups this investigation's Langfuse trace with the
    rest of its run; it never carries ground truth.
    """
    tracing = langfuse_configured()
    selected_provider = MeteredProvider(
        provider or build_provider(),
        record_calls=tracing,
        capture_text=tracing and settings.langfuse_capture_content != "none",
    )
    selected_knowledge = knowledge_store
    if settings.enable_knowledge and settings.knowledge_backend == "qdrant" and selected_knowledge is None:
        raise ValueError("knowledge_backend=qdrant requires an explicitly configured optional store")
    if selected_knowledge is None and settings.enable_knowledge and settings.knowledge_backend == "memory":
        selected_knowledge = KnowledgeStore.for_case(case)
    if case.get("data_source") == "live" and case.get("incident_memory") is True and selected_knowledge is not None:
        # Confirmed postmortems of earlier live investigations, searched beside the runbooks. Only live
        # investigations that ask for it read memory; fixture and benchmark runs never do.
        from nidan.knowledge.memory import documents as memory_documents

        remembered = memory_documents()
        if remembered:
            selected_knowledge = KnowledgeStore([*selected_knowledge.corpus(), *remembered])
    window = case.get("live_window")
    if case.get("data_source") == "live" and isinstance(window, Mapping) and selected_knowledge is not None:
        # Only the investigated application's runbooks (plus unscoped documents such as incident memory):
        # with no evidence, a model otherwise chased another application's services named in its runbooks.
        services = application_services(window.get("namespace"))
        if services is not None:
            kept = [document for document in selected_knowledge.corpus()
                    if document.get("service") is None or document.get("service") in services]
            if kept:
                selected_knowledge = KnowledgeStore(kept)
    if case.get("data_source") == "live":
        from nidan.access.live_tools import build_live_tools

        tools = build_live_tools(case, knowledge_store=selected_knowledge)
    else:
        tools = build_fixture_tools(case, knowledge_store=selected_knowledge)
    capture_live_tool_content = (
        case.get("data_source") == "live"
        and tracing
        and settings.langfuse_capture_live_tool_data
    )
    registry = ToolRegistry(tools, capture_tool_content=capture_live_tool_content)
    # A live stack names the vendors it has (e.g. Prometheus, Splunk, Tempo); fixtures and the benchmark
    # keep the frozen four-vendor setup (None).
    live_backends = case.get("live_backends") if case.get("data_source") == "live" else None
    vendor_backends = tuple(live_backends) if isinstance(live_backends, (list, tuple)) and live_backends else None
    reasoning = ReasoningNodes(selected_provider, registry, vendor_backends=vendor_backends)
    builder = StateGraph(InvestigationState)
    requested_trace = str(case.get("trace_id") or "")
    # OTLP trace ids are 32 lowercase hex characters; anything else gets a fresh id.
    trace_id = requested_trace if re.fullmatch(r"[0-9a-f]{32}", requested_trace) else uuid.uuid4().hex
    recorder = TraceRecorder(str(case["case_id"]), trace_id, trace_context)

    def traced(name: str, node: Callable[[InvestigationState], dict[str, object]]) -> Callable:
        def execute(state: InvestigationState) -> dict[str, object]:
            registry.set_stage(name)
            started_ns = time.time_ns()
            started = time.perf_counter()
            before_cost = selected_provider.cost_inr
            before_tokens = selected_provider.prompt_tokens + selected_provider.completion_tokens
            before_calls = registry.call_count
            before_audit = len(registry.audit_log)
            before_llm_calls = len(selected_provider.calls)
            error = False
            raised = False
            update: dict[str, object] = {}
            try:
                update = node(state)
            except ToolError as exc:
                error = True
                update = {"tool_errors": [str(exc)]}
            except Exception:
                error = True
                raised = True
                raise
            finally:
                registry.set_stage(None)
                seconds = time.perf_counter() - started
                cost = selected_provider.cost_inr - before_cost
                tokens = selected_provider.prompt_tokens + selected_provider.completion_tokens - before_tokens
                telemetry.record(name, seconds, cost, tokens, error)
                _LOG.info(
                    "investigation_stage",
                    case_id=str(case["case_id"]),
                    stage=name,
                    latency_s=seconds,
                    cost_inr=cost,
                    tokens=tokens,
                    failed=error,
                    tool_calls=registry.call_count - before_calls,
                )
                recorder.stage(
                    name,
                    started_ns,
                    time.time_ns(),
                    failed=error,
                    cost_inr=cost,
                    tokens=tokens,
                    tool_calls=registry.call_count - before_calls,
                    calls=selected_provider.calls[before_llm_calls:],
                    tools=registry.audit_log[before_audit:],
                )
                if raised or name == "finalize":
                    verdict = update.get("verdict")
                    recorder.flush(verdict if isinstance(verdict, Verdict) else None, failed=raised)
            update["tool_usage"] = [{
                "stage": name, "calls": registry.call_count - before_calls,
                "node_used": registry.stage_calls(name),
                "node_limit": settings.node_tool_limits.get(name, 0),
                "global_used": registry.call_count,
                "exhausted": any("budget exhausted" in str(row.get("error"))
                                 for row in registry.audit_log[before_audit:]),
            }]
            return update

        return execute

    def triage(state: InvestigationState) -> dict[str, object]:
        observations = registry.call("detect_anomalies")
        anomalies = [Anomaly.model_validate(item.payload) for item in observations]
        return {"observations": observations, "anomalies": anomalies}

    def topology(state: InvestigationState) -> dict[str, object]:
        if settings.enable_topology:
            observations = registry.call("get_service_topology", namespace="tempo")
            edges = [ServiceEdge.model_validate(item.payload) for item in observations]
            services = {endpoint for edge in edges for endpoint in (edge.caller, edge.callee)}
        else:
            observations = registry.call("list_entities", backend="prometheus")
            edges = []
            services = {str(item.payload["display_name"]) for item in observations if item.payload.get("display_name")}
        services.update(item.service for item in state.get("anomalies", []))
        return {"observations": observations, "topology": edges, "known_services": sorted(services)}

    def impact(state: InvestigationState) -> dict[str, object]:
        """Reserve tool capacity for reconciliation and search when experience catalogues are large."""
        if not settings.enable_experience or (vendor_backends is not None and "experience" not in vendor_backends):
            return {"observations": []}
        listings = registry.call("list_entities", backend="experience")
        observations = list(listings)
        errors = []
        for item in listings[: settings.impact_probe_limit]:
            backend_id = item.payload.get("backend_id")
            if isinstance(backend_id, str):
                try:
                    observations.extend(registry.call("get_user_impact", entity_id=backend_id))
                except ToolError as exc:
                    errors.append(str(exc))
                    break
        return {"observations": observations, "tool_errors": errors}

    def retrieve(state: InvestigationState) -> dict[str, object]:
        if not settings.enable_knowledge:
            return {"observations": []}
        query = _retrieval_query(state.get("observations", []))
        candidates = list(dict.fromkeys(item.service for item in state.get("anomalies", [])))
        observations = []
        errors = []
        for service in candidates[: settings.retrieval_candidate_limit] or [None]:
            try:
                observations.extend(registry.call("search_knowledge", query=query, service=service))
            except ToolError as exc:
                errors.append(str(exc))
                break
        return {"observations": observations, "tool_errors": errors}

    def verify(state: InvestigationState) -> dict[str, object]:
        observations = state.get("observations", [])
        claims = verify_claims(state.get("draft_claims", []), observations)
        links = list(state.get("entity_map", {}).values())
        entity_findings = validate_entity_links(links, observations)
        return {"claims": claims, "entity_findings": entity_findings}

    def decide(state: InvestigationState) -> dict[str, object]:
        """Publish only verified claim text, while keeping rejected claims visible and marked.

        The answer is built from verified claims alone, so an unchecked sentence cannot bypass
        the citation gate. Every drafted claim stays in the verdict with its verified flag and
        note: groundedness is then verified/drafted, and the viewer shows what was rejected.
        Keeping only verified claims made groundedness 1.0 by construction.
        """
        hypotheses = state.get("hypotheses", [])
        checked_claims = list(state.get("claims", []))
        verified_claims = [claim for claim in checked_claims if claim.verified]
        if not hypotheses or not verified_claims or hypotheses[0].confidence < settings.abstention_threshold:
            return {
                "answer": "Evidence is insufficient to identify a root cause; the investigation abstains.",
                "claims": checked_claims,
            }
        ranked = _grounded_ranking(state.get("ranking") or _hypothesis_ranking(hypotheses), verified_claims)
        answer = " ".join([*_ranking_sentences(ranked), *(claim.text for claim in verified_claims)])
        return {"answer": answer, "claims": checked_claims}

    def validate(state: InvestigationState) -> dict[str, object]:
        action = state.get("remediation")
        if action is None or not settings.enable_validator:
            return {"validation": [], "remediation_valid": action is None, "remediation_would_work": False}
        procedures = [item.payload for item in state.get("observations", []) if item.kind == "knowledge"]
        hypotheses = state.get("hypotheses", [])
        findings, valid, would_work = validate_remediation(
            action,
            known_services=state.get("known_services", []),
            procedures=procedures,
            expected_target=hypotheses[0].suspected_service if hypotheses else None,
        )
        return {
            "validation": findings,
            "remediation_valid": valid,
            "remediation_would_work": would_work,
        }

    def retry(state: InvestigationState) -> dict[str, object]:
        return {"retry_fired": True}

    def telemetry_found(state: InvestigationState) -> str:
        """Live only: stop before any model call when the window held no telemetry at all.

        Triage failed (e.g. Prometheus returned no samples) and topology found no traces: the window is
        empty, typically "last 30 minutes" chosen after a replay has finished. Reasoning over nothing only
        spends money and invites guesses. A window with samples but no anomalies still continues.
        """
        if case.get("data_source") != "live" or state.get("observations") or state.get("anomalies"):
            return "continue"
        return "empty" if state.get("tool_errors") else "continue"

    def no_telemetry(state: InvestigationState) -> dict[str, object]:
        window = case.get("live_window")
        scope = ""
        if isinstance(window, Mapping):
            try:
                start = datetime.fromisoformat(str(window["window_start"]))
                end = datetime.fromisoformat(str(window["window_end"]))
                scope = f" for {window.get('namespace')} between {start:%d %b %H:%M} and {end:%H:%M} UTC"
            except (KeyError, ValueError):
                scope = f" for {window.get('namespace')}"
        reasons = "; ".join(dict.fromkeys(str(error) for error in state.get("tool_errors", [])))
        return {
            "answer": (
                f"No telemetry was found{scope} ({reasons}), so the investigation abstains without calling "
                "the model. For a replayed incident, choose its window under 'Completed replay windows'."
            ),
            "claims": [],
        }

    def repair(state: InvestigationState) -> dict[str, object]:
        result = reasoning.remediate({**state, "repair_fired": True})
        return {**result, "repair_fired": True}

    def finalize(state: InvestigationState) -> dict[str, object]:
        latency = max(0.0, time.perf_counter() - state.get("started_at", time.perf_counter()))
        validation = list(state.get("entity_findings", [])) + list(state.get("validation", []))
        verdict = Verdict(
            answer=state.get("answer", "Evidence is insufficient; the investigation abstains."),
            entity_map=state.get("entity_map", {}),
            claims=state.get("claims", []),
            remediation=state.get("remediation"),
            validation=validation,
            retry_fired=state.get("retry_fired", False),
            cost_inr=state.get("cost_inr", 0.0),
            latency_s=latency,
        )
        telemetry.finish(verdict)
        return {"latency_s": latency, "verdict": verdict}

    for name, node in (
        ("triage", triage),
        ("topology", topology),
        ("impact", impact),
        ("reconcile", reasoning.reconcile),
        ("retrieve", retrieve),
        ("hypothesise", reasoning.hypothesise),
        ("investigate", reasoning.investigate),
        ("retry", retry),
        ("no_telemetry", no_telemetry),
        ("propagate", reasoning.propagate),
        ("verify", verify),
        ("decide", decide),
        ("remediate", reasoning.remediate),
        ("validate", validate),
        ("repair", repair),
        ("finalize", finalize),
    ):
        builder.add_node(name, traced(name, node))

    builder.add_edge(START, "triage")
    builder.add_edge("triage", "topology")
    builder.add_conditional_edges("topology", telemetry_found, {"continue": "impact", "empty": "no_telemetry"})
    builder.add_edge("no_telemetry", "finalize")
    builder.add_edge("impact", "reconcile")
    builder.add_edge("reconcile", "retrieve")
    builder.add_edge("retrieve", "hypothesise")
    builder.add_edge("hypothesise", "investigate")
    builder.add_conditional_edges(
        "investigate",
        _retry_needed,
        {"retry": "retry", "continue": "propagate"},
    )
    builder.add_edge("retry", "hypothesise")
    builder.add_edge("propagate", "verify")
    builder.add_edge("verify", "decide")
    builder.add_edge("decide", "remediate")
    builder.add_edge("remediate", "validate")
    builder.add_conditional_edges(
        "validate",
        _repair_needed,
        {"repair": "repair", "finish": "finalize"},
    )
    builder.add_edge("repair", "validate")
    builder.add_edge("finalize", END)
    return builder.compile()


def investigate_case(
    case: Mapping[str, object],
    *,
    provider: Provider | None = None,
    knowledge_store: KnowledgeStore | None = None,
) -> Verdict:
    """Run one case and return only the public verdict, keeping benchmark truth outside state."""
    graph = build_investigation_graph(case, provider=provider, knowledge_store=knowledge_store)
    result = graph.invoke(
        {
            "case_id": str(case["case_id"]),
            "observations": [],
            "tool_errors": [],
            "cost_inr": 0.0,
            "retry_fired": False,
            "repair_fired": False,
            "started_at": time.perf_counter(),
        }
    )
    return result["verdict"]


def _hypothesis_ranking(hypotheses: Sequence[Hypothesis]) -> list[dict[str, str]]:
    """Fallback order when propagate gave no ranking: the hypotheses in the order formed."""
    return [{"service": item.suspected_service, "fault": item.suspected_fault} for item in hypotheses]


def _grounded_ranking(ranking: Sequence[Mapping[str, str]], verified: Sequence[Claim]) -> list[dict[str, str]]:
    """Keep only candidates that at least one verified claim names, in the model's order.

    The ranking is what AC@k scores, so it must not introduce a cause the evidence did not
    support: a service enters the published ranking only through a claim that passed verification.
    """
    verified_text = " ".join(claim.text for claim in verified)
    grounded: list[dict[str, str]] = []
    for entry in ranking:
        service = str(entry.get("service", ""))
        if service and mentions_name(verified_text, service) and service not in {item["service"] for item in grounded}:
            grounded.append({"service": service, "fault": str(entry.get("fault") or "unknown")})
    return grounded


def _ranking_sentences(ranked: Sequence[Mapping[str, str]]) -> list[str]:
    """Render the ranking in the fixed phrasing the scorer reads, independent of the model's prose.

    Scoring AC@k from free text penalised a correct model for wording; code-written sentences in
    one stable form make the ranking measurable for any model, offline or hosted.
    """
    sentences = []
    for position, entry in enumerate(ranked):
        role = "the leading candidate" if position == 0 else "an alternative candidate"
        sentences.append(f"{entry['service']} is {role} for the {entry['fault']} fault.")
    return sentences


def _retry_needed(state: InvestigationState) -> str:
    hypotheses = state.get("hypotheses", [])
    every_candidate_refuted = bool(hypotheses) and all(
        hypothesis.refuted_by and not hypothesis.supported_by for hypothesis in hypotheses
    )
    if settings.enable_retry and not state.get("retry_fired", False) and (not hypotheses or every_candidate_refuted):
        return "retry"
    return "continue"


def _repair_needed(state: InvestigationState) -> str:
    blocked = any(item.severity == "block" for item in state.get("validation", []))
    if settings.enable_validator and blocked and not state.get("repair_fired", False):
        return "repair"
    return "finish"


def _retrieval_query(observations: Sequence[Observation]) -> str:
    """Bound observed symptoms so large metric catalogues cannot drown a useful log signature.

    Log records arrive already templated, and template_logs() normalises severity into a
    'severity' field ('error' covers ERROR/FATAL/CRITICAL). A raw 'level' is still accepted
    for records that bypassed templating.
    """
    terms: list[str] = []
    signatures: list[str] = []
    for item in observations:
        if item.kind == "logs":
            for record in item.payload.get("records", []):
                if isinstance(record, Mapping):
                    fault = record.get("fault_signature")
                    template = record.get("template")
                    if fault:
                        signatures.append(str(fault))
                    if template and _is_error_record(record):
                        signatures.append(str(template))
        elif item.kind == "anomaly":
            terms.extend((item.service, str(item.payload.get("metric", ""))))
    query = " ".join(
        [*dict.fromkeys(signatures)][: settings.retrieval_signature_limit]
        + [*dict.fromkeys(terms)][: settings.retrieval_candidate_limit * 2]
    ).strip()
    return query or "service incident diagnostic procedure"


def _is_error_record(record: Mapping[str, object]) -> bool:
    if str(record.get("severity") or "").lower() == "error":
        return True
    return str(record.get("level") or "").upper() in {"ERROR", "FATAL", "CRITICAL"}
