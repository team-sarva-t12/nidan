"""Wire the investigation and its deterministic gates into the approved LangGraph state machine."""

from __future__ import annotations

import operator
import threading
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Annotated, Any, TypedDict

import httpx
import structlog
from langgraph.graph import END, START, StateGraph

from nidan.access.registry import ToolRegistry
from nidan.access.tools import build_fixture_tools
from nidan.agent.llm import MeteredProvider, Provider, build_provider
from nidan.agent.nodes import ReasoningNodes
from nidan.config.settings import settings
from nidan.knowledge.store import KnowledgeStore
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


def export_span(span: Mapping[str, object], *, transport: httpx.BaseTransport | None = None) -> None:
    """Use OTLP HTTP/JSON with httpx because an additional telemetry SDK is outside the closed stack.

    Trace payloads include usage and INR cost metadata, never prompts or backend credentials.
    Export failure cannot alter a verdict; Langfuse deployment is an external prerequisite.
    """
    if not settings.langfuse_endpoint:
        return
    try:
        with httpx.Client(timeout=2.0, transport=transport) as client:
            response = client.post(
                settings.langfuse_endpoint.rstrip("/") + "/api/public/otel/v1/traces",
                auth=(settings.langfuse_public_key.get_secret_value(), settings.langfuse_secret_key.get_secret_value()),
                headers={"x-langfuse-ingestion-version": "4"},
                json={
                    "resourceSpans": [
                        {
                            "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "nidan"}}]},
                            "scopeSpans": [{"scope": {"name": "nidan.agent"}, "spans": [dict(span)]}],
                        }
                    ]
                },
            )
            response.raise_for_status()
            if response.content and response.json().get("partialSuccess", {}).get("rejectedSpans", 0):
                _LOG.warning("trace_export_rejected")
    except (httpx.HTTPError, ValueError, AttributeError):
        _LOG.warning("trace_export_failed")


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
) -> Any:
    """Create a fixture or benchmark investigation whose tools never receive scoring labels."""
    selected_provider = MeteredProvider(provider or build_provider())
    selected_knowledge = knowledge_store
    if settings.enable_knowledge and settings.knowledge_backend == "qdrant" and selected_knowledge is None:
        raise ValueError("knowledge_backend=qdrant requires an explicitly configured optional store")
    if selected_knowledge is None and settings.enable_knowledge and settings.knowledge_backend == "memory":
        selected_knowledge = KnowledgeStore.for_case(case)
    if case.get("data_source") == "live":
        from nidan.access.live_tools import build_live_tools

        tools = build_live_tools(case, knowledge_store=selected_knowledge)
    else:
        tools = build_fixture_tools(case, knowledge_store=selected_knowledge)
    registry = ToolRegistry(tools)
    reasoning = ReasoningNodes(selected_provider, registry)
    builder = StateGraph(InvestigationState)
    trace_id = str(case.get("trace_id") or uuid.uuid4().hex)

    def traced(name: str, node: Callable[[InvestigationState], dict[str, object]]) -> Callable:
        def execute(state: InvestigationState) -> dict[str, object]:
            registry.set_stage(name)
            started_ns = time.time_ns()
            started = time.perf_counter()
            before_cost = selected_provider.cost_inr
            before_tokens = selected_provider.prompt_tokens + selected_provider.completion_tokens
            before_calls = registry.call_count
            before_audit = len(registry.audit_log)
            error = False
            try:
                update = node(state)
            except ToolError as exc:
                error = True
                update = {"tool_errors": [str(exc)]}
            except Exception:
                error = True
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
                export_span(
                    {
                        "traceId": trace_id,
                        "spanId": uuid.uuid4().hex[:16],
                        "name": name,
                        "kind": 1,
                        "startTimeUnixNano": str(started_ns),
                        "endTimeUnixNano": str(time.time_ns()),
                        "status": {"code": 2 if error else 1},
                        "attributes": [
                            {"key": "langfuse.trace.name", "value": {"stringValue": str(case["case_id"])}},
                            {"key": "langfuse.version", "value": {"stringValue": settings.prompt_version}},
                            {"key": "langfuse.observation.metadata.cost_inr", "value": {"doubleValue": cost}},
                            {"key": "langfuse.observation.metadata.tokens", "value": {"intValue": str(tokens)}},
                        ],
                    }
                )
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
        if not settings.enable_experience:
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
    builder.add_edge("topology", "impact")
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
