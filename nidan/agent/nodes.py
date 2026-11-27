"""Implement the five reasoning nodes while leaving expensive checks to deterministic code."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, TypeVar

import structlog
from pydantic import BaseModel, ValidationError

from nidan.access.registry import ToolRegistry
from nidan.agent.llm import Provider, extract_json_object
from nidan.config.settings import settings
from nidan.models import (
    Claim,
    EntityLink,
    Hypothesis,
    Observation,
    RemediationAction,
    ToolError,
)
from nidan.verify.validators import hypothesis_has_evidence, validate_entity_links

_LOG = structlog.get_logger(__name__)
_ModelT = TypeVar("_ModelT", bound=BaseModel)
_REASONING_SYSTEM = (
    "You are an incident investigator working across separate vendor monitoring tools. Use only the "
    "observations supplied, and cite them by their observation_id. Reply with exactly one JSON object "
    "that matches the output_schema in the request: the same keys, the stated types, nothing else."
)
_FAULT_CLASSES = (
    "connection_pool | cpu_saturation | memory_leak | code_exception | disk_pressure | network_delay | "
    "packet_loss | socket_failure | unknown"
)
# The reply shape each task expects. These describe structure and citation, never the remediation
# validator's rules (baseline rule 10): how often an honest proposal fails validation is the Q4 finding.
# Every task request carries its schema, so the offline reasoner and a hosted model get identical input.
_OUTPUT_SCHEMAS: dict[str, dict[str, object]] = {
    "reconcile": {
        "links": [{
            "entity": "a canonical service name from known_services",
            "backend": "prometheus | splunk | dynatrace | experience",
            "backend_id": "the identifier exactly as that backend lists it",
            "method": "short name of the evidence that identifies it, e.g. display_name or metric_correlation",
            "evidence_ids": ["observation_id whose content shows this identity"],
            "confidence": "number from 0 to 1",
        }],
    },
    "hypothesise": {
        "hypotheses": [{
            "statement": "one sentence naming the suspected origin and fault",
            "suspected_service": "a canonical service name from known_services",
            "suspected_fault": _FAULT_CLASSES,
            "test": "the tool call or observation that would refute this hypothesis",
            "supported_by": ["observation_id of service-specific evidence (metric anomaly or log signature)"],
            "refuted_by": ["observation_id that contradicts it"],
            "confidence": "number from 0 to 1",
        }],
    },
    "investigate": {
        "calls": [{"tool": "a name from available_tools", "arguments": {"argument_name": "value"}}],
        "results": [{
            "suspected_service": "the hypothesis being updated",
            "supported_by": ["observation_id"],
            "refuted_by": ["observation_id"],
        }],
    },
    "propagate": {
        "answer": "a short summary of the diagnosis",
        "ranking": [{"service": "canonical service name, most likely origin first", "fault": _FAULT_CLASSES}],
        "claims": [{
            "text": "one factual sentence; keep services that are only affected separate from candidate causes",
            "evidence_ids": ["observation_id whose content contains every fact in the sentence"],
        }],
    },
    "remediate": {
        "action": {
            "action_class": "short snake_case name of the action type",
            "target_service": "the service the action changes",
            "description": "the concrete steps to take",
            "reversible": "true or false",
            "rollback": "how to undo the action",
            "requires_privilege": "true or false",
        },
        "action_may_be_null": "set action to null only if you would take no action at all",
    },
}


class ReasoningNodes:
    """Bind reasoning tasks to one governed provider and one read-only tool registry."""

    def __init__(
        self, provider: Provider, registry: ToolRegistry, *, vendor_backends: Sequence[str] | None = None
    ) -> None:
        """vendor_backends: a live stack's vendor namespaces, e.g. ('prometheus', 'splunk', 'tempo').

        None (fixtures, benchmark): the frozen four-vendor setup, unchanged. On a live stack, canonical service
        names come only from the Prometheus anchor (anomalies and its listing): a live vendor's display names
        and Tempo's trace names are vendor ids to reconcile, not services. Where the stack has Tempo but no
        Dynatrace, Tempo plays Dynatrace's role (service details and service metrics, in its own ids).
        """
        self.provider = provider
        self.registry = registry
        self._backends = tuple(vendor_backends) if vendor_backends else None
        backends = set(self._backends or ())
        self._apm = "tempo" if "tempo" in backends and "dynatrace" not in backends else "dynatrace"

    def _known(self, observations: Sequence[Observation]) -> list[str]:
        return _known_services(observations, anchor_only=self._backends is not None)

    def _schema(self, task: str) -> dict[str, object]:
        """The task's reply schema, naming the backends this stack actually has."""
        schema = _OUTPUT_SCHEMAS[task]
        if task == "reconcile" and self._backends is not None:
            return {"links": [{**schema["links"][0], "backend": " | ".join(self._backends)}]}
        return schema

    def reconcile(self, state: Mapping[str, Any]) -> dict[str, object]:
        """Link vendor identifiers only when cited evidence supports the canonical service."""
        observations = list(state.get("observations", []))
        prior_count = len(observations)
        errors = []
        try:
            self._collect_entity_evidence(observations)
        except ToolError as exc:
            errors.append(str(exc))
        known_services = self._known(observations)
        if settings.reconcile_mode == "naive":
            links = _name_only_links(observations, known_services)
            return {
                "observations": observations[prior_count:],
                "entity_map": _link_map(links),
                "cost_inr": 0.0,
                "tool_errors": errors,
            }
        request = {
            "task": "reconcile",
            "output_schema": self._schema("reconcile"),
            "known_services": known_services,
            "observations": [_dump(item) for item in observations],
        }
        response = self.provider.complete(_REASONING_SYSTEM, _json(request), cheap=True)
        reasoning_errors: list[str] = []
        payload = _extract(response.text, "reconcile", reasoning_errors)
        links = _validate_items(payload, "links", EntityLink, "reconcile", reasoning_errors)
        entity_map = _link_map(
            link
            for link in links
            if not any(item.severity == "block" for item in validate_entity_links([link], observations))
        )
        return {
            "observations": observations[prior_count:],
            "entity_map": entity_map,
            "cost_inr": response.cost_inr,
            "tool_errors": errors,
            "reasoning_errors": reasoning_errors,
        }

    def hypothesise(self, state: Mapping[str, Any]) -> dict[str, object]:
        """Ask for falsifiable causes while making only evidence already in state available.

        Invalid hypotheses are skipped individually and recorded, so one malformed entry
        cannot discard the valid ones or the evidence gathered by earlier nodes.
        """
        observations = list(state.get("observations", []))
        previous = list(state.get("hypotheses", [])) if state.get("retry_fired") else []
        request = {
            "task": "hypothesise",
            "output_schema": _OUTPUT_SCHEMAS["hypothesise"],
            "known_services": self._known(observations),
            "observations": [_dump(item) for item in observations],
            "excluded_services": [item.suspected_service for item in previous],
        }
        response = self.provider.complete(_REASONING_SYSTEM, _json(request))
        reasoning_errors: list[str] = []
        payload = _extract(response.text, "hypothesise", reasoning_errors)
        known_ids = {item.observation_id for item in observations}
        hypotheses = [
            hypothesis
            for hypothesis in _validate_items(payload, "hypotheses", Hypothesis, "hypothesise", reasoning_errors)
            if set(hypothesis.supported_by + hypothesis.refuted_by) <= known_ids
            and hypothesis_has_evidence(hypothesis, observations, entity_map=state.get("entity_map", {}))
        ]
        return {"hypotheses": hypotheses, "cost_inr": response.cost_inr, "reasoning_errors": reasoning_errors}

    def investigate(self, state: Mapping[str, Any]) -> dict[str, object]:
        """Execute only model-proposed read calls and attach returned evidence by observation id."""
        observations = list(state.get("observations", []))
        request = {
            "task": "investigate",
            "output_schema": _OUTPUT_SCHEMAS["investigate"],
            "hypotheses": [item.model_dump(mode="json") for item in state.get("hypotheses", [])],
            "entity_map": {key: value.model_dump(mode="json") for key, value in state.get("entity_map", {}).items()},
            "observations": [_dump(item) for item in observations],
            "available_tools": self.registry.specs(),
        }
        response = self.provider.complete(_REASONING_SYSTEM, _json(request), cheap=True)
        reasoning_errors: list[str] = []
        plan = _extract(response.text, "investigate", reasoning_errors) or {}
        additions, tool_errors, failed_calls = self._execute_plan(plan)
        result_sets = list(plan.get("results", [])) if isinstance(plan.get("results", []), list) else []
        total_cost = response.cost_inr
        if tool_errors:
            repair_request = {
                **request,
                "tool_errors": tool_errors,
                "failed_calls": failed_calls,
            }
            repair_response = self.provider.complete(_REASONING_SYSTEM, _json(repair_request), cheap=True)
            repair_plan = _extract(repair_response.text, "investigate", reasoning_errors) or {}
            repair_additions, repair_errors, _ = self._execute_plan(repair_plan)
            additions.extend(repair_additions)
            tool_errors.extend(repair_errors)
            if isinstance(repair_plan.get("results"), list):
                result_sets.extend(repair_plan["results"])
            total_cost += repair_response.cost_inr
        observations.extend(additions)
        known_ids = {item.observation_id for item in observations}
        result_by_service: dict[str, tuple[list[str], list[str]]] = {}
        for raw in result_sets:
            if not isinstance(raw, Mapping):
                continue
            service = str(raw.get("suspected_service", ""))
            supported = [str(item) for item in raw.get("supported_by", []) if str(item) in known_ids]
            refuted = [str(item) for item in raw.get("refuted_by", []) if str(item) in known_ids]
            result_by_service[service] = (supported, refuted)
        hypotheses = []
        for hypothesis in state.get("hypotheses", []):
            supported, refuted = result_by_service.get(
                hypothesis.suspected_service,
                (hypothesis.supported_by, hypothesis.refuted_by),
            )
            hypotheses.append(
                hypothesis.model_copy(
                    update={
                        "supported_by": list(dict.fromkeys(hypothesis.supported_by + supported)),
                        "refuted_by": list(dict.fromkeys(hypothesis.refuted_by + refuted)),
                    }
                )
            )
        return {
            "observations": additions,
            "hypotheses": hypotheses,
            "tool_errors": tool_errors,
            "cost_inr": total_cost,
            "reasoning_errors": reasoning_errors,
        }

    def _execute_plan(
        self,
        plan: Mapping[str, Any],
    ) -> tuple[list[Observation], list[str], list[dict[str, object]]]:
        """Execute one bounded read plan and return failures for one model repair attempt."""
        additions: list[Observation] = []
        errors: list[str] = []
        failed_calls: list[dict[str, object]] = []
        calls = plan.get("calls", [])
        available_names = {item["name"] for item in self.registry.specs()}
        if not isinstance(calls, Sequence) or isinstance(calls, (str, bytes)):
            return additions, errors, failed_calls
        for call in calls[: settings.max_plan_entries]:
            if not isinstance(call, Mapping):
                errors.append("tool plan entry must be an object")
                failed_calls.append({"call": str(call), "error": errors[-1]})
                continue
            name = call.get("tool")
            arguments = call.get("arguments", {})
            if not isinstance(name, str) or name not in available_names or not isinstance(arguments, Mapping):
                errors.append("tool name or arguments are unavailable in the current read-only surface")
                failed_calls.append({"call": dict(call), "error": errors[-1]})
                continue
            try:
                additions.extend(self.registry.call(name, **dict(arguments)))
            except ToolError as exc:
                errors.append(str(exc))
                failed_calls.append({"call": dict(call), "error": str(exc)})
                if "budget exhausted" in str(exc):
                    break
        if len(calls) > settings.max_plan_entries:
            errors.append("tool plan exceeds max_plan_entries; remaining entries were not executed")
        return additions, errors, failed_calls

    def propagate(self, state: Mapping[str, Any]) -> dict[str, object]:
        """Write the incident narrative as claim-sized statements with explicit citations."""
        observations = list(state.get("observations", []))
        request = {
            "task": "propagate",
            "output_schema": _OUTPUT_SCHEMAS["propagate"],
            "known_services": self._known(observations),
            "observations": [_dump(item) for item in observations],
            "hypotheses": [item.model_dump(mode="json") for item in state.get("hypotheses", [])],
        }
        response = self.provider.complete(_REASONING_SYSTEM, _json(request))
        reasoning_errors: list[str] = []
        result = _extract(response.text, "propagate", reasoning_errors)
        claims = _validate_items(result, "claims", Claim, "propagate", reasoning_errors)
        answer = (result or {}).get("answer", "Evidence is insufficient to identify a root cause.")
        return {
            "answer": str(answer),
            "draft_claims": claims,
            "ranking": _ranking(result, self._known(observations), reasoning_errors),
            "cost_inr": response.cost_inr,
            "reasoning_errors": reasoning_errors,
        }

    def remediate(self, state: Mapping[str, Any]) -> dict[str, object]:
        """Retrieve a target procedure when broad search misses it as the corpus grows.

        The proposal receives procedure evidence; validator rules stay behind the
        deterministic gate so raw proposal quality remains measurable.
        """
        hypotheses = list(state.get("hypotheses", []))
        if not hypotheses:
            return {"remediation": None}
        documents = [
            dict(item.payload)
            for item in state.get("observations", [])
            if item.kind == "knowledge" and isinstance(item.payload, Mapping)
        ]
        target = hypotheses[0]
        additions: list[Observation] = []
        if settings.enable_knowledge and not any(
            document.get("service") in {None, target.suspected_service}
            and document.get("fault_type") == target.suspected_fault
            for document in documents
        ):
            try:
                additions = self.registry.call(
                    "search_knowledge",
                    service=target.suspected_service,
                    query=f"{target.suspected_service} {target.suspected_fault} procedure",
                )
                documents.extend(dict(item.payload) for item in additions if item.kind == "knowledge")
            except ToolError:
                additions = []
        # Only the target's own procedures (and unscoped ones such as incident memory): runbooks for
        # other services crowded out the relevant one and invited "no action".
        procedures = [
            {key: document.get(key) for key in ("service", "fault_type", "action_class", "text")}
            for document in documents
            if document.get("service") in {None, target.suspected_service}
        ]
        previous = (
            state["remediation"].model_dump(mode="json")
            if state.get("repair_fired") and state.get("remediation") is not None
            else None
        )
        request = {
            "task": "remediate",
            "output_schema": _OUTPUT_SCHEMAS["remediate"],
            "target_service": target.suspected_service,
            "fault_type": target.suspected_fault,
            "procedures": procedures,
            "previous_action": previous,
            # The first round used to carry only the repair-round wording ("propose a revised action if
            # the previous proposal was not accepted"), which a model could read as "nothing to revise".
            # Neither wording states a validator rule (baseline rule 10).
            "instruction": (
                "The previous proposal was not accepted. Propose a revised action."
                if previous is not None
                else "Propose the action that would mitigate fault_type on target_service, using the procedures "
                "supplied."
            ),
        }
        response = self.provider.complete(_REASONING_SYSTEM, _json(request))
        reasoning_errors: list[str] = []
        update: dict[str, object] = {
            "cost_inr": response.cost_inr,
            "observations": additions,
            "reasoning_errors": reasoning_errors,
        }
        payload = _extract(response.text, "remediate", reasoning_errors)
        if payload is None:
            # Leave 'remediation' untouched: on the repair round that keeps the blocked proposal
            # visible instead of disguising a failed reply as "no action proposed".
            return update
        raw_action = payload.get("action")
        if raw_action is None:
            update["remediation"] = None
        elif not isinstance(raw_action, Mapping):
            reasoning_errors.append("remediate: 'action' must be an object or null")
        else:
            try:
                update["remediation"] = RemediationAction.model_validate(_known_fields(raw_action, RemediationAction))
            except ValidationError as exc:
                reasoning_errors.append(f"remediate: action rejected ({exc.error_count()} field errors)")
        return update

    def _collect_entity_evidence(self, observations: list[Observation]) -> None:
        """Bound initial probes so a large entity catalogue cannot consume every investigation read.

        Opaque identities remain unknown until backend evidence supports a link; the
        cap changes fanout without translating any foreign vendor identifiers.
        """
        present_backends = {item.source for item in observations if item.kind == "entity"}
        if self._backends is not None:  # a live stack lists exactly the vendors it has
            backends = tuple(name for name in self._backends if name != "experience" or settings.enable_experience)
        else:
            backends = ("prometheus", "splunk", "dynatrace")
            if settings.enable_experience:
                backends += ("experience",)
        for backend in backends:
            if backend in present_backends:
                continue
            observations.extend(self.registry.call("list_entities", backend=backend))

        entity_ids: dict[str, list[str]] = {}
        candidates = {item.service for item in observations if item.kind == "anomaly"}
        if self._backends is not None:
            # Live: ids whose logs hold the most failure-like lines first (Splunk's signal_lines), then
            # anomaly candidates, then the id itself. Observation ids hash the random live case id, so
            # ordering by them made the few probed opaque ids a lottery that differed on every run.
            listing = sorted(
                observations,
                key=lambda item: (
                    -_signal_lines(item.payload.get("signal_lines")),
                    item.payload.get("display_name") not in candidates,
                    str(item.payload.get("backend_id") or item.observation_id),
                ),
            )
        else:  # fixtures and the frozen benchmark keep their recorded probe order
            listing = sorted(
                observations,
                key=lambda item: (
                    bool(item.payload.get("display_name")),
                    item.payload.get("display_name") not in candidates,
                    item.observation_id,
                ),
            )
        for observation in listing:
            if observation.kind != "entity":
                continue
            backend_id = observation.payload.get("backend_id")
            if isinstance(backend_id, str):
                entity_ids.setdefault(observation.source, []).append(backend_id)
        existing = {(item.kind, item.source, item.payload.get("backend_id")) for item in observations}
        apm = self._apm  # Dynatrace, or Tempo in its role on the 3-tool live stack
        for backend_id in entity_ids.get(apm, [])[: settings.entity_probe_limit]:
            if ("entity_detail", apm, backend_id) not in existing:
                observations.extend(self.registry.call("get_entity_details", entity_id=backend_id))
            if ("metric", apm, backend_id) not in existing:
                observations.extend(self.registry.call("query_metric", entity_id=backend_id))
        for backend_id in entity_ids.get("splunk", [])[: settings.entity_probe_limit]:
            if ("logs", "splunk", backend_id) not in existing:
                observations.extend(self.registry.call("search_logs", service_id=backend_id))


def _signal_lines(value: object) -> int:
    """Splunk's count of failure-like log lines for one id; 0 when absent or malformed."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _known_services(observations: Sequence[Observation], *, anchor_only: bool = False) -> list[str]:
    """Collect canonical service names; only anchor-namespace (tempo) edges carry them.

    Dynatrace topology speaks Dynatrace ids, so admitting its endpoints would put vendor
    identifiers into the canonical service list and blur the reconciliation boundary.

    anchor_only (live stacks): only Prometheus, the anchor, names services. Real vendors do not share its
    names (Tempo says 'frontendservice' for Prometheus' 'frontend'; Splunk lists opaque app ids), so their
    topology endpoints and display names stay vendor ids for reconciliation to link.
    """
    if anchor_only:
        services = {item.service for item in observations if item.kind == "anomaly" and item.service != "unknown"}
        services.update(
            str(item.payload["display_name"])
            for item in observations
            if item.kind == "entity" and item.source == "prometheus"
            and isinstance(item.payload.get("display_name"), str) and item.payload["display_name"]
        )
        return sorted(services)
    services = {
        endpoint
        for item in observations
        if item.kind == "topology" and item.source == "tempo"
        for endpoint in (item.payload.get("caller"), item.payload.get("callee"))
        if isinstance(endpoint, str) and endpoint
    }
    services.update(item.service for item in observations if item.kind == "anomaly" and item.service != "unknown")
    services.update(
        str(item.payload["display_name"])
        for item in observations
        if item.kind == "entity" and isinstance(item.payload.get("display_name"), str) and item.payload["display_name"]
    )
    return sorted(services)


def _name_only_links(observations: Sequence[Observation], known_services: Sequence[str]) -> list[EntityLink]:
    links = []
    for observation in observations:
        if observation.kind != "entity":
            continue
        service = observation.payload.get("display_name")
        backend_id = observation.payload.get("backend_id")
        if isinstance(service, str) and service in known_services and isinstance(backend_id, str):
            links.append(
                EntityLink(
                    entity=service,
                    backend=observation.source,
                    backend_id=backend_id,
                    method="display_name",
                    evidence_ids=[observation.observation_id],
                    confidence=0.9,
                )
            )
    return links


def _link_map(links: Iterable[EntityLink]) -> dict[str, EntityLink]:
    result: dict[str, EntityLink] = {}
    for link in links:
        key = f"{link.entity}/{link.backend}"
        current = result.get(key)
        if current is None or link.confidence > current.confidence:
            result[key] = link
    return result


def _extract(text: str, task: str, errors: list[str]) -> dict[str, object] | None:
    """Parse one JSON object from a model reply, recording (not raising) a malformed reply.

    A malformed reply is an expected failure of a language model, like a ToolError is for a
    backend, so it is reported and the node degrades. Provider exceptions (network, auth) are
    deliberately not caught here: they are bugs or outages, and the runner isolates them per case.
    Only the task name is recorded, never the reply text, so no prompt or output body is logged.
    """
    try:
        return extract_json_object(text)
    except ValueError:
        errors.append(f"{task}: reply contained no valid JSON object")
        _LOG.info("model_reply_rejected", task=task)
        return None


def _validate_items(
    payload: Mapping[str, object] | None,
    key: str,
    model: type[_ModelT],
    task: str,
    errors: list[str],
) -> list[_ModelT]:
    """Validate each list entry on its own so one bad item cannot discard its valid siblings."""
    if payload is None:
        return []
    raw_items = payload.get(key, [])
    if not isinstance(raw_items, list):
        errors.append(f"{task}: '{key}' must be a list")
        return []
    items: list[_ModelT] = []
    for index, raw in enumerate(raw_items):
        if not isinstance(raw, Mapping):
            errors.append(f"{task}: {key}[{index}] is not an object")
            continue
        try:
            items.append(model.model_validate(_known_fields(raw, model)))
        except ValidationError as exc:
            errors.append(f"{task}: {key}[{index}] rejected ({exc.error_count()} field errors)")
    return items


def _known_fields(raw: Mapping[str, object], model: type[BaseModel]) -> dict[str, object]:
    """Drop keys the domain model does not define before validation.

    Models commonly add commentary such as a 'rationale' key. The domain types forbid extra
    fields to stop saved evidence drifting; that rule protects stored records, so applying it
    to raw model replies would reject otherwise valid answers for an irrelevant reason.
    """
    return {key: value for key, value in raw.items() if key in model.model_fields}


def _ranking(
    payload: Mapping[str, object] | None,
    known_services: Sequence[str],
    errors: list[str],
) -> list[dict[str, str]]:
    """Keep the model's explicit candidate order, limited to services the investigation observed.

    The ranking is what AC@k scores. Reading it from a structured field rather than from prose
    means a model is not penalised for its phrasing, and a name no tool returned cannot be ranked.
    """
    raw = (payload or {}).get("ranking", [])
    if not isinstance(raw, list):
        errors.append("propagate: 'ranking' must be a list")
        return []
    known = set(known_services)
    ranking: list[dict[str, str]] = []
    for index, entry in enumerate(raw):
        service = entry.get("service") if isinstance(entry, Mapping) else None
        if not isinstance(service, str) or service not in known:
            errors.append(f"propagate: ranking[{index}] does not name an observed service")
            continue
        if service not in {item["service"] for item in ranking}:
            ranking.append({"service": service, "fault": str(entry.get("fault") or "unknown")})
    return ranking


def _dump(item: Observation) -> dict[str, object]:
    """Show one observation to a model: in full, or compacted when prompt_compact is on.

    Compaction changes only what the prompt carries. State keeps the full payload, so claim
    verification, entity checks and scoring still see all the evidence. Benchmark prompts were
    about 75k tokens per call, mostly raw metric samples, and log-heavy cases exceeded a 128k
    context window outright.
    """
    data = item.model_dump(mode="json")
    if not settings.prompt_compact:
        return data
    payload = dict(data.get("payload") or {})
    if item.kind == "logs" and isinstance(payload.get("records"), list):
        payload["records"] = _grouped_log_records(payload["records"])
    if item.kind == "metric" and isinstance(payload.get("samples"), list):
        payload["samples"] = _sampled_series(payload["samples"])
    data["payload"] = _shrink(payload)
    data["summary"] = _clip(str(data.get("summary", "")))
    if data.get("query"):
        data["query"] = _clip(str(data["query"]))
    return data


_LOG_GROUP_FIELDS = ("severity", "template", "stack_frame", "fault_signature", "upstream_target")


def _grouped_log_records(records: Sequence[object]) -> list[object]:
    """Collapse identical templated lines into one entry with a count; signatures and errors first.

    Templating already removed volatile numbers and ids, so a thousand records are usually a
    handful of distinct templates, and the count preserves how often each occurred.
    """
    groups: dict[tuple[object, ...], dict[str, object]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            continue
        key = tuple(record.get(field) for field in _LOG_GROUP_FIELDS)
        group = groups.get(key)
        if group is None:
            group = {field: record.get(field) for field in _LOG_GROUP_FIELDS}
            group.update({"count": 0, "first_seen": record.get("timestamp"), "last_seen": record.get("timestamp")})
            groups[key] = group
        group["count"] = int(group["count"]) + 1
        group["last_seen"] = record.get("timestamp")
    ordered = sorted(
        groups.values(),
        key=lambda group: (not group.get("fault_signature"), group.get("severity") != "error", -int(group["count"])),
    )
    limit = settings.prompt_max_list_items
    if len(ordered) > limit:
        return [*ordered[:limit], {"omitted_groups": len(ordered) - limit}]
    return list(ordered)


def _sampled_series(samples: Sequence[object]) -> list[object]:
    """Keep each metric's first 3 and last 5 points, in original order, plus a count of the rest.

    Per-metric sampling (rather than a head and tail of the mixed list) keeps every metric's
    baseline and its latest values, which is what onset and magnitude reasoning compares.
    """
    positions: dict[object, list[int]] = {}
    for index, sample in enumerate(samples):
        if isinstance(sample, Mapping):
            positions.setdefault(sample.get("metric"), []).append(index)
    keep: set[int] = set()
    omitted: dict[object, int] = {}
    for metric, indexes in positions.items():
        chosen = indexes if len(indexes) <= 8 else indexes[:3] + indexes[-5:]
        keep.update(chosen)
        if len(indexes) > len(chosen):
            omitted[metric] = len(indexes) - len(chosen)
    result: list[object] = [samples[index] for index in sorted(keep)]
    result.extend({"metric": metric, "omitted_samples": count} for metric, count in omitted.items())
    return result


def _shrink(value: object) -> object:
    """Bound any remaining long list or string, marking how much was left out."""
    if isinstance(value, str):
        return _clip(value)
    if isinstance(value, Mapping):
        return {key: _shrink(item) for key, item in value.items()}
    if isinstance(value, list):
        limit = settings.prompt_max_list_items
        if len(value) <= limit:
            return [_shrink(item) for item in value]
        head = limit // 2
        tail = limit - head
        return [
            *(_shrink(item) for item in value[:head]),
            {"omitted_items": len(value) - limit},
            *(_shrink(item) for item in value[-tail:]),
        ]
    return value


def _clip(text: str) -> str:
    limit = settings.prompt_max_text_chars
    return text if len(text) <= limit else f"{text[:limit]}... [+{len(text) - limit} chars]"


def _json(request: Mapping[str, object]) -> str:
    return json.dumps(request, sort_keys=True, separators=(",", ":"), default=str)
