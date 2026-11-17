"""Implement the five reasoning nodes while leaving expensive checks to deterministic code."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import structlog
from pydantic import ValidationError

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
_REASONING_SYSTEM = (
    "You are an incident investigator. Use only supplied observations, cite their observation ids, "
    "and return one JSON object that follows the requested task."
)


class ReasoningNodes:
    """Bind reasoning tasks to one governed provider and one read-only tool registry."""

    def __init__(self, provider: Provider, registry: ToolRegistry) -> None:
        self.provider = provider
        self.registry = registry

    def reconcile(self, state: Mapping[str, Any]) -> dict[str, object]:
        """Link vendor identifiers only when cited evidence supports the canonical service."""
        observations = list(state.get("observations", []))
        prior_count = len(observations)
        errors = []
        try:
            self._collect_entity_evidence(observations)
        except ToolError as exc:
            errors.append(str(exc))
        known_services = _known_services(observations)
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
            "known_services": known_services,
            "observations": [_dump(item) for item in observations],
        }
        response_cost = 0.0
        try:
            response = self.provider.complete(_REASONING_SYSTEM, _json(request), cheap=True)
            response_cost = response.cost_inr
            raw_links = extract_json_object(response.text).get("links", [])
            links = [EntityLink.model_validate(item) for item in raw_links if isinstance(item, Mapping)]
        except (ValueError, ValidationError) as exc:
            _LOG.info("reconciliation_response_rejected", reason=type(exc).__name__)
            links = []
        entity_map = _link_map(
            link
            for link in links
            if not any(item.severity == "block" for item in validate_entity_links([link], observations))
        )
        updates: dict[str, object] = {
            "observations": observations[prior_count:],
            "entity_map": entity_map,
        }
        updates["cost_inr"] = response_cost
        updates["tool_errors"] = errors
        return updates

    def hypothesise(self, state: Mapping[str, Any]) -> dict[str, object]:
        """Ask for falsifiable causes while making only evidence already in state available."""
        observations = list(state.get("observations", []))
        previous = list(state.get("hypotheses", [])) if state.get("retry_fired") else []
        request = {
            "task": "hypothesise",
            "known_services": _known_services(observations),
            "observations": [_dump(item) for item in observations],
            "excluded_services": [item.suspected_service for item in previous],
        }
        response = self.provider.complete(_REASONING_SYSTEM, _json(request))
        raw_hypotheses = extract_json_object(response.text).get("hypotheses", [])
        known_ids = {item.observation_id for item in observations}
        hypotheses = []
        for raw in raw_hypotheses:
            if not isinstance(raw, Mapping):
                continue
            hypothesis = Hypothesis.model_validate(raw)
            if set(hypothesis.supported_by + hypothesis.refuted_by) <= known_ids and hypothesis_has_evidence(
                hypothesis, observations, entity_map=state.get("entity_map", {})
            ):
                hypotheses.append(hypothesis)
        return {"hypotheses": hypotheses, "cost_inr": response.cost_inr}

    def investigate(self, state: Mapping[str, Any]) -> dict[str, object]:
        """Execute only model-proposed read calls and attach returned evidence by observation id."""
        observations = list(state.get("observations", []))
        request = {
            "task": "investigate",
            "hypotheses": [item.model_dump(mode="json") for item in state.get("hypotheses", [])],
            "entity_map": {key: value.model_dump(mode="json") for key, value in state.get("entity_map", {}).items()},
            "observations": [_dump(item) for item in observations],
            "available_tools": self.registry.specs(),
        }
        response = self.provider.complete(_REASONING_SYSTEM, _json(request), cheap=True)
        plan = extract_json_object(response.text)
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
            repair_plan = extract_json_object(repair_response.text)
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
            "answer_contract": (
                "State causal candidates explicitly in order: SERVICE is the leading candidate for FAULT; "
                "SERVICE is an alternative candidate for FAULT. Cite observations in every claim. "
                "Describe affected downstream services separately from candidate causes."
            ),
            "known_services": _known_services(observations),
            "observations": [_dump(item) for item in observations],
            "hypotheses": [item.model_dump(mode="json") for item in state.get("hypotheses", [])],
        }
        response = self.provider.complete(_REASONING_SYSTEM, _json(request))
        result = extract_json_object(response.text)
        claims = []
        for raw in result.get("claims", []):
            if isinstance(raw, Mapping):
                claims.append(Claim.model_validate(raw))
        return {
            "answer": str(result.get("answer", "Evidence is insufficient to identify a root cause.")),
            "draft_claims": claims,
            "cost_inr": response.cost_inr,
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
        procedures = [
            {key: document.get(key) for key in ("service", "fault_type", "action_class", "text")}
            for document in documents
        ]
        request = {
            "task": "remediate",
            "target_service": target.suspected_service,
            "fault_type": target.suspected_fault,
            "procedures": procedures,
            "previous_action": (
                state["remediation"].model_dump(mode="json")
                if state.get("repair_fired") and state.get("remediation") is not None
                else None
            ),
            "instruction": "Propose a revised action if the previous proposal was not accepted.",
        }
        response = self.provider.complete(_REASONING_SYSTEM, _json(request))
        raw_action = extract_json_object(response.text).get("action")
        action = RemediationAction.model_validate(raw_action) if isinstance(raw_action, Mapping) else None
        return {"remediation": action, "cost_inr": response.cost_inr, "observations": additions}

    def _collect_entity_evidence(self, observations: list[Observation]) -> None:
        """Bound initial probes so a large entity catalogue cannot consume every investigation read.

        Opaque identities remain unknown until backend evidence supports a link; the
        cap changes fanout without translating any foreign vendor identifiers.
        """
        present_backends = {item.source for item in observations if item.kind == "entity"}
        backends = ("prometheus", "splunk", "dynatrace")
        if settings.enable_experience:
            backends += ("experience",)
        for backend in backends:
            if backend in present_backends:
                continue
            observations.extend(self.registry.call("list_entities", backend=backend))

        entity_ids: dict[str, list[str]] = {}
        candidates = {item.service for item in observations if item.kind == "anomaly"}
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
        for backend_id in entity_ids.get("dynatrace", [])[: settings.entity_probe_limit]:
            if ("entity_detail", "dynatrace", backend_id) not in existing:
                observations.extend(self.registry.call("get_entity_details", entity_id=backend_id))
            if ("metric", "dynatrace", backend_id) not in existing:
                observations.extend(self.registry.call("query_metric", entity_id=backend_id))
        for backend_id in entity_ids.get("splunk", [])[: settings.entity_probe_limit]:
            if ("logs", "splunk", backend_id) not in existing:
                observations.extend(self.registry.call("search_logs", service_id=backend_id))


def _known_services(observations: Sequence[Observation]) -> list[str]:
    services = {
        endpoint
        for item in observations
        if item.kind == "topology"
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


def _dump(item: Observation) -> dict[str, object]:
    return item.model_dump(mode="json")


def _json(request: Mapping[str, object]) -> str:
    return json.dumps(request, sort_keys=True, separators=(",", ":"), default=str)
