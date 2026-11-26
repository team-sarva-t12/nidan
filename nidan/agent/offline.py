"""Provide a stable reasoning floor so investigations and evaluations need no API access."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

_TOKEN = re.compile(r"[a-z0-9_]+", re.IGNORECASE)
_FAULT_HINTS = {
    "connection_pool": ("acquiretimeout", "connection pool", "pool exhaustion"),
    "cpu_saturation": ("cpu", "workerloop", "throttl"),
    "memory_leak": ("memory", "allocator", "heap"),
    "code_exception": ("exception", "keyerror", "traceback", "code_exception"),
}


class OfflineReasoner:
    """Answer the same JSON task contract as a hosted model without hidden truth access.

    Rules operate only on the JSON supplied by graph nodes. This makes the offline
    provider a reproducible baseline rather than a fixture-label lookup shortcut.
    """

    def complete(self, system: str, user: str) -> str:
        """Return deterministic JSON for the requested task, rejecting malformed context."""
        del system
        try:
            request = json.loads(user)
        except json.JSONDecodeError as exc:
            raise ValueError("offline requests must be JSON objects with a task field") from exc
        if not isinstance(request, Mapping) or not isinstance(request.get("task"), str):
            raise TypeError('offline request requires a string "task" field')
        task = request["task"]
        handlers = {
            "reconcile": self._reconcile,
            "hypothesise": self._hypothesise,
            "investigate": self._investigate,
            "propagate": self._propagate,
            "remediate": self._remediate,
        }
        try:
            result = handlers[task](request)
        except KeyError as exc:
            raise ValueError(f"unsupported offline task: {task}") from exc
        return json.dumps(result, sort_keys=True, separators=(",", ":"))

    def _reconcile(self, request: Mapping[str, Any]) -> dict[str, object]:
        observations = _as_mappings(request.get("observations"))
        known_services = [str(item) for item in request.get("known_services", [])]
        anomalies = [item for item in observations if item.get("kind") == "anomaly"]
        topology = _anchor_topology(observations)
        metric_items = [item for item in observations if item.get("kind") == "metric"]
        log_items = [item for item in observations if item.get("kind") == "logs"]
        impact_items = [item for item in observations if item.get("kind") == "user_impact"]

        links: list[dict[str, object]] = []
        for item in observations:
            if item.get("kind") != "entity":
                continue
            payload = item.get("payload", {})
            if not isinstance(payload, Mapping):
                continue
            name = str(payload.get("display_name", ""))
            backend = str(item.get("source", ""))
            backend_id = str(payload.get("backend_id", ""))
            if name in known_services and backend_id:
                links.append(_link(name, backend, backend_id, "display_name", item))

        candidate_services = _rank_anomalies(anomalies, topology, known_services)
        if candidate_services:
            for item in metric_items:
                payload = item.get("payload", {})
                if not isinstance(payload, Mapping):
                    continue
                matches = [
                        service
                        for service in candidate_services
                        if _samples_match_service(payload.get("samples"), service, anomalies)
                ]
                matched = matches[0] if len(matches) == 1 else None
                backend_id = str(payload.get("backend_id", ""))
                backend = str(item.get("source") or "dynatrace")  # Dynatrace, or Tempo in its role on a live stack
                if matched and backend_id and not _has_link(links, backend, backend_id):
                    links.append(_link(matched, backend, backend_id, "metric_correlation", item))

            strongest_service = candidate_services[0]
            user_facing_service = _user_facing_service(topology, known_services)
            for item in log_items:
                payload = item.get("payload", {})
                records = payload.get("records", []) if isinstance(payload, Mapping) else []
                signatures = [str(record.get("fault_signature")) for record in records if isinstance(record, Mapping)]
                inferred_service = (
                    strongest_service
                    if any(signature not in {"", "None"} for signature in signatures)
                    else user_facing_service
                    if records
                    else None
                )
                if inferred_service:
                    backend_id = str(payload.get("backend_id", ""))
                    if backend_id and not _has_link(links, "splunk", backend_id):
                        method = (
                            "signature_correlation" if inferred_service == strongest_service else "impact_correlation"
                        )
                        links.append(_link(inferred_service, "splunk", backend_id, method, item))

        if impact_items:
            user_facing = _user_facing_service(topology, known_services)
            if user_facing:
                for item in impact_items:
                    payload = item.get("payload", {})
                    symptoms = payload.get("symptoms", []) if isinstance(payload, Mapping) else []
                    backend_id = str(payload.get("backend_id", "")) if isinstance(payload, Mapping) else ""
                    if symptoms and backend_id and not _has_link(links, "experience", backend_id):
                        links.append(_link(user_facing, "experience", backend_id, "topology_and_impact", item))
        return {"links": links}

    def _hypothesise(self, request: Mapping[str, Any]) -> dict[str, object]:
        observations = _as_mappings(request.get("observations"))
        known_services = [str(item) for item in request.get("known_services", [])]
        anomalies = [item for item in observations if item.get("kind") == "anomaly"]
        topology = _anchor_topology(observations)
        ranked = _rank_anomalies(anomalies, topology, known_services)
        excluded = {str(item) for item in request.get("excluded_services", [])}
        ranked = [service for service in ranked if service not in excluded]
        fault = _fault_from_observations(observations)
        if not ranked:
            return {"hypotheses": []}
        candidates = ranked[:3]
        hypotheses = []
        for index, service in enumerate(candidates):
            supporting = [
                str(item["observation_id"])
                for item in anomalies
                if item.get("service") == service and item.get("observation_id")
            ]
            supporting.extend(
                str(item["observation_id"])
                for item in topology
                if item.get("observation_id")
                and service
                in {
                    str(item.get("payload", {}).get("caller", "")),
                    str(item.get("payload", {}).get("callee", "")),
                }
            )
            signature_ids = _signature_observation_ids(observations)
            supporting.extend(signature_ids)
            hypotheses.append(
                {
                    "statement": f"{service} may be the origin of the {fault or 'service'} incident",
                    "suspected_service": service,
                    "suspected_fault": fault or "unknown",
                    "test": "compare its signal onset with dependency and log evidence",
                    "supported_by": list(dict.fromkeys(supporting)),
                    "refuted_by": [],
                    "confidence": max(0.25, 0.85 - index * 0.2),
                }
            )
        return {"hypotheses": hypotheses}

    def _investigate(self, request: Mapping[str, Any]) -> dict[str, object]:
        hypotheses = request.get("hypotheses", [])
        observations = _as_mappings(request.get("observations"))
        existing = {str(item.get("observation_id")) for item in observations}
        results = []
        for hypothesis in hypotheses if isinstance(hypotheses, Sequence) else []:
            if not isinstance(hypothesis, Mapping):
                continue
            supported = [str(item) for item in hypothesis.get("supported_by", []) if str(item) in existing]
            results.append(
                {
                    "suspected_service": str(hypothesis.get("suspected_service", "")),
                    "supported_by": supported,
                    "refuted_by": [],
                }
            )
        return {"results": results}

    def _propagate(self, request: Mapping[str, Any]) -> dict[str, object]:
        observations = _as_mappings(request.get("observations"))
        hypotheses = request.get("hypotheses", [])
        service = str(hypotheses[0].get("suspected_service", "")) if hypotheses else ""
        fault = str(hypotheses[0].get("suspected_fault", "unknown")) if hypotheses else "unknown"
        ids = _supporting_ids(hypotheses[0] if hypotheses else {})
        if not service or not ids:
            return {"answer": "Evidence is insufficient to identify a root cause.", "claims": [], "ranking": []}
        claim_text = f"{service} is the leading candidate for the {fault} fault based on the observed evidence."
        claims = [{"text": claim_text, "evidence_ids": ids}]
        # Candidate order = hypothesis order, limited to hypotheses with cited support (the claims below).
        ranking = [{"service": service, "fault": fault}]
        for hypothesis in hypotheses[1:]:
            alternative = str(hypothesis.get("suspected_service", ""))
            supporting = _supporting_ids(hypothesis)
            if alternative and supporting:
                ranking.append({"service": alternative, "fault": str(hypothesis.get("suspected_fault", "unknown"))})
                claims.append(
                    {
                        "text": f"{alternative} is an alternative candidate for the "
                        f"{hypothesis.get('suspected_fault', 'unknown')} fault.",
                        "evidence_ids": supporting,
                    }
                )
        if fault == "code_exception":
            for item in observations:
                if item.get("kind") != "logs" or not item.get("observation_id"):
                    continue
                payload = item.get("payload", {})
                records = payload.get("records", []) if isinstance(payload, Mapping) else []
                frames = [
                    str(record.get("stack_frame", ""))
                    for record in records
                    if isinstance(record, Mapping) and record.get("stack_frame")
                ]
                if frames:
                    location = frames[0].split(":", maxsplit=1)[0]
                    claims.append(
                        {
                            "text": f"The implicated code path is {location}.",
                            "evidence_ids": [str(item["observation_id"])],
                        }
                    )
                    break
        # Claim user-facing impact only from a real dependency graph plus observed symptoms. Without
        # anchor topology every service is a "root" and the first name alphabetically was claimed,
        # and empty impact lookups were cited as if they showed symptoms.
        topology = _anchor_topology(observations)
        impacted = (
            _user_facing_service(topology, [str(item) for item in request.get("known_services", [])])
            if topology
            else None
        )
        if impacted and impacted != service:
            impact_ids = [
                str(item["observation_id"])
                for item in observations
                if item.get("kind") == "user_impact" and item.get("observation_id") and _has_symptoms(item)
            ]
            edge_ids = [str(item["observation_id"]) for item in topology if item.get("observation_id")]
            citations = list(dict.fromkeys(impact_ids + edge_ids))
            if impact_ids:
                claims.append(
                    {
                        "text": (
                            f"The incident also affects user-facing service {impacted} through the dependency "
                            "path."
                        ),
                        "evidence_ids": citations,
                    }
                )
        return {"answer": claim_text, "claims": claims, "ranking": ranking}

    def _remediate(self, request: Mapping[str, Any]) -> dict[str, object]:
        """Propose like a naive on-call engineer, so raw proposals can fail validation honestly.

        First proposal: pick the action class by habit from the fault type, and describe it
        from the top-ranked retrieved runbook for this service and fault if there is one,
        otherwise generically. Repair round (told only that the previous proposal was not
        accepted, never why): re-read the runbook and adopt its action class; with no
        runbook, decline rather than guess again.

        The earlier version copied a matching runbook verbatim and returned nothing without
        one, so it could never be blocked and offline Q4 measured nothing.
        """
        service = str(request.get("target_service", ""))
        fault = str(request.get("fault_type", ""))
        repairing = request.get("previous_action") is not None
        procedures = _as_mappings(request.get("procedures"))
        procedure = next(
            (item for item in procedures if item.get("service") in {None, service} and item.get("fault_type") == fault),
            None,
        )
        if repairing:
            if procedure is None:
                return {"action": None}
            action_class = str(procedure.get("action_class", ""))
        else:
            action_class = _HABITUAL_ACTION.get(fault, "restart_service")
        if procedure is not None:
            steps = str(procedure.get("text", "")).partition(". ")[2] or str(procedure.get("text", ""))
            description = f"Following the {fault} runbook for {service}: {steps}"
        else:
            description = f"{_ACTION_VERB.get(action_class, 'Act on')} {service} to clear the {fault} condition"
        reversible = action_class != "restart_service"
        return {
            "action": {
                "action_class": action_class,
                "target_service": service,
                "description": description,
                "reversible": reversible,
                "rollback": _ROLLBACK.get(action_class, "").format(service=service) if reversible else "",
                "requires_privilege": action_class != "restart_service",
            }
        }


# What an on-call engineer reaches for by reflex, before reading the runbook. It agrees with the
# corpus runbooks for the common faults and deliberately not for every fault (socket failures are
# restarted by habit, while their runbook says roll back configuration), which is realistic.
_HABITUAL_ACTION = {
    "connection_pool": "rollback_configuration",
    "cpu_saturation": "scale_capacity",
    "memory_leak": "restart_service",
    "code_exception": "rollback_release",
    "disk_pressure": "scale_capacity",
    "network_delay": "rollback_configuration",
    "packet_loss": "rollback_configuration",
    "socket_failure": "restart_service",
}
_ACTION_VERB = {
    "rollback_configuration": "Roll back the recent configuration change on",
    "rollback_release": "Roll back the latest release of",
    "scale_capacity": "Add capacity to",
    "restart_service": "Restart",
}
_ROLLBACK = {
    "rollback_configuration": "Re-apply the configuration captured before the rollback on {service}.",
    "rollback_release": "Redeploy the release that was rolled back on {service} once it is fixed.",
    "scale_capacity": "Scale {service} back to its previous replica count after recovery.",
}


def _has_symptoms(item: Mapping[str, Any]) -> bool:
    payload = item.get("payload", {})
    return isinstance(payload, Mapping) and bool(payload.get("symptoms"))


def _as_mappings(value: object) -> list[Mapping[str, Any]]:
    return [item for item in value if isinstance(item, Mapping)] if isinstance(value, Sequence) else []


def _anchor_topology(observations: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Use only anchor-namespace (tempo) edges: their endpoints are canonical service names.

    Dynatrace topology carries Dynatrace ids; mixing them in would make depth and
    user-facing reasoning treat vendor identifiers as services.
    """
    return [item for item in observations if item.get("kind") == "topology" and item.get("source") == "tempo"]


def _rank_anomalies(
    anomalies: Sequence[Mapping[str, Any]],
    topology: Sequence[Mapping[str, Any]],
    known_services: Sequence[str],
) -> list[str]:
    earliest: dict[str, str] = {}
    magnitude: dict[str, float] = {}
    for item in anomalies:
        service = str(item.get("service", ""))
        timestamp = str(item.get("timestamp") or item.get("payload", {}).get("onset", ""))
        if not service:
            continue
        earliest[service] = min(earliest.get(service, timestamp), timestamp)
        magnitude[service] = max(magnitude.get(service, 0.0), abs(float(item.get("payload", {}).get("z_score", 0.0))))
    if not earliest:
        return []
    order = {service: index for index, service in enumerate(known_services)}
    ranked = sorted(
        earliest, key=lambda service: (earliest[service], -magnitude[service], order.get(service, 999), service)
    )
    earliest_service = ranked[0]
    downstream = [
        service
        for service in ranked[1:]
        if _is_downstream(earliest_service, service, topology)
        and _seconds_between(earliest[earliest_service], earliest[service]) <= 120.0
    ]
    if downstream:
        depth = {service: _service_depth(service, topology, known_services) for service in downstream}
        selected = max(downstream, key=lambda service: (depth[service], magnitude[service], service))
        ranked = [selected] + [service for service in ranked if service != selected]
    if len(ranked) > 1:
        earliest_time = min(earliest.values())
        earliest_services = [service for service in ranked if earliest[service] == earliest_time]
        if len(earliest_services) > 1:
            deepest = _deepest_service(topology, known_services)
            if deepest and deepest not in earliest_services:
                ranked = [deepest] + ranked
            elif deepest in earliest_services:
                ranked = [deepest] + [service for service in ranked if service != deepest]
    return ranked


def _deepest_service(topology: Sequence[Mapping[str, Any]], known_services: Sequence[str]) -> str | None:
    depths = {service: _service_depth(service, topology, known_services) for service in known_services}
    return max(depths, key=lambda service: (depths[service], service)) if depths else None


def _service_depth(
    target: str,
    topology: Sequence[Mapping[str, Any]],
    known_services: Sequence[str],
) -> int:
    depths = {service: 0 for service in known_services}
    for item in topology:
        payload = item.get("payload", {})
        if isinstance(payload, Mapping):
            caller, callee = str(payload.get("caller", "")), str(payload.get("callee", ""))
            if caller in depths and callee in depths:
                depths[callee] = max(depths[callee], depths[caller] + 1)
    return depths.get(target, 0)


def _is_downstream(
    caller: str,
    target: str,
    topology: Sequence[Mapping[str, Any]],
) -> bool:
    edges = []
    for item in topology:
        payload = item.get("payload", {})
        if isinstance(payload, Mapping):
            edges.append((str(payload.get("caller", "")), str(payload.get("callee", ""))))
    pending = [caller]
    visited = set()
    while pending:
        current = pending.pop()
        if current == target and current != caller:
            return True
        if current in visited:
            continue
        visited.add(current)
        pending.extend(callee for source, callee in edges if source == current)
    return False


def _seconds_between(earlier: str, later: str) -> float:
    try:
        return (datetime.fromisoformat(later) - datetime.fromisoformat(earlier)).total_seconds()
    except ValueError:
        return float("inf")


def _user_facing_service(topology: Sequence[Mapping[str, Any]], known_services: Sequence[str]) -> str | None:
    callees = {
        str(item.get("payload", {}).get("callee", "")) for item in topology if isinstance(item.get("payload"), Mapping)
    }
    roots = [service for service in known_services if service not in callees]
    return roots[0] if roots else None


def _samples_match_service(samples: object, service: str, anomalies: Sequence[Mapping[str, Any]]) -> bool:
    if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes)):
        return False
    anchors = [item for item in anomalies if item.get("service") == service]
    for anchor in anchors:
        payload = anchor.get("payload", {})
        if not isinstance(payload, Mapping):
            continue
        matching = [
            sample
            for sample in samples
            if isinstance(sample, Mapping) and sample.get("metric") == payload.get("metric")
        ]
        if not matching:
            continue
        values = [float(sample["value"]) for sample in matching if isinstance(sample.get("value"), (int, float))]
        if not values:
            continue
        observed_mean = float(payload.get("observed_mean", 0.0))
        if abs(sum(values[-3:]) / min(len(values), 3) - observed_mean) < max(0.1, abs(observed_mean) * 0.05):
            return True
    return False


def _fault_from_observations(observations: Sequence[Mapping[str, Any]]) -> str | None:
    for item in observations:
        if item.get("kind") != "logs":
            continue
        payload = item.get("payload", {})
        records = payload.get("records", []) if isinstance(payload, Mapping) else []
        for record in records if isinstance(records, Sequence) else []:
            if not isinstance(record, Mapping):
                continue
            signature = record.get("fault_signature")
            if isinstance(signature, str) and signature in _FAULT_HINTS:
                return signature
    text = " ".join(str(item.get("summary", "")) for item in observations).lower()
    for item in observations:
        payload = item.get("payload", {})
        if isinstance(payload, Mapping):
            text += " " + json.dumps(payload, sort_keys=True, default=str).lower()
    for fault, hints in _FAULT_HINTS.items():
        if any(hint in text for hint in hints):
            return fault
    return None


def _signature_observation_ids(observations: Sequence[Mapping[str, Any]]) -> list[str]:
    return [
        str(item["observation_id"])
        for item in observations
        if item.get("kind") == "logs"
        and item.get("observation_id")
        and "fault_signature" in json.dumps(item.get("payload", {}), sort_keys=True)
    ]


def _supporting_ids(hypothesis: Mapping[str, Any]) -> list[str]:
    return list(dict.fromkeys(str(item) for item in hypothesis.get("supported_by", []) if item))


def _link(service: str, backend: str, backend_id: str, method: str, evidence: Mapping[str, Any]) -> dict[str, object]:
    return {
        "entity": service,
        "backend": backend,
        "backend_id": backend_id,
        "method": method,
        "evidence_ids": [str(evidence["observation_id"])],
        "confidence": 0.9 if method == "display_name" else 0.6,
    }


def _has_link(links: Sequence[Mapping[str, Any]], backend: str, backend_id: str) -> bool:
    return any(item.get("backend") == backend and item.get("backend_id") == backend_id for item in links)
