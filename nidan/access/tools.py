"""Expose fixture telemetry through the same read-only vendor silos as live tools."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import datetime

from nidan.access.entities import EntityRegistry
from nidan.config.settings import settings
from nidan.knowledge.store import model_document
from nidan.models import Observation, ServiceEdge, ToolError
from nidan.signal.detection import detect_anomalies, normalize_counter_metrics
from nidan.signal.logs import template_logs

# What a model reads when choosing and calling a tool (a Q5 variable). Each names its arguments and the
# one vendor namespace it accepts; none suggests a concrete identifier, so reconciliation stays the
# agent's job. An identifier from another namespace raises ToolError naming the tool that lists it.
TOOL_DESCRIPTIONS = {
    "detect_anomalies": (
        "Find sustained telemetry changes, keyed by Prometheus anchor identifiers. "
        "Arguments: service_id (optional, a Prometheus id from list_entities backend=prometheus)."
    ),
    "get_service_topology": (
        "Read caller-depends-on-callee edges. Arguments: namespace ('tempo' for Prometheus anchor names, "
        "the default, or 'dynatrace' for Dynatrace ids); service_id (optional, an id in that namespace)."
    ),
    "list_entities": (
        "List the identifiers one backend exposes, with display names only where that backend shows them. "
        "Arguments: backend (one of 'prometheus', 'splunk', 'dynatrace', 'experience')."
    ),
    "get_entity_details": (
        "Read display metadata for one Dynatrace service. "
        "Arguments: entity_id (a Dynatrace id from list_entities backend=dynatrace)."
    ),
    "search_logs": (
        "Search templated logs for one Splunk source. "
        "Arguments: service_id (a Splunk id from list_entities backend=splunk)."
    ),
    "query_metric": (
        "Read metric samples for one Dynatrace service. "
        "Arguments: entity_id (a Dynatrace id from list_entities backend=dynatrace)."
    ),
    "get_user_impact": (
        "Read user-visible symptoms for one experience-layer entity. "
        "Arguments: entity_id (an experience id from list_entities backend=experience)."
    ),
    "search_knowledge": (
        "Retrieve runbooks and postmortems matching a symptom description. "
        "Arguments: query (text); service (optional, a canonical service name to scope the search)."
    ),
}


def make_observation(
    *,
    case_id: str,
    kind: str,
    source: str,
    service: str,
    summary: str,
    payload: Mapping[str, object],
    query: str | None = None,
    timestamp: datetime | None = None,
) -> Observation:
    """Build an Observation whose id is a content hash, shared by fixture and live tools.

    The id is derived from the case, kind, source, service and payload with sorted keys and
    SHA-256, so the same evidence always gets the same id. Claims cite these ids, and cached
    verdicts must still resolve them in a later process (Python's hash() would not).
    """
    canonical = json.dumps(
        {"case": case_id, "kind": kind, "source": source, "service": service, "payload": payload},
        sort_keys=True,
        default=str,
    )
    observation_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return Observation(
        observation_id=observation_id,
        kind=kind,
        source=source,
        service=service,
        timestamp=timestamp,
        summary=summary,
        payload=dict(payload),
        query=query,
    )


class FixtureTool:
    """Bind one approved tool name to an incident while hiding the scoring-only truth map."""

    read_only = True

    def __init__(
        self,
        name: str,
        case: Mapping[str, object],
        *,
        knowledge_store: object | None = None,
    ) -> None:
        if name not in TOOL_DESCRIPTIONS:
            raise ValueError(f"unsupported tool name: {name}")
        self.name = name
        self.description = TOOL_DESCRIPTIONS[name]
        self._case = case
        self._case_id = str(case["case_id"])
        self._entities = case["entities"]
        if not isinstance(self._entities, EntityRegistry):
            raise TypeError("fixture case entities must use EntityRegistry")
        self._knowledge_store = knowledge_store

    def __call__(self, **kwargs: object) -> list[Observation]:
        dispatch = {
            "detect_anomalies": self._detect_anomalies,
            "get_service_topology": self._get_service_topology,
            "list_entities": self._list_entities,
            "get_entity_details": self._get_entity_details,
            "search_logs": self._search_logs,
            "query_metric": self._query_metric,
            "get_user_impact": self._get_user_impact,
            "search_knowledge": self._search_knowledge,
        }
        return dispatch[self.name](**kwargs)

    def _resolve(self, backend: str, identifier: object, *, expected: str) -> str:
        if not isinstance(identifier, str) or not identifier:
            raise ToolError(f"{self.name} requires an identifier listed by {expected}")
        if settings.unified_mode and identifier in self._case["services"]:
            return identifier
        service = self._entities.resolve(backend, identifier)
        if service is None:
            raise ToolError(f"{self.name} expects the {backend} namespace; use {expected}")
        return service

    def _detect_anomalies(self, **kwargs: object) -> list[Observation]:
        identifier = kwargs.get("service_id")
        service = None if identifier is None else self._resolve("prometheus", identifier, expected="detect_anomalies")
        anomalies = detect_anomalies(self._case["metrics"])
        selected = [item for item in anomalies if service is None or item.service == service]
        return [
            make_observation(
                case_id=self._case_id,
                kind="anomaly",
                source="prometheus",
                service=item.service,
                summary=f"{item.metric} {item.direction} at {item.onset}",
                timestamp=item.onset,
                payload=item.model_dump(mode="json"),
                query="median/MAD sustained-run detector",
            )
            for item in selected
        ]

    def _get_service_topology(self, **kwargs: object) -> list[Observation]:
        """Answer in the requested namespace only, so topology cannot translate identifiers for the agent.

        Tempo edges use the Prometheus anchor names, which are the agent's entity keys.
        Dynatrace edges use Dynatrace service ids, as a real Dynatrace topology would.
        Returning anchor names for a Dynatrace query let one call reveal an opaque id's
        service (the name common to every returned edge), which made Q1 unmeasurable.
        """
        namespace = str(kwargs.get("namespace", "tempo"))
        if namespace not in {"tempo", "dynatrace"}:
            raise ToolError("get_service_topology supports tempo (Prometheus) or dynatrace namespaces")
        backend = "dynatrace" if namespace == "dynatrace" else "prometheus"
        identifier = kwargs.get("service_id")
        service = None if identifier is None else self._resolve(backend, identifier, expected="list_entities")
        vendor_ids = namespace == "dynatrace" and not settings.unified_mode
        observations = []
        for edge in self._case["edges"]:
            if service is not None and service not in {edge["caller"], edge["callee"]}:
                continue
            item = ServiceEdge.model_validate(edge)
            if vendor_ids:
                item = item.model_copy(
                    update={
                        "caller": self._entities.identifier(item.caller, "dynatrace"),
                        "callee": self._entities.identifier(item.callee, "dynatrace"),
                    }
                )
            observations.append(
                make_observation(
                    case_id=self._case_id,
                    kind="topology",
                    source=namespace,
                    service=self._display_name("dynatrace", item.caller) if vendor_ids else item.caller,
                    summary=f"{item.caller} depends on {item.callee}",
                    payload=item.model_dump(),
                )
            )
        return observations

    def _display_name(self, backend: str, backend_id: str) -> str:
        """Expose a canonical name only where the vendor itself would show one."""
        if self._entities.method(backend, backend_id) == "name":
            return str(self._entities.resolve(backend, backend_id))
        return "unknown"

    def _list_entities(self, **kwargs: object) -> list[Observation]:
        backend = str(kwargs.get("backend", "prometheus"))
        try:
            listing = self._entities.listing(backend)
        except ValueError as exc:
            raise ToolError(f"list_entities supports {', '.join(self._entities.backends)}") from exc
        if settings.unified_mode:
            listing = [
                {"backend_id": item["backend_id"], "display_name": service}
                for service, item in zip(self._case["services"], listing, strict=True)
            ]
        return [
            make_observation(
                case_id=self._case_id,
                kind="entity",
                source=backend,
                service=item["display_name"] or "unknown",
                summary=f"{backend} entity {item['backend_id']}",
                payload=item,
            )
            for item in listing
        ]

    def _get_entity_details(self, **kwargs: object) -> list[Observation]:
        backend = str(kwargs.get("backend", "dynatrace"))
        if backend != "dynatrace":
            raise ToolError("get_entity_details expects Dynatrace identifiers")
        service = self._resolve("dynatrace", kwargs.get("entity_id"), expected="list_entities")
        display_name = (
            service
            if settings.unified_mode or self._entities.method("dynatrace", str(kwargs["entity_id"])) != "opaque"
            else ""
        )
        return [
            make_observation(
                case_id=self._case_id,
                kind="entity_detail",
                source="dynatrace",
                service=display_name or "unknown",
                summary=f"Dynatrace entity {kwargs['entity_id']}",
                payload={"backend_id": kwargs["entity_id"], "display_name": display_name},
            )
        ]

    def _search_logs(self, **kwargs: object) -> list[Observation]:
        """Bound context growth on real benchmarks while retaining the latest source records."""
        service = self._resolve("splunk", kwargs.get("service_id"), expected="list_entities")
        records = [record for record in self._case["logs"] if record["service"] == service]
        records = sorted(records, key=lambda row: str(row.get("timestamp") or ""))[-settings.live_result_limit :]
        templated = [
            {key: value for key, value in record.items() if key != "service"} for record in template_logs(records)
        ]
        return [
            make_observation(
                case_id=self._case_id,
                kind="logs",
                source="splunk",
                service=(
                    service
                    if settings.unified_mode or self._entities.method("splunk", str(kwargs["service_id"])) == "name"
                    else "unknown"
                ),
                summary=f"{len(templated)} templated log records",
                payload={"records": templated, "backend_id": kwargs["service_id"]},
                query=(
                    f"service_id={kwargs['service_id']} earliest=-{settings.live_window_minutes}m latest=now "
                    f"| sort - _time | head {settings.live_result_limit}"
                ),
            )
        ]

    def _query_metric(self, **kwargs: object) -> list[Observation]:
        """Expose the same derived counter rates as detection while preserving the vendor identifier silo."""
        service = self._resolve("dynatrace", kwargs.get("entity_id"), expected="list_entities")
        frame = self._case["metrics"]
        columns = [column for column in ("timestamp", "metric", "value", "unit") if column in frame.columns]
        selected = normalize_counter_metrics(frame.loc[frame["service"] == service])
        selected = selected.sort_values("timestamp", kind="stable").tail(settings.live_result_limit)
        records = selected[columns].to_dict(orient="records")
        display_service = (
            service
            if settings.unified_mode or self._entities.method("dynatrace", str(kwargs["entity_id"])) == "name"
            else "unknown"
        )
        return [
            make_observation(
                case_id=self._case_id,
                kind="metric",
                source="dynatrace",
                service=display_service,
                summary=f"{len(records)} metric samples",
                payload={"backend_id": kwargs["entity_id"], "samples": records},
                query=(
                    f"entity={kwargs['entity_id']} timeframe={settings.live_window_minutes}m "
                    f"limit={settings.live_result_limit}; counters=per_second"
                ),
            )
        ]

    def _get_user_impact(self, **kwargs: object) -> list[Observation]:
        service = self._resolve("experience", kwargs.get("entity_id"), expected="list_entities")
        impacts = [item for item in self._case["impact"] if item["service"] == service]
        symptoms = [{key: value for key, value in item.items() if key != "service"} for item in impacts]
        return [
            make_observation(
                case_id=self._case_id,
                kind="user_impact",
                source="experience",
                service=(
                    "unknown"
                    if not settings.unified_mode
                    and self._entities.method("experience", str(kwargs["entity_id"])) == "opaque"
                    else service
                ),
                summary=f"{len(impacts)} user-impact observations",
                payload={"backend_id": kwargs["entity_id"], "symptoms": symptoms},
            )
        ]

    def _search_knowledge(self, **kwargs: object) -> list[Observation]:
        if self._knowledge_store is None:
            raise ToolError("search_knowledge is unavailable because knowledge retrieval is disabled")
        query = kwargs.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ToolError("search_knowledge requires a non-empty query")
        results = self._knowledge_store.search(query, service=kwargs.get("service"))
        return [
            make_observation(
                case_id=self._case_id,
                kind="knowledge",
                source="knowledge",
                service=str(item.get("service") or "unknown"),
                summary=str(item["text"]),
                payload=model_document(item),
                query=query,
            )
            for item in results
        ]


def build_fixture_tools(case: Mapping[str, object], *, knowledge_store: object | None = None) -> list[FixtureTool]:
    """Bind all eight contract tools to one case for fixture, benchmark, or offline runs."""
    return [
        FixtureTool(name, case, knowledge_store=knowledge_store)
        for name in (
            "detect_anomalies",
            "get_service_topology",
            "list_entities",
            "get_entity_details",
            "search_logs",
            "query_metric",
            "get_user_impact",
            "search_knowledge",
        )
    ]
