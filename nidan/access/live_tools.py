"""Expose live telemetry through the same evidence contract without hiding vendor namespaces."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from nidan.access.mcp import MCPClient
from nidan.access.tools import TOOL_DESCRIPTIONS, make_observation
from nidan.config.settings import settings
from nidan.knowledge.store import KnowledgeStore, model_document
from nidan.models import Observation, ServiceEdge, ToolError
from nidan.signal.detection import detect_anomalies
from nidan.signal.logs import template_logs

TOOL_HINTS = {
    "splunk.search": ("search", "search_splunk", "splunk_search"),
    "dynatrace.query": ("execute_dql", "query", "dql"),
    "prometheus.query": ("query", "query_prometheus", "prometheus_query"),
    "tempo.topology": ("get_service_topology", "service_graph"),
    "experience.impact": ("get_user_impact", "query"),
    "dynatrace.details": ("get_entity_details", "get_entity"),
}
TOOL_ARGS = {"query": "query", "entity_id": "entity_id", "backend": "backend"}
_TOKEN = r"[A-Za-z0-9_.:-]+"
_NAMESPACE = {
    "splunk": r"app:[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+",
    "dynatrace": r"SERVICE-[A-Za-z0-9_-]+",
    "experience": r"rum:[A-Za-z0-9_.-]+",
    "prometheus": r"k8s_container:[A-Za-z0-9_.-]+",
}


def build_spl(service_id: str) -> str:
    """Generate one bounded, source-scoped read rather than accept arbitrary SPL from a model."""
    _identifier("splunk", service_id)
    scope = _safe_token(settings.live_scope)
    return (
        f'index="{scope}" service_id="{service_id}" earliest=-{settings.live_window_minutes}m latest=now '
        f"| head {settings.live_result_limit}"
    )


def validate_spl(query: str) -> None:
    """Accept only the generated read grammar so write commands cannot be appended or smuggled."""
    pattern = (
        rf'index="{_TOKEN}" service_id="{_NAMESPACE["splunk"]}" '
        r"earliest=-(\d+)m latest=now \| head (\d+)"
    )
    match = re.fullmatch(pattern, query)
    if not match or not (10 <= int(match[1]) <= 120 and 1 <= int(match[2]) <= 10000):
        raise ToolError("SPL must be a source-scoped, time-bounded, capped read")


def build_dql(entity_id: str) -> str:
    """Keep metric reads in Dynatrace's namespace with a fixed scope, window and result cap."""
    _identifier("dynatrace", entity_id)
    metric = _safe_token(settings.live_dynatrace_metric)
    return (
        f"timeseries value=avg({metric}), by:{{dt.entity.service}}, "
        f'filter:{{dt.entity.service == "{entity_id}"}}, '
        f"from:now()-{settings.live_window_minutes}m, to:now() | limit {settings.live_result_limit}"
    )


def validate_dql(query: str) -> None:
    """Constrain DQL to the adapter's read grammar before any MCP execution."""
    pattern = (
        rf"timeseries value=avg\({_TOKEN}\), by:\{{dt.entity.service\}}, "
        rf'filter:\{{dt.entity.service == "{_NAMESPACE["dynatrace"]}"\}}, '
        r"from:now\(\)-(\d+)m, to:now\(\) \| limit (\d+)"
    )
    match = re.fullmatch(pattern, query)
    if not match or not (10 <= int(match[1]) <= 120 and 1 <= int(match[2]) <= 10000):
        raise ToolError("DQL must be a source-scoped, time-bounded, capped read")


def build_promql() -> str:
    """Bound raw series so the project's deterministic detector remains the only anomaly engine."""
    metric = _safe_token(settings.live_metric)
    if not re.fullmatch(r"[a-zA-Z_:][a-zA-Z0-9_:]*", metric):
        raise ToolError("Prometheus metric must be a metric identifier")
    return f'{metric}{{namespace="{_safe_token(settings.live_scope)}"}}[{settings.live_window_minutes}m]'


def validate_promql(query: str) -> None:
    """Reject arbitrary selectors, functions and unbounded scans at the execution boundary."""
    if query != build_promql():
        raise ToolError("PromQL must match the configured bounded metric selector")


class LiveTool:
    """Bind approved tool names to explicitly read-only server capabilities discovered at runtime."""

    read_only = True

    def __init__(
        self,
        name: str,
        clients: Mapping[str, MCPClient],
        *,
        case_id: str,
        knowledge_store: KnowledgeStore | None = None,
    ) -> None:
        if name not in TOOL_DESCRIPTIONS:
            raise ValueError(f"unsupported tool name: {name}")
        self.name = name
        self.description = TOOL_DESCRIPTIONS[name]
        self._clients = clients
        self._case_id = case_id
        self._knowledge = knowledge_store

    def __call__(self, **kwargs: object) -> list[Observation]:
        if self.name == "search_knowledge":
            if self._knowledge is None or not settings.enable_knowledge:
                return []
            query = str(kwargs.get("query", ""))
            return [
                self._obs("knowledge", "knowledge", str(row.get("service", "unknown")), model_document(row), query)
                for row in self._knowledge.search(query, service=kwargs.get("service"))
            ]
        if self.name == "detect_anomalies":
            query = build_promql()
            validate_promql(query)
            records = self._read("prometheus", "query", {"query": query})
            if not records:
                raise ToolError("Prometheus returned no raw samples for anomaly detection")
            frame = pd.DataFrame(records)
            if not {"timestamp", "service", "metric", "value"} <= set(frame.columns):
                raise ToolError("Prometheus adapter requires timestamp, service, metric, value records")
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
            for service in frame["service"].unique():
                _identifier("prometheus", f"k8s_container:{service}")
            return [
                self._obs("anomaly", "prometheus", item.service, item.model_dump(mode="json"), query)
                for item in detect_anomalies(frame)
            ]
        if self.name == "get_service_topology":
            namespace = str(kwargs.get("namespace", "tempo"))
            if namespace not in {"tempo", "dynatrace"}:
                raise ToolError("get_service_topology expects tempo or dynatrace namespace")
            records = self._read(namespace, "topology", {})
            edges = []
            for row in records:
                edge = ServiceEdge.model_validate(row)
                if namespace == "dynatrace":
                    _identifier(namespace, edge.caller)
                    _identifier(namespace, edge.callee)
                edges.append(self._obs("topology", namespace, edge.caller, edge.model_dump(mode="json")))
            return edges
        if self.name == "list_entities":
            backend = str(kwargs.get("backend", ""))
            if backend not in _NAMESPACE:
                raise ToolError("list_entities expects a supported backend")
            records = self._read(backend, "list_entities", {"backend": backend})
            result = []
            for row in records:
                _identifier(backend, row.get("backend_id"))
                result.append(self._obs("entity", backend, str(row.get("display_name") or "unknown"), row))
            return result
        if self.name == "get_entity_details":
            if kwargs.get("backend", "dynatrace") != "dynatrace":
                raise ToolError("get_entity_details expects Dynatrace identifiers; use list_entities")
            entity = _identifier("dynatrace", kwargs.get("entity_id"))
            rows = self._read("dynatrace", "details", {"entity_id": entity})
            return [
                self._obs(
                    "entity_detail",
                    "dynatrace",
                    str(row.get("display_name") or "unknown"),
                    {**row, "backend_id": entity},
                )
                for row in rows
            ]
        if self.name == "search_logs":
            entity = _identifier("splunk", kwargs.get("service_id"))
            query = build_spl(entity)
            validate_spl(query)
            rows = self._read("splunk", "search", {"query": query})
            if any(row.get("service_id", entity) != entity for row in rows):
                raise ToolError("Splunk response contains records outside the requested identifier")
            return [
                self._obs(
                    "logs",
                    "splunk",
                    "unknown",
                    {
                        "backend_id": entity,
                        "records": template_logs(rows),
                    },
                    query,
                )
            ]
        if self.name == "query_metric":
            entity = _identifier("dynatrace", kwargs.get("entity_id"))
            query = build_dql(entity)
            validate_dql(query)
            rows = self._read("dynatrace", "query", {"query": query})
            if any(row.get("backend_id", entity) != entity for row in rows):
                raise ToolError("Dynatrace response contains samples outside the requested identifier")
            return [self._obs("metric", "dynatrace", "unknown", {"backend_id": entity, "samples": rows}, query)]
        entity = _identifier("experience", kwargs.get("entity_id"))
        since = datetime.now(UTC) - timedelta(minutes=settings.live_window_minutes)
        args = {"entity_id": entity, "since": since.isoformat(), "limit": settings.live_result_limit}
        rows = self._read("experience", "impact", args)
        return [
            self._obs(
                "user_impact",
                "experience",
                "unknown",
                {"backend_id": entity, "symptoms": rows},
                json.dumps(args, sort_keys=True),
            )
        ]

    def _read(self, backend: str, operation: str, arguments: Mapping[str, object]) -> list[dict[str, Any]]:
        client = self._clients.get(backend)
        if client is None:
            raise ToolError(f"No {backend} MCP endpoint configured")
        key = f"{backend}.{operation}"
        exposed = {tool["name"] for tool in client.list_tools()}
        configured = settings.mcp_tool_names.get(key)
        candidates = (
            [configured] if configured else [name for name in TOOL_HINTS.get(key, (operation,)) if name in exposed]
        )
        if len(candidates) != 1 or candidates[0] not in exposed:
            raise ToolError(
                f"Cannot resolve {key}; exposed tools: {', '.join(sorted(exposed))}; configure mcp_tool_names"
            )
        names = settings.mcp_tool_arguments.get(key, {})
        translated = {names.get(name, TOOL_ARGS.get(name, name)): value for name, value in arguments.items()}
        result = client.call_tool(str(candidates[0]), translated)
        return _records(result, backend)[: settings.live_result_limit]

    def _obs(
        self,
        kind: str,
        source: str,
        service: str,
        payload: Mapping[str, object],
        query: str | None = None,
    ) -> Observation:
        return make_observation(
            case_id=self._case_id,
            kind=kind,
            source=source,
            service=service,
            summary=f"Live {source} {kind} evidence",
            payload=payload,
            query=query,
        )


def build_live_tools(
    case: Mapping[str, object],
    *,
    knowledge_store: KnowledgeStore | None = None,
) -> list[LiveTool]:
    """Accept pre-opened clients so the caller can close every session after the investigation."""
    clients = case.get("mcp_clients")
    if not isinstance(clients, Mapping):
        raise ToolError("live investigation requires configured MCP clients")
    if settings.unified_mode:
        raise ToolError("live unified mode requires a team-approved canonical mapping; use siloed live mode")
    return [
        LiveTool(name, clients, case_id=str(case["case_id"]), knowledge_store=knowledge_store)
        for name in TOOL_DESCRIPTIONS
    ]


def _identifier(backend: str, value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(_NAMESPACE[backend], value):
        raise ToolError(f"Expected {backend} namespace; use list_entities for {backend}")
    return value


def _safe_token(value: str) -> str:
    if not re.fullmatch(_TOKEN, value):
        raise ToolError("Query scope must be a literal identifier")
    return value


def _records(result: Mapping[str, Any], backend: str) -> list[dict[str, Any]]:
    value: Any = result.get("structuredContent")
    if value is None:
        blocks = result.get("content", [])
        texts = [block.get("text", "") for block in blocks if isinstance(block, dict) and block.get("type") == "text"]
        try:
            value = json.loads("\n".join(texts))
        except (TypeError, ValueError) as exc:
            raise ToolError("MCP telemetry must contain structured JSON records") from exc
    if backend == "dynatrace" and isinstance(value, dict) and isinstance(value.get("result"), dict):
        value = value["result"]
    if backend == "splunk" and isinstance(value, dict) and "results" in value:
        value = value["results"]
    if isinstance(value, dict) and "records" in value:
        value = value["records"]
    elif backend == "prometheus" and isinstance(value, dict) and "data" in value:
        data = value["data"]
        if value.get("status") != "success" or not isinstance(data, dict) or data.get("resultType") != "matrix":
            raise ToolError("Prometheus must return successful raw matrix samples")
        try:
            value = [
                {
                    "timestamp": datetime.fromtimestamp(float(stamp), UTC).isoformat(),
                    "service": series["metric"]["service"],
                    "metric": series["metric"]["__name__"],
                    "value": _finite_sample(sample),
                }
                for series in data["result"]
                for stamp, sample in series["values"]
            ]
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ToolError("Prometheus matrix is missing valid timestamps, labels or finite values") from exc
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ToolError("MCP adapter expects a records list; verify the discovered server schema")
    if backend == "splunk":
        return [_splunk_record(row) for row in value]
    if backend == "dynatrace":
        return [sample for row in value for sample in _dynatrace_samples(row)]
    return value


def _finite_sample(value: object) -> float:
    """Refuse nonfinite telemetry so detector thresholds cannot be poisoned by NaN or infinity."""
    if isinstance(value, bool):
        raise TypeError("boolean telemetry is not numeric")
    sample = float(value)
    if not math.isfinite(sample):
        raise ValueError("nonfinite telemetry")
    return sample


def _splunk_record(row: Mapping[str, Any]) -> dict[str, Any]:
    """Retain structured fields and raw messages because stack evidence must survive vendor envelopes."""
    raw = row.get("_raw", "")
    fields: dict[str, Any] = {}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                fields.update(parsed)
        except ValueError:
            pass
    fields.update(row)
    fields["message"] = fields.get("message", fields.get("msg", fields.get("log", fields.get("template", raw))))
    fields["timestamp"] = fields.get("timestamp") if fields.get("timestamp") not in (None, "") else fields.get("_time")
    fields["level"] = fields.get("level") or fields.get("severity") or fields.get("log_level") or "INFO"
    fields["stack_frame"] = fields.get("stack_frame") or fields.get("stack_trace") or fields.get("stack") or ""
    return fields


def _dynatrace_samples(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Expand Grail bins without fabricating missing values or treating duration nanoseconds as seconds."""
    if not isinstance(row.get("value"), list):
        return [dict(row)]
    try:
        start = pd.Timestamp(row["timeframe"]["start"]).to_pydatetime()
        end = pd.Timestamp(row["timeframe"]["end"]).to_pydatetime()
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("timeframe must contain timezone offsets")
        interval = float(row["interval"]) / 1e9
        if not math.isfinite(interval) or interval <= 0 or end <= start:
            raise ValueError("invalid timeframe or interval")
        result = []
        for index, value in enumerate(row["value"]):
            timestamp = start + timedelta(seconds=index * interval)
            if timestamp >= end:
                raise ValueError("timeseries bins exceed timeframe")
            if value is not None:
                result.append(
                    {
                        "timestamp": timestamp.astimezone(UTC).isoformat(),
                        "value": _finite_sample(value),
                        "metric": settings.live_dynatrace_metric,
                        "backend_id": row["dt.entity.service"],
                    }
                )
        return result
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ToolError("Dynatrace timeseries requires a valid timeframe, nanosecond interval and entity") from exc
