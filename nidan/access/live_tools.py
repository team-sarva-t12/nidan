"""Expose live telemetry through the same evidence contract without hiding vendor namespaces."""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pandas as pd

from nidan.access.mcp import MCPClient
from nidan.access.registry import record_vendor_call
from nidan.access.tools import TOOL_DESCRIPTIONS, make_observation
from nidan.config.settings import settings
from nidan.knowledge.store import KnowledgeStore, model_document
from nidan.models import Observation, ServiceEdge, ToolError
from nidan.signal.detection import detect_anomalies
from nidan.signal.logs import template_logs

TOOL_HINTS = {
    # splunk_run_query: Splunk's official MCP Server app (Splunkbase 7931). It runs any SPL, so Splunk marks it
    # destructive; Nidan calls it only when listed in mcp_reviewed_tools, and only with validate_spl reads.
    "splunk.search": ("search", "search_splunk", "splunk_search", "splunk_run_query"),
    "dynatrace.query": ("execute_dql", "query", "dql"),
    # query_prometheus, list_prometheus_label_values and the *_tempo_* tools: Grafana's official MCP server
    # (mcp-grafana, pinned 2.3.0), which serves Grafana Cloud's Prometheus and Tempo. All are read-only.
    "prometheus.query": ("query", "query_prometheus", "prometheus_query"),
    "prometheus.list_entities": ("list_entities", "list_prometheus_label_values"),
    "tempo.topology": ("get_service_topology", "service_graph"),
    # traceql-*, get-trace: Grafana Cloud Traces' own MCP server (<stack>.grafana.net/tempo/api/mcp, Basic auth
    # with a traces:read token, nothing to run locally). All read-only. Its get-attribute-values takes no time
    # range (it misses older windows), so services and operations are counted over the window instead
    # (tempo.counts: traceql-metrics-instant ... | count_over_time() by (...)).
    "tempo.search": ("search_tempo_traces", "traceql-search"),
    "tempo.trace": ("get_tempo_trace", "get-trace"),
    "tempo.list_entities": ("list_entities", "list_tempo_attribute_values"),
    "tempo.details": ("get_entity_details", "list_tempo_attribute_values"),
    "tempo.query": ("query_tempo_metrics", "traceql-metrics-range"),
    "tempo.counts": ("traceql-metrics-instant",),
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
    # Tempo's own service.name, e.g. 'frontendservice' where Prometheus says 'frontend'.
    "tempo": r"[a-z0-9][a-z0-9_.-]*",
}
# Tool descriptions on the 3-tool live stack, where Tempo plays the APM role Dynatrace plays elsewhere.
_TEMPO_DESCRIPTIONS = {
    "get_service_topology": (
        "Read caller-depends-on-callee edges counted from sampled Tempo traces, keyed by Tempo service names. "
        "Arguments: namespace ('tempo')."
    ),
    "list_entities": (
        "List the identifiers one backend exposes, with display names only where that backend shows them. "
        "Arguments: backend (one of 'prometheus', 'splunk', 'tempo')."
    ),
    "get_entity_details": (
        "Read display metadata (service name, span operations) for one Tempo service. "
        "Arguments: entity_id (a Tempo service name from list_entities backend=tempo)."
    ),
    "query_metric": (
        "Read trace-derived p99 span latency and error-rate samples for one Tempo service. "
        "Arguments: entity_id (a Tempo service name from list_entities backend=tempo)."
    ),
}
_PROMETHEUS_STEP_S = 15  # the replay's scrape interval (nidan.ingest.upload.METRIC_STEP_S)


_MAX_WINDOW = timedelta(hours=6)
_SPLUNK_ROW_CAP = 1000  # splunk_run_query's own maximum row_limit


@dataclass(frozen=True)
class LiveWindow:
    """Where and when a live investigation looks: one application (namespace) over an absolute time window.

    Built from a completed replay (data/live/replays.json), so an incident can be investigated at any time
    while the tools retain it, not only during the minutes it is playing. Without one, live tools read
    the last live_window_minutes of settings.live_scope, as for a real alert.
    """

    namespace: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        _safe_token(self.namespace)
        if self.start.tzinfo is None or self.end.tzinfo is None:
            raise ToolError("live window times need a timezone")
        if not timedelta(0) < self.end - self.start <= _MAX_WINDOW:
            raise ToolError("live window must be positive and at most 6 hours")

    @classmethod
    def from_replay(cls, entry: Mapping[str, object]) -> LiveWindow:
        return cls(
            str(entry["namespace"]),
            datetime.fromisoformat(str(entry["window_start"])),
            datetime.fromisoformat(str(entry["window_end"])),
        )

    @property
    def epoch_bounds(self) -> tuple[int, int]:
        """Whole epoch seconds covering the window: Splunk's earliest is inclusive, latest exclusive."""
        return math.floor(self.start.timestamp()), math.ceil(self.end.timestamp()) + 1


def _splunk_scope(window: LiveWindow | None) -> tuple[str, str, str, str]:
    """(index, namespace, earliest, latest) for an SPL read: the replay's window, or the last N minutes."""
    index = _safe_token(settings.splunk_index)
    if window is None:
        return index, _safe_token(settings.live_scope), f"-{settings.live_window_minutes}m", "now"
    earliest, latest = window.epoch_bounds
    return index, window.namespace, str(earliest), str(latest)


def build_spl(service_id: str, window: LiveWindow | None = None) -> str:
    """Generate one bounded, source-scoped read rather than accept arbitrary SPL from a model.

    Newest-first and capped, like the offline benchmark's log tool. 'fields' names the replay's indexed
    fields, because Splunk returns an indexed field only when the search references it.
    """
    _identifier("splunk", service_id)
    index, namespace, earliest, latest = _splunk_scope(window)
    return (
        f'index="{index}" namespace="{namespace}" service_id="{service_id}" earliest={earliest} latest={latest} '
        f"{_SPL_FAILURES_FIRST}| head {settings.live_result_limit} {_SPL_LINE_CAP}"
        "| fields _time _raw service_id level"
    )


# Lines that look like a failure, matched in the raw text: replayed logs often carry level=info even on a
# stack trace, so the level field cannot be trusted to find them.
SPLUNK_SIGNAL_PATTERN = "(?i)exception|error|traceback|panic|fatal"
# A log read returns failure-like lines first, then the newest: in a chatty service the newest N lines can
# all be routine, hiding the exception. Each line is cut to SPLUNK_LINE_CHARS so N long (Java) lines cannot
# exceed the MCP response byte limit and lose the whole read (INC-082: 1000 lines came to over 2 MB).
SPLUNK_LINE_CHARS = 1000
_SPL_FAILURES_FIRST = (f'| eval signal=if(match(_raw, "{SPLUNK_SIGNAL_PATTERN}"), 1, 0) '
                       "| sort 0 -signal -_time ")
_SPL_LINE_CAP = f"| eval _raw=substr(_raw, 1, {SPLUNK_LINE_CHARS}) "


def build_splunk_listing(window: LiveWindow | None = None) -> str:
    """List the Splunk ids that logged in scope, with how many of their lines look like failures.

    Splunk's own view of its entities, counted from the index. signal_lines lets the agent read the logs of
    the ids most likely to hold an exception first, instead of an arbitrary few of them (ids are opaque, so
    their names cannot tell which service is failing).
    """
    index, namespace, earliest, latest = _splunk_scope(window)
    return (
        f'index="{index}" namespace="{namespace}" earliest={earliest} latest={latest} '
        f'| eval signal=if(match(_raw, "{SPLUNK_SIGNAL_PATTERN}"), 1, 0) '
        "| stats count, sum(signal) as signal_lines by service_id"
    )


_SPL_TIME = r"earliest=(?:-(\d+)m|(\d{10})) latest=(?:(now)|(\d{10}))"
_SPL_READS = (
    re.compile(
        rf'index="{_TOKEN}" namespace="{_TOKEN}" service_id="{_NAMESPACE["splunk"]}" {_SPL_TIME} '
        + re.escape(_SPL_FAILURES_FIRST) + r"\| head (\d+) " + re.escape(_SPL_LINE_CAP)
        + r"\| fields _time _raw service_id level"
    ),
    re.compile(
        rf'index="{_TOKEN}" namespace="{_TOKEN}" {_SPL_TIME} '
        + re.escape(f'| eval signal=if(match(_raw, "{SPLUNK_SIGNAL_PATTERN}"), 1, 0) ')
        + re.escape("| stats count, sum(signal) as signal_lines by service_id")
    ),
)


def validate_spl(query: str) -> None:
    """Accept only the generated read grammar so write commands cannot be appended or smuggled.

    Either the last 10-120 minutes up to now, or an absolute window of at most 6 hours; never a mix.
    """
    for pattern in _SPL_READS:
        match = pattern.fullmatch(query)
        if not match:
            continue
        minutes, earliest, now, latest = match.group(1, 2, 3, 4)
        head = int(match.group(5)) if pattern.groups >= 5 else 1
        relative = minutes is not None and now is not None and 10 <= int(minutes) <= 120
        absolute = (earliest is not None and latest is not None
                    and 0 < int(latest) - int(earliest) <= _MAX_WINDOW.total_seconds() + 2)
        if (relative or absolute) and 1 <= head <= 10000:
            return
    raise ToolError("SPL must be a source-scoped, time-bounded, capped read")


def _splunk_arguments(query: str, window: LiveWindow | None) -> dict[str, object]:
    """Arguments for Splunk's splunk_run_query beyond the query: the same window as the SPL, and a row cap.

    Its own defaults (-6h to now, 100 rows) would otherwise cut the read short.
    """
    _index, _namespace, earliest, latest = _splunk_scope(window)
    return {"query": query, "earliest_time": earliest, "latest_time": latest,
            "row_limit": min(settings.live_result_limit, _SPLUNK_ROW_CAP)}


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


def live_metric_names() -> tuple[str, ...]:
    """Every metric family the replay sends (nidan.ingest.records.METRIC_FAMILIES), as Prometheus names.

    Live triage reads all of them, as the offline benchmark reads all of a case's metrics: CPU alone finds
    only CPU faults, while memory, disk I/O, network, latency and error families reveal the others.
    """
    from nidan.ingest.records import METRIC_FAMILIES, metric_name  # the replay's allow-list is the source

    return tuple(sorted({metric_name(family) for family in METRIC_FAMILIES}))


def build_prometheus_selector(namespace: str | None = None, metric: str | None = None) -> str:
    """One metric in one application (namespace): the configured live_metric unless another is named."""
    metric = _safe_token(metric or settings.live_metric)
    if not re.fullmatch(r"[a-zA-Z_:][a-zA-Z0-9_:]*", metric):
        raise ToolError("Prometheus metric must be a metric identifier")
    return f'{metric}{{namespace="{_safe_token(namespace or settings.live_scope)}"}}'


def build_promql(namespace: str | None = None) -> str:
    """Bound raw series so the project's deterministic detector remains the only anomaly engine."""
    return f"{build_prometheus_selector(namespace)}[{settings.live_window_minutes}m]"


def validate_promql(query: str, namespace: str | None = None) -> None:
    """Reject arbitrary selectors, functions and unbounded scans at the execution boundary.

    Either the raw [Nm] read (a generic MCP server returns those samples), or a bare selector for the
    configured metric or a replayed family, which the range readers evaluate over explicit start and end.
    """
    allowed = {build_promql(namespace), build_prometheus_selector(namespace)}
    allowed.update(build_prometheus_selector(namespace, metric) for metric in live_metric_names())
    if query not in allowed:
        raise ToolError("PromQL must match the configured bounded metric selector")


def build_traceql(namespace: str, service: str | None = None, *, errors: bool = False) -> str:
    """A TraceQL span filter for one application, optionally one Tempo service and only failed spans."""
    conditions = [f'resource.service.namespace = "{_safe_token(namespace)}"']
    if service is not None:
        conditions.append(f'resource.service.name = "{_identifier("tempo", service)}"')
    if errors:
        conditions.append("status = error")
    return "{ " + " && ".join(conditions) + " }"


def tempo_metric_queries(namespace: str, service: str) -> dict[str, str]:
    """The trace-derived service metrics that stand in for Dynatrace's: p99 span latency and error rate."""
    return {
        "tempo_span_duration_p99_seconds": f"{build_traceql(namespace, service)} | "
                                           "quantile_over_time(span:duration, .99)",
        "tempo_span_errors_per_second": f"{build_traceql(namespace, service, errors=True)} | rate()",
    }


def _rfc3339(moment: datetime, *, round_up: bool = False) -> str:
    """Whole-second UTC RFC3339, widened outwards (start down, end up) so the window is fully covered."""
    seconds = math.ceil(moment.timestamp()) if round_up else math.floor(moment.timestamp())
    return datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class PrometheusHTTP:
    """Read-only Prometheus query API over HTTPS, for when no Prometheus MCP server is configured.

    Grafana Cloud offers no token-based Prometheus MCP server, so Nidan's Prometheus tools read its query API
    directly. The agent still only calls its tools. Only two fixed GET requests exist (a range query and the
    'service' label values), always with Nidan-built, validated queries; the token's metrics:read scope makes
    the read-only rule Grafana's to enforce as well. Errors never carry the URL's credentials or the token.
    """

    def __init__(self, base_url: str, username: str, token: str, *,
                 transport: httpx.BaseTransport | None = None) -> None:
        url = httpx.URL(base_url)
        if url.scheme != "https" or not url.host or url.userinfo:
            raise ValueError("Prometheus query URL must be HTTPS without embedded credentials")
        self._client = httpx.Client(base_url=str(url).rstrip("/"), auth=(username, token), transport=transport,
                                    timeout=settings.mcp_timeout_s, follow_redirects=False)

    @staticmethod
    def configured() -> bool:
        return bool(settings.prometheus_read_token.get_secret_value() and settings.prometheus_remote_write_url)

    @classmethod
    def from_settings(cls) -> PrometheusHTTP | None:
        """The configured reader, or None without a read token: Grafana Cloud's query API sits beside its
        write path (.../api/prom/push -> .../api/prom), with the same instance id as username."""
        if not cls.configured():
            return None
        base = settings.prometheus_remote_write_url.strip().strip('"').removesuffix("/push")
        return cls(base, settings.prometheus_remote_write_username.strip().strip('"'),
                   settings.prometheus_read_token.get_secret_value())

    def query_range(self, expr: str, start: str, end: str, step_s: int) -> dict[str, Any]:
        return self._get("/api/v1/query_range", {"query": expr, "start": start, "end": end, "step": str(step_s)})

    def label_values(self, label: str, match: str, start: str, end: str) -> list[str]:
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", label):
            raise ToolError("Prometheus label name must be an identifier")
        reply = self._get(f"/api/v1/label/{label}/values", {"match[]": match, "start": start, "end": end})
        values = reply.get("data")
        if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
            raise ToolError("Prometheus label values must be a list of strings")
        return values

    def close(self) -> None:
        self._client.close()

    def _get(self, path: str, params: Mapping[str, str]) -> dict[str, Any]:
        """One logged GET: the path and Nidan-built parameters are recorded, never the URL's host or token."""
        started_ns, started = time.time_ns(), time.perf_counter()
        reply: dict[str, Any] | None = None
        error: str | None = None
        try:
            reply = self._fetch(path, params)
            return reply
        except ToolError as exc:
            error = str(exc)
            raise
        finally:
            record_vendor_call("prometheus", "https", f"GET {path}", params, started_unix_ns=started_ns,
                               elapsed_ms=(time.perf_counter() - started) * 1000.0, response=reply, error=error)

    def _fetch(self, path: str, params: Mapping[str, str]) -> dict[str, Any]:
        try:
            with self._client.stream("GET", path, params=params) as response:
                if response.status_code in {401, 403}:
                    raise ToolError("Prometheus refused the read token (it needs the metrics:read scope)")
                if response.status_code >= 300:
                    raise ToolError(f"Prometheus query failed with HTTP {response.status_code}")
                size, chunks = 0, []
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > settings.mcp_max_response_bytes:
                        raise ToolError("Prometheus response exceeded the configured byte limit")
                    chunks.append(chunk)
            reply = json.loads(b"".join(chunks))
        except httpx.HTTPError as exc:
            raise ToolError(f"Prometheus query failed ({type(exc).__name__})") from exc
        except ValueError as exc:
            raise ToolError("Prometheus returned malformed JSON") from exc
        if not isinstance(reply, dict) or reply.get("status") != "success":
            raise ToolError("Prometheus did not report success")
        return reply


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
        window: LiveWindow | None = None,
        apm: str = "dynatrace",
        prometheus_http: PrometheusHTTP | None = None,
        metrics: tuple[str, ...] | None = None,
    ) -> None:
        """apm: the vendor that serves service details, service metrics and the call graph in its own ids:
        'dynatrace', or 'tempo' on the Prometheus + Tempo + Splunk stack (where Tempo takes Dynatrace's role)."""
        if name not in TOOL_DESCRIPTIONS:
            raise ValueError(f"unsupported tool name: {name}")
        if apm not in {"dynatrace", "tempo"}:
            raise ValueError(f"unsupported APM backend: {apm}")
        self.name = name
        self.description = (_TEMPO_DESCRIPTIONS if apm == "tempo" else {}).get(name, TOOL_DESCRIPTIONS[name])
        self._clients = clients
        self._case_id = case_id
        self._knowledge = knowledge_store
        self._window = window
        self._apm = apm
        self._prometheus_http = prometheus_http
        # metrics: a subset of live_metric_names() (the incident-report scan reads only the families matching a
        # reported symptom, e.g. the CPU families for "check the cpu issue"); None reads every family.
        unknown = set(metrics or ()) - set(live_metric_names())
        if unknown:
            raise ValueError(f"not replayed metric families: {sorted(unknown)}")
        self._metrics = tuple(metrics) if metrics else None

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
            namespace, start, end = self._scope()
            first, last = _rfc3339(start), _rfc3339(end, round_up=True)
            vendor_tool = self._resolve("prometheus", "query")
            if (self._prometheus_http is not None and vendor_tool is None) or vendor_tool == "query_prometheus":
                # A range query per replayed metric family over the window, at the replay's scrape step. One query
                # per family keeps each reply small (a large application has ~70 services x 25 families).
                records = []
                families = self._metrics or live_metric_names()
                for metric in families:
                    expr = build_prometheus_selector(namespace, metric)
                    validate_promql(expr, namespace)
                    if vendor_tool == "query_prometheus":  # mcp-grafana
                        vendor = {"datasourceUid": settings.live_prometheus_datasource_uid, "expr": expr,
                                  "queryType": "range", "startTime": first, "endTime": last,
                                  "stepSeconds": _PROMETHEUS_STEP_S}
                        records.extend(self._read("prometheus", "query", {"query": expr},
                                                  {"query_prometheus": vendor}))
                    else:  # Grafana Cloud's HTTPS query API
                        reply = self._prometheus_http.query_range(expr, first, last, _PROMETHEUS_STEP_S)
                        records.extend(_records({"structuredContent": reply}, "prometheus"))
                query = (f'{{namespace="{namespace}"}} for {len(families)} replayed metric families '
                         f"from {first} to {last} step {_PROMETHEUS_STEP_S}s")
            else:
                if self._window is not None:
                    raise ToolError("a replay window needs a Prometheus MCP tool that takes start and end times "
                                    "(mcp-grafana's query_prometheus)")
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
                for item in detect_anomalies(frame, absent_counters_as_zero=True)
            ]
        if self.name == "get_service_topology":
            namespace = str(kwargs.get("namespace", "tempo"))
            if namespace not in ({"tempo"} if self._apm == "tempo" else {"tempo", "dynatrace"}):
                raise ToolError("get_service_topology expects the tempo namespace" if self._apm == "tempo"
                                else "get_service_topology expects tempo or dynatrace namespace")
            query = None
            if namespace == "tempo" and self._resolve("tempo", "topology") is None:
                records, query = self._tempo_call_graph()
            else:
                records = self._read(namespace, "topology", {})
            edges = []
            for row in records:
                edge = ServiceEdge.model_validate(row)
                if namespace == "dynatrace" or self._apm == "tempo":
                    _identifier(namespace, edge.caller)
                    _identifier(namespace, edge.callee)
                edges.append(self._obs("topology", namespace, edge.caller, edge.model_dump(mode="json"), query))
            return edges
        if self.name == "list_entities":
            backend = str(kwargs.get("backend", ""))
            if backend not in _NAMESPACE:
                raise ToolError("list_entities expects a supported backend")
            if backend == "splunk" and self._resolve("splunk", "list_entities") is None:
                # Splunk's MCP server has no entity listing; ask the index which ids logged in scope.
                query = build_splunk_listing(self._window)
                validate_spl(query)
                rows = self._read("splunk", "search", {"query": query}, self._splunk_extras(query))
                listing = []
                for row in rows:
                    backend_id = _identifier("splunk", row.get("service_id"))
                    # What Splunk itself shows: the app name inside app:<name>:<env>, readable or not
                    # (an opaque 'a1b2c3' or alias 'gl-...' is not a service name). The observation's service
                    # stays unknown: only reconciliation may say which service an id is.
                    listing.append({"backend_id": backend_id, "display_name": backend_id.split(":")[1],
                                    "log_lines": _count(row.get("count")),
                                    "signal_lines": _count(row.get("signal_lines"))})
                return [self._obs("entity", "splunk", "unknown", row, query) for row in listing]
            vendor_listing = self._resolve(backend, "list_entities")
            if backend == "prometheus" and (vendor_listing == "list_prometheus_label_values" or (
                    vendor_listing is None and self._prometheus_http is not None
                    and self._resolve("prometheus", "query") is None)):
                return self._prometheus_listing()
            if backend == "tempo" and (vendor_listing == "list_tempo_attribute_values"
                                       or (vendor_listing is None and self._resolve("tempo", "counts"))):
                return self._tempo_listing()
            records = self._read(backend, "list_entities", {"backend": backend})
            result = []
            for row in records:
                _identifier(backend, row.get("backend_id"))
                result.append(self._obs("entity", backend, str(row.get("display_name") or "unknown"), row))
            return result
        if self.name == "get_entity_details" and self._apm == "tempo":
            if kwargs.get("backend", "tempo") != "tempo":
                raise ToolError("get_entity_details expects Tempo service names; use list_entities")
            return self._tempo_details(_identifier("tempo", kwargs.get("entity_id")))
        if self.name == "query_metric" and self._apm == "tempo":
            return self._tempo_metrics(_identifier("tempo", kwargs.get("entity_id")))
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
            query = build_spl(entity, self._window)
            validate_spl(query)
            rows = self._read("splunk", "search", {"query": query}, self._splunk_extras(query))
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

    def _scope(self) -> tuple[str, datetime, datetime]:
        """(namespace, start, end) for vendor tools that take absolute times: the replay's, or the last N minutes."""
        if self._window is not None:
            return self._window.namespace, self._window.start, self._window.end
        end = datetime.now(UTC)
        return _safe_token(settings.live_scope), end - timedelta(minutes=settings.live_window_minutes), end

    def _tempo_range(self) -> tuple[str, dict[str, str]]:
        namespace, start, end = self._scope()
        return namespace, {"start": _rfc3339(start), "end": _rfc3339(end, round_up=True)}

    def _grafana(self, backend: str, operation: str, arguments: Mapping[str, object]) -> Any:
        """Call the Grafana-side tool serving backend.operation with Nidan-built arguments; return its JSON reply.

        Two servers are supported: mcp-grafana (tools take a datasourceUid) and Grafana Cloud Traces' own MCP
        server (one Tempo, no datasource; no limit or type arguments). When a tool declares its arguments, only
        those are sent. The reply is the JSON in the text block: structuredContent, when present, can be a
        different payload (mcp-grafana's get_tempo_trace puts trace-viewer spans there), so it is not used.
        """
        name = self._resolve(backend, operation)
        if name is None:
            raise ToolError(f"Cannot resolve {backend}.{operation} on the configured MCP server")
        client = self._clients[backend]
        schema = next((tool.get("inputSchema") for tool in client.list_tools() if tool["name"] == name), None)
        declared = schema.get("properties") if isinstance(schema, dict) else None
        uid = settings.live_tempo_datasource_uid if backend == "tempo" else settings.live_prometheus_datasource_uid
        sent = {"datasourceUid": uid, **arguments}
        if isinstance(declared, dict) and declared:
            sent = {key: value for key, value in sent.items() if key in declared}
        result = client.call_tool(name, sent)
        texts = [block.get("text", "") for block in result.get("content", [])
                 if isinstance(block, dict) and block.get("type") == "text"]
        try:
            return json.loads("\n".join(texts))
        except (TypeError, ValueError) as exc:
            raise ToolError(f"{name} returned no JSON reply") from exc

    def _prometheus_listing(self) -> list[Observation]:
        """Prometheus ids are the anchor: k8s_container:<service label>, shown with the label as display name."""
        namespace, start, end = self._scope()
        selector = f'{{namespace="{namespace}"}}'
        if self._prometheus_http is not None and self._resolve("prometheus", "list_entities") is None:
            names = self._prometheus_http.label_values("service", selector, _rfc3339(start),
                                                       _rfc3339(end, round_up=True))
        else:
            names = self._grafana("prometheus", "list_entities", {
                "labelName": "service", "matches": [selector], "startRfc3339": _rfc3339(start),
                "endRfc3339": _rfc3339(end, round_up=True), "limit": settings.live_result_limit})
        if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
            raise ToolError("list_prometheus_label_values must return a list of label values")
        query = f"label_values({selector}, service)"
        return [
            self._obs("entity", "prometheus", name,
                      {"backend_id": _identifier("prometheus", f"k8s_container:{name}"), "display_name": name}, query)
            for name in names
        ]

    def _tempo_listing(self) -> list[Observation]:
        """Tempo's services as Tempo names them (its service.name), within the application and window."""
        namespace, window = self._tempo_range()
        names, query = self._tempo_attribute(build_traceql(namespace), "resource.service.name", "list_entities",
                                             window)
        # The observation's service stays unknown: Tempo's name is a vendor id here ('frontendservice' is
        # Prometheus' 'frontend'); only reconciliation may say which canonical service it is.
        return [self._obs("entity", "tempo", "unknown",
                          {"backend_id": _identifier("tempo", name), "display_name": name}, query) for name in names]

    def _tempo_details(self, service: str) -> list[Observation]:
        """What Tempo shows about one service: its name and the span operations it serves."""
        namespace, window = self._tempo_range()
        operations, query = self._tempo_attribute(build_traceql(namespace, service), "name", "details", window)
        payload = {"backend_id": service, "display_name": service, "operations": sorted(operations)[:50]}
        return [self._obs("entity_detail", "tempo", "unknown", payload, query)]

    def _tempo_attribute(self, selector: str, attribute: str, operation: str,
                         window: Mapping[str, str]) -> tuple[list[str], str]:
        """Values of one attribute among the spans selected in the window, and the query that found them.

        Tempo's own MCP server: spans counted by the attribute (its attribute-values tool has no time range).
        mcp-grafana: its attribute-values tool, which takes the window.
        """
        if self._resolve("tempo", "counts") is not None:
            query = f"{selector} | count_over_time() by ({attribute})"
            reply = self._grafana("tempo", "counts", {"query": query, **window})
            return _tempo_grouped(reply, attribute), f"{query} from {window['start']} to {window['end']}"
        reply = self._grafana("tempo", operation, {"name": attribute, "filter-query": selector, **window})
        return _tempo_values(reply), f"label_values({selector}, {attribute})"

    def error_span_counts(self) -> dict[str, int]:
        """Failed spans per Tempo service over the window (TraceQL count_over_time of status = error spans).

        Used by the incident-report scan: code faults show here (failing calls), not in resource metrics."""
        namespace, window = self._tempo_range()
        query = f"{build_traceql(namespace, errors=True)} | count_over_time() by (resource.service.name)"
        if self._resolve("tempo", "counts") is not None:  # Grafana Cloud Traces' own MCP server
            reply = self._grafana("tempo", "counts", {"query": query, **window})
        else:  # mcp-grafana
            reply = self._grafana("tempo", "query", {"query": query, "type": "instant", **window})
        return _tempo_grouped_counts(reply, "resource.service.name")

    def _tempo_metrics(self, service: str) -> list[Observation]:
        """Trace-derived service metrics (TraceQL metrics): Tempo's stand-in for Dynatrace's service metrics."""
        namespace, window = self._tempo_range()
        samples: list[dict[str, Any]] = []
        queries = tempo_metric_queries(namespace, service)
        for metric, query in queries.items():
            reply = self._grafana("tempo", "query", {"query": query, "type": "range", **window})
            samples.extend(_tempo_samples(reply, metric, service))
        query = " ; ".join(queries.values()) + f" from {window['start']} to {window['end']}"
        return [self._obs("metric", "tempo", "unknown", {"backend_id": service, "samples": samples}, query)]

    def _tempo_call_graph(self) -> tuple[list[dict[str, object]], str]:
        """Caller -> callee edges counted from a bounded sample of traces (mcp-grafana has no service-graph tool).

        A span whose parent span belongs to another service is one call from that service to this one.
        """
        namespace, window = self._tempo_range()
        query = build_traceql(namespace)
        found = self._grafana("tempo", "search", {"query": query, "limit": settings.live_topology_traces, **window})
        traces = found.get("traces", []) if isinstance(found, dict) else None
        if not isinstance(traces, list):
            raise ToolError("search_tempo_traces must return a traces list")
        trace_ids = []
        for trace in traces[: settings.live_topology_traces]:
            trace_id = trace.get("traceID") if isinstance(trace, dict) else None
            if not isinstance(trace_id, str) or not re.fullmatch(r"[0-9a-fA-F]{16,32}", trace_id):
                raise ToolError("search_tempo_traces returned an invalid trace id")
            trace_ids.append(trace_id)
        calls: dict[tuple[str, str], int] = {}
        for trace_id in trace_ids:
            trace = self._grafana("tempo", "trace", {"trace_id": trace_id, **window})
            for caller, callee in _trace_edges(trace):
                calls[(caller, callee)] = calls.get((caller, callee), 0) + 1
        rows = [{"caller": caller, "callee": callee, "call_count": count}
                for (caller, callee), count in sorted(calls.items())]
        return rows, f"{query} call graph from {len(trace_ids)} sampled traces, {window['start']} to {window['end']}"

    def _splunk_extras(self, query: str) -> dict[str, dict[str, object]]:
        """Vendor-specific arguments, fixed by Nidan (never by a model), keyed by the vendor tool they suit."""
        return {"splunk_run_query": _splunk_arguments(query, self._window)}

    def _resolve(self, backend: str, operation: str) -> str | None:
        """The one exposed vendor tool serving backend.operation, or None if there is none (or no endpoint)."""
        client = self._clients.get(backend)
        if client is None:
            return None
        key = f"{backend}.{operation}"
        exposed = {tool["name"] for tool in client.list_tools()}
        configured = settings.mcp_tool_names.get(key)
        candidates = (
            [configured] if configured else [name for name in TOOL_HINTS.get(key, (operation,)) if name in exposed]
        )
        return str(candidates[0]) if len(candidates) == 1 and candidates[0] in exposed else None

    def _read(
        self,
        backend: str,
        operation: str,
        arguments: Mapping[str, object],
        vendor_arguments: Mapping[str, Mapping[str, object]] | None = None,
    ) -> list[dict[str, Any]]:
        """vendor_arguments: for a resolved vendor tool with its own argument set, the full arguments to send."""
        client = self._clients.get(backend)
        if client is None:
            raise ToolError(f"No {backend} MCP endpoint configured")
        key = f"{backend}.{operation}"
        name = self._resolve(backend, operation)
        if name is None:
            exposed = {tool["name"] for tool in client.list_tools()}
            raise ToolError(
                f"Cannot resolve {key}; exposed tools: {', '.join(sorted(exposed))}; configure mcp_tool_names"
            )
        if vendor_arguments and name in vendor_arguments:
            translated = dict(vendor_arguments[name])
        else:
            names = settings.mcp_tool_arguments.get(key, {})
            translated = {names.get(arg, TOOL_ARGS.get(arg, arg)): value for arg, value in arguments.items()}
        result = client.call_tool(name, translated)
        records = _records(result, backend)
        if (backend, operation) == ("prometheus", "query"):
            # Samples, not rows: a row cap would silently drop whole services from anomaly detection. The
            # response is bounded by mcp_max_response_bytes instead.
            return records
        return records[: settings.live_result_limit]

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
    replay = case.get("live_window")
    window = LiveWindow.from_replay(replay) if isinstance(replay, Mapping) else None
    backends = case.get("live_backends")
    apm = apm_backend(backends)
    reader = case.get("prometheus_http")
    # A stack that names its vendors and has no user-experience backend gets no get_user_impact: offered anyway,
    # the model called it with a service name and lost one of its investigate reads (INC-077).
    no_experience = isinstance(backends, (list, tuple)) and bool(backends) and "experience" not in backends
    return [
        LiveTool(name, clients, case_id=str(case["case_id"]), knowledge_store=knowledge_store, window=window,
                 apm=apm, prometheus_http=reader if isinstance(reader, PrometheusHTTP) else None)
        for name in TOOL_DESCRIPTIONS
        if not (no_experience and name == "get_user_impact")
    ]


def apm_backend(live_backends: object) -> str:
    """'tempo' on a live stack with Tempo and no Dynatrace (Tempo then plays Dynatrace's role), else 'dynatrace'."""
    backends = set(live_backends) if isinstance(live_backends, (list, tuple, set, frozenset)) else set()
    return "tempo" if "tempo" in backends and "dynatrace" not in backends else "dynatrace"


def _tempo_values(reply: object) -> list[str]:
    """Values from Tempo's tag-values reply ({"tagValues": [{"type": ..., "value": ...}]}), de-duplicated."""
    rows = reply.get("tagValues") if isinstance(reply, dict) else None
    if not isinstance(rows, list):
        raise ToolError("list_tempo_attribute_values must return tagValues")
    values = [row.get("value") for row in rows if isinstance(row, dict)]
    if any(not isinstance(value, str) for value in values):
        raise ToolError("Tempo attribute values must be strings")
    return list(dict.fromkeys(values))


def _tempo_samples(reply: object, metric: str, service: str) -> list[dict[str, Any]]:
    """Samples from a TraceQL metrics range reply ({"series": [{"labels", "samples": [{timestampMs, value}]}]})."""
    series = reply.get("series") if isinstance(reply, dict) else None
    if series is None:
        return []
    if not isinstance(series, list):
        raise ToolError("query_tempo_metrics must return a series list")
    samples = []
    try:
        for item in series:
            for sample in item.get("samples") or []:
                if sample.get("value") is None:  # Tempo leaves a step with no spans empty; it is not a zero
                    continue
                stamp = datetime.fromtimestamp(int(sample["timestampMs"]) / 1000, UTC)
                samples.append({"timestamp": stamp.isoformat(), "value": _finite_sample(sample["value"]),
                                "metric": metric, "backend_id": service})
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ToolError("Tempo metrics need numeric timestamps and finite values") from exc
    return sorted(samples, key=lambda row: row["timestamp"])


def _tempo_grouped(reply: object, attribute: str) -> list[str]:
    """Attribute values from a TraceQL metrics instant reply grouped by that attribute, in reply order.

    {"series": [{"labels": [{"key": attribute, "value": {"stringValue": ...}}], "value": <count>}]}
    """
    series = reply.get("series") if isinstance(reply, dict) else None
    if series is None:
        return []
    if not isinstance(series, list):
        raise ToolError("TraceQL metrics must return a series list")
    values = []
    for item in series:
        labels = item.get("labels") if isinstance(item, dict) else None
        pairs = labels.items() if isinstance(labels, dict) else (
            (row.get("key"), row.get("value")) for row in labels or [] if isinstance(row, dict))
        for key, value in pairs:
            text = value.get("stringValue") if isinstance(value, dict) else value
            if key == attribute and isinstance(text, str) and text:
                values.append(text)
    return list(dict.fromkeys(values))


def _tempo_grouped_counts(reply: object, attribute: str) -> dict[str, int]:
    """{attribute value: count} from a TraceQL metrics instant reply grouped by that attribute."""
    series = reply.get("series") if isinstance(reply, dict) else None
    counts: dict[str, int] = {}
    for item in series if isinstance(series, list) else []:
        labels = item.get("labels") if isinstance(item, dict) else None
        pairs = labels.items() if isinstance(labels, dict) else (
            (row.get("key"), row.get("value")) for row in labels or [] if isinstance(row, dict))
        name = next((value.get("stringValue") if isinstance(value, dict) else value
                     for key, value in pairs if key == attribute), None)
        value = item.get("value") if isinstance(item, dict) else None
        if isinstance(name, str) and name and isinstance(value, (int, float)) and math.isfinite(value) and value > 0:
            counts[_identifier("tempo", name)] = counts.get(name, 0) + int(value)
    return counts


def _trace_edges(trace: object) -> list[tuple[str, str]]:
    """(caller, callee) service pairs in one trace reply: a span whose parent is another service's.

    mcp-grafana: {"services": [{"serviceName", "spans": [...]}]}. Grafana Cloud Traces' own MCP server:
    {"trace": {"services": [{"serviceName", "scopes": [{"spans": [...]}]}]}}.
    """
    if isinstance(trace, dict) and isinstance(trace.get("trace"), dict):
        trace = trace["trace"]
    services = trace.get("services") if isinstance(trace, dict) else None
    if not isinstance(services, list):
        raise ToolError("the trace reply must contain services with spans")
    owner: dict[str, str] = {}
    spans: list[tuple[str, dict]] = []
    for group in services:
        name = group.get("serviceName") if isinstance(group, dict) else None
        if not isinstance(name, str):
            raise ToolError("the trace reply has a service without a name")
        _identifier("tempo", name)
        scoped = [span for scope in group.get("scopes") or [] if isinstance(scope, dict)
                  for span in scope.get("spans") or []]
        for span in [*(group.get("spans") or []), *scoped]:
            if isinstance(span, dict) and isinstance(span.get("spanId"), str):
                owner[span["spanId"]] = name
                spans.append((name, span))
    return [
        (owner[span["parentSpanId"]], name)
        for name, span in spans
        if span.get("parentSpanId") in owner and owner[span["parentSpanId"]] != name
    ]


def _identifier(backend: str, value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(_NAMESPACE[backend], value):
        raise ToolError(f"Expected {backend} namespace; use list_entities for {backend}")
    return value


def _count(value: object) -> int:
    """A Splunk stats count (returned as text, or absent when nothing matched) as a non-negative int."""
    try:
        return max(0, int(float(str(value))))
    except (TypeError, ValueError, OverflowError):
        return 0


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
        if isinstance(data, list) or (data is None and "status" not in value):
            # mcp-grafana's query_prometheus: {"data": [<series>...], "hints": ..., "warnings": ...}
            matrix = data or []
        elif value.get("status") == "success" and isinstance(data, dict) and data.get("resultType") == "matrix":
            matrix = data["result"]  # the Prometheus HTTP API envelope
        else:
            raise ToolError("Prometheus must return successful raw matrix samples")
        try:
            value = [
                {
                    "timestamp": datetime.fromtimestamp(float(stamp), UTC).isoformat(),
                    "service": series["metric"]["service"],
                    "metric": series["metric"]["__name__"],
                    "value": _finite_sample(sample),
                }
                for series in matrix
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
