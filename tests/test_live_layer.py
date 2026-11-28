"""Prove live protocol and query boundaries without keys, network or vendor installations."""

from __future__ import annotations

import json
from datetime import datetime
import math
import re
from collections.abc import Callable

import httpx
import pytest

from nidan.access.live_tools import (
    LiveTool,
    LiveWindow,
    _records,
    build_dql,
    build_promql,
    build_spl,
    build_splunk_listing,
    live_metric_names,
    validate_dql,
    validate_promql,
    validate_spl,
)
from nidan.access.mcp import MCPClient
from nidan.config.settings import Settings
from nidan.models import ToolError


class FakeServer:
    """Expose controlled protocol replies so tests can assert which requests actually crossed HTTP."""

    def __init__(self, *, sse: bool = False, read_only: bool = True, destructive: bool = False,
                 version: str = "2025-03-26") -> None:
        self.requests: list[tuple[dict, dict]] = []
        self.sse = sse
        self.read_only = read_only
        self.destructive = destructive
        self.version = version
        self.result: dict = {"structuredContent": {"records": []}}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append((body, dict(request.headers)))
        method = body["method"]
        if "id" not in body:
            return httpx.Response(202)
        if method == "initialize":
            result = {"protocolVersion": self.version, "capabilities": {"tools": {}}}
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": "search",
                        "annotations": {"readOnlyHint": self.read_only, "destructiveHint": self.destructive},
                        "inputSchema": {
                            "type": "object",
                            "required": ["query"],
                            "properties": {"query": {"type": "string"}},
                            "additionalProperties": False,
                        },
                    }
                ]
            }
        else:
            result = self.result
        response = {"jsonrpc": "2.0", "id": body["id"], "result": result}
        headers = {"Mcp-Session-Id": "session-1"} if method == "initialize" else {}
        if self.sse:
            data = ': heartbeat\n\ndata: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n'
            data += "data: " + json.dumps(response) + "\n\n"
            return httpx.Response(200, text=data, headers={**headers, "Content-Type": "text/event-stream"})
        return httpx.Response(200, json=response, headers=headers)


@pytest.mark.parametrize("sse", [False, True])
def test_mcp_handshake_session_discovery_and_call(sse: bool) -> None:
    """The same client must negotiate and match response IDs over either approved transport format."""
    server = FakeServer(sse=sse)
    client = MCPClient("https://vendor.test/mcp", transport=httpx.MockTransport(server))
    assert client.call_tool("search", {"query": "bounded read"}) == server.result
    methods = [body["method"] for body, _headers in server.requests]
    assert methods == ["initialize", "notifications/initialized", "tools/list", "tools/call"]
    assert all(headers["mcp-session-id"] == "session-1" for _body, headers in server.requests[1:])
    assert server.requests[-1][1]["mcp-protocol-version"] == "2025-03-26"
    assert len(client.list_tools()) == 1
    assert len(server.requests) == 4
    client.close()


@pytest.mark.parametrize(
    "readonly,name,args",
    [
        (False, "search", {"query": "x"}),
        (True, "missing", {"query": "x"}),
        (True, "search", {}),
        (True, "search", {"query": "x", "write": True}),
    ],
)
def test_mcp_refuses_mutation_unknown_tools_and_bad_arguments(readonly: bool, name: str, args: dict) -> None:
    server = FakeServer(read_only=readonly)
    client = MCPClient("https://vendor.test/mcp", transport=httpx.MockTransport(server))
    with pytest.raises(ToolError):
        client.call_tool(name, args)
    assert not any(body["method"] == "tools/call" for body, _headers in server.requests)
    client.close()


def test_mcp_accepts_a_newer_supported_version_and_then_speaks_it() -> None:
    """Splunk's MCP Server answers 2025-11-25 to any request; MCP lets the client continue if it speaks it."""
    server = FakeServer(version="2025-11-25")
    client = MCPClient("https://vendor.test/mcp", transport=httpx.MockTransport(server))
    client.call_tool("search", {"query": "bounded read"})
    assert server.requests[0][0]["params"]["protocolVersion"] == "2025-03-26", "still asks for the configured one"
    assert client.protocol_version == "2025-11-25"
    assert all(headers["mcp-protocol-version"] == "2025-11-25" for _body, headers in server.requests[1:])
    client.close()


def test_reviewed_tool_runs_despite_destructive_annotation_but_keeps_every_other_check() -> None:
    """Decision A: an explicitly reviewed tool (Splunk's splunk_run_query) bypasses only the annotation check."""
    server = FakeServer(read_only=False, destructive=True)
    unreviewed = MCPClient("https://vendor.test/mcp", transport=httpx.MockTransport(server))
    with pytest.raises(ToolError, match="not explicitly read-only"):
        unreviewed.call_tool("search", {"query": "x"})
    reviewed = MCPClient("https://vendor.test/mcp", transport=httpx.MockTransport(server), reviewed_tools={"search"})
    assert reviewed.call_tool("search", {"query": "x"}) == server.result
    for name, args in (("search", {}), ("search", {"query": "x", "write": True}), ("other", {"query": "x"})):
        with pytest.raises(ToolError):
            reviewed.call_tool(name, args)
    assert sum(body["method"] == "tools/call" for body, _headers in server.requests) == 1
    unreviewed.close()
    reviewed.close()


@pytest.mark.parametrize("kind", ["timeout", "http", "json", "id", "rpc", "media", "version", "oversize"])
def test_mcp_failure_paths_are_tool_errors(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.access import mcp

    if kind == "oversize":
        monkeypatch.setattr(mcp, "settings", Settings(_env_file=None, mcp_max_response_bytes=10))

    def handler(request: httpx.Request) -> httpx.Response:
        if kind == "timeout":
            raise httpx.ReadTimeout("secret must not appear in tool error")
        if kind == "http":
            return httpx.Response(404)
        if kind == "json":
            return httpx.Response(200, text="{bad", headers={"content-type": "application/json"})
        if kind == "media":
            return httpx.Response(200, text="html", headers={"content-type": "text/html"})
        body = json.loads(request.content)
        response = {
            "jsonrpc": "2.0",
            "id": body["id"],
            "result": {"protocolVersion": "bad" if kind == "version" else "2025-03-26", "capabilities": {"tools": {}}},
        }
        if kind == "id":
            response["id"] = 999
        if kind == "rpc":
            response["error"] = {"message": "private backend details"}
        return httpx.Response(200, json=response)

    client = MCPClient("https://vendor.test/mcp", transport=httpx.MockTransport(handler))
    with pytest.raises(ToolError) as error:
        client.initialize()
    assert "secret" not in str(error.value) and "private backend" not in str(error.value)
    client.close()


def test_mcp_pagination_and_loop_detection() -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        if "id" not in body:
            return httpx.Response(202)
        if body["method"] == "initialize":
            result = {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}}
        else:
            result = {"tools": [], "nextCursor": "same"}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})

    client = MCPClient("https://vendor.test/mcp", transport=httpx.MockTransport(handler))
    with pytest.raises(ToolError, match="repeated cursor"):
        client.list_tools()
    assert len(requests) == 4
    client.close()


@pytest.mark.parametrize("url", ["file:///private/data", "https://token@vendor.test/mcp", "not-a-url"])
def test_mcp_rejects_non_http_and_embedded_credentials(url: str) -> None:
    with pytest.raises(ValueError):
        MCPClient(url)


def test_generated_queries_pass_before_execution() -> None:
    spl = build_spl("app:ledger:prod")
    dql = build_dql("SERVICE-C0417B")
    validate_spl(spl)
    validate_dql(dql)
    validate_promql(build_promql())
    assert "earliest=-30m" in spl and "head 1000" in spl
    assert "SERVICE-C0417B" in dql and "limit 1000" in dql


@pytest.mark.parametrize(
    "validator,query",
    [
        (validate_spl, "search * | delete"),
        (
            validate_spl,
            'index="prod" service_id="app:ledger:prod" earliest=-30m latest=now | head 1000 | outputlookup x',
        ),
        (validate_spl, 'index="prod" service_id="app:ledger:prod" earliest=-500m latest=now | head 1000'),
        (validate_dql, "fetch logs | limit 1000"),
        (validate_dql, "fetch metrics | delete"),
        (validate_promql, "container_cpu_usage_seconds_total"),
        (validate_promql, '{__name__=~".*"}[30d]'),
    ],
)
def test_query_validation_fails_closed(validator: Callable[[str], None], query: str) -> None:
    with pytest.raises(ToolError):
        validator(query)


@pytest.mark.parametrize(
    "builder,value",
    [
        (build_spl, "SERVICE-C0417B"),
        (build_dql, "app:ledger:prod"),
        (build_spl, 'app:ledger:prod" | delete'),
    ],
)
def test_queries_refuse_foreign_namespaces_and_injection(builder: Callable, value: str) -> None:
    with pytest.raises(ToolError, match="namespace"):
        builder(value)


def test_live_logs_preserve_frames_and_refuse_other_namespaces() -> None:
    server = FakeServer()
    server.result = {
        "structuredContent": {
            "records": [{"message": "KeyError request_id=1234", "level": "ERROR", "stack_frame": "ledger.py:commit:84"}]
        }
    }
    client = MCPClient("https://vendor.test/mcp", transport=httpx.MockTransport(server))
    tool = LiveTool("search_logs", {"splunk": client}, case_id="live-test")
    observations = tool(service_id="app:ledger:prod")
    row = observations[0].payload["records"][0]
    assert row["stack_frame"] == "ledger.py:commit:84"
    assert row["fault_signature"] == "code_exception" and row["severity"] == "error"
    assert observations[0].query == build_spl("app:ledger:prod")
    calls = len(server.requests)
    with pytest.raises(ToolError, match="splunk namespace"):
        tool(service_id="SERVICE-C0417B")
    assert len(server.requests) == calls
    client.close()


def test_resolution_error_names_discovered_surface() -> None:
    server = FakeServer()
    client = MCPClient("https://vendor.test/mcp", transport=httpx.MockTransport(server))
    tool = LiveTool("query_metric", {"dynatrace": client}, case_id="live-test")
    with pytest.raises(ToolError, match="exposed tools: search"):
        tool(entity_id="SERVICE-C0417B")
    client.close()


@pytest.mark.parametrize(
    "value", [{}, {"content": [{"type": "text", "text": "not json"}]}, {"structuredContent": {"records": ["bad"]}}]
)
def test_live_adapter_rejects_unknown_response_schemas(value: dict) -> None:
    with pytest.raises(ToolError):
        _records(value, "splunk")


def test_prometheus_matrix_is_normalized_to_raw_records() -> None:
    records = _records(
        {
            "structuredContent": {
                "status": "success",
                "data": {
                    "resultType": "matrix",
                    "result": [
                        {"metric": {"service": "ledger", "__name__": "errors"}, "values": [[1700000000, "1.5"]]}
                    ],
                },
            }
        },
        "prometheus",
    )
    assert records[0]["service"] == "ledger" and records[0]["value"] == 1.5
    assert records[0]["timestamp"].endswith("+00:00")


def test_live_graph_uses_all_vendor_clients_and_verifies_real_fixture_evidence() -> None:
    """Exercise the whole graph through fake HTTP, including raw detection and template normalization."""
    import re

    from nidan.access.tools import build_fixture_tools
    from nidan.agent.graph import investigate_case
    from nidan.agent.llm import OfflineProvider
    from nidan.data.fixtures import load_fixture_suite

    case = load_fixture_suite()[0]
    fixture_tools = {tool.name: tool for tool in build_fixture_tools(case)}
    capabilities = {
        "prometheus": ["query", "list_entities"],
        "splunk": ["search", "list_entities"],
        "dynatrace": ["query", "get_entity_details", "list_entities", "get_service_topology"],
        "tempo": ["get_service_topology"],
        "experience": ["get_user_impact", "list_entities"],
    }
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        backend = request.url.host.split(".")[0]
        if "id" not in body:
            return httpx.Response(202)
        if body["method"] == "initialize":
            result = {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}}
        elif body["method"] == "tools/list":
            result = {
                "tools": [
                    {"name": name, "annotations": {"readOnlyHint": True}, "inputSchema": {}}
                    for name in capabilities[backend]
                ]
            }
        else:
            name, args = body["params"]["name"], body["params"]["arguments"]
            calls.append((backend, name))
            if name == "list_entities":
                records = [row.payload for row in fixture_tools[name](backend=backend)]
            elif name == "query" and backend == "prometheus":
                records = case["metrics"].to_dict(orient="records")
            elif name == "query":
                entity = re.search(r"SERVICE-[A-Za-z0-9_-]+", args["query"])[0]
                records = fixture_tools["query_metric"](entity_id=entity)[0].payload["samples"]
            elif name == "search":
                entity = re.search(r"app:[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+", args["query"])[0]
                records = fixture_tools["search_logs"](service_id=entity)[0].payload["records"]
            elif name == "get_service_topology":
                records = [row.payload for row in fixture_tools[name](namespace=backend)]
            elif name == "get_user_impact":
                records = fixture_tools[name](entity_id=args["entity_id"])[0].payload["symptoms"]
            else:
                records = [row.payload for row in fixture_tools[name](entity_id=args["entity_id"])]
            result = {"structuredContent": {"records": json.loads(json.dumps(records, default=str))}}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})

    clients = {
        backend: MCPClient(f"https://{backend}.test/mcp", transport=httpx.MockTransport(handler))
        for backend in capabilities
    }
    try:
        verdict = investigate_case(
            {"case_id": "live-fake", "data_source": "live", "mcp_clients": clients}, provider=OfflineProvider()
        )
        assert case["ground_truth"]["root_cause_service"] in verdict.answer
        assert verdict.claims and all(claim.verified and claim.evidence_ids for claim in verdict.claims)
        assert verdict.entity_map and verdict.remediation
        assert {backend for backend, _name in calls} == set(capabilities)
        assert verdict.cost_inr == 0
    finally:
        for client in clients.values():
            client.close()


def test_live_unavailable_backends_degrade_to_abstention() -> None:
    from nidan.agent.graph import investigate_case
    from nidan.agent.llm import OfflineProvider

    verdict = investigate_case(
        {"case_id": "live-missing", "data_source": "live", "mcp_clients": {}}, provider=OfflineProvider()
    )
    assert "abstain" in verdict.answer.lower()
    assert not verdict.claims


def test_live_query_controls_reject_scope_injection(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.access import live_tools

    monkeypatch.setattr(live_tools, "settings", Settings(_env_file=None, live_scope='prod"} or *'))
    with pytest.raises(ToolError):
        build_spl("app:ledger:prod")
    with pytest.raises(ToolError):
        build_promql()


def test_mcp_execution_error_and_malformed_metadata_fail_explicitly() -> None:
    server = FakeServer()
    server.result = {"isError": True, "content": [{"text": "private details"}]}
    client = MCPClient("https://vendor.test/mcp", transport=httpx.MockTransport(server))
    with pytest.raises(ToolError, match="execution error"):
        client.call_tool("search", {"query": "read"})
    client._tools["search"]["annotations"] = "invalid"
    with pytest.raises(ToolError, match="read-only"):
        client.call_tool("search", {"query": "read"})
    client.close()


def test_splunk_raw_json_and_plain_messages_preserve_stack_and_severity() -> None:
    from nidan.signal.logs import template_logs

    rows = _records(
        {
            "structuredContent": {
                "results": [
                    {
                        "_raw": json.dumps(
                            {
                                "message": "TypeError src/main.py:42",
                                "severity": "ERROR",
                                "stack_trace": "src/main.py:42",
                            }
                        ),
                        "_time": "2026-01-01T00:00:00Z",
                        "timestamp": None,
                        "level": None,
                        "stack_frame": None,
                    },
                    {"_raw": "pool timeout at db.go:17", "log_level": "WARN"},
                ]
            }
        },
        "splunk",
    )
    templated = template_logs(rows)
    assert templated[0]["severity"] == "error"
    assert templated[0]["timestamp"] == "2026-01-01T00:00:00Z"
    assert templated[0]["stack_frame"] == "src/main.py:42"
    assert templated[1]["severity"] == "warn"
    assert templated[1]["fault_signature"] == "connection_pool"
    assert templated[1]["stack_frame"] == "db.go:17"


def test_dynatrace_timeseries_expands_nanosecond_bins_and_skips_nulls() -> None:
    payload = {
        "structuredContent": {
            "result": {
                "records": [
                    {
                        "dt.entity.service": "SERVICE-A",
                        "timeframe": {"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T00:03:00Z"},
                        "interval": "60000000000",
                        "value": [1.0, None, 3.0],
                    }
                ]
            }
        }
    }
    rows = _records(payload, "dynatrace")
    assert len(rows) == 2
    assert rows[1]["timestamp"] == "2026-01-01T00:02:00+00:00"
    assert rows[1]["backend_id"] == "SERVICE-A"
    assert rows[1]["value"] == 3.0


@pytest.mark.parametrize(
    "field,value",
    [
        ("interval", 0),
        ("interval", "bad"),
        ("value", [float("nan")]),
        ("value", [True]),
        ("value", [1] * 10),
        ("timeframe", {}),
    ],
)
def test_malformed_dynatrace_bins_fail_as_tool_errors(field: str, value: object) -> None:
    row = {
        "dt.entity.service": "SERVICE-A",
        "timeframe": {"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T00:01:00Z"},
        "interval": "60000000000",
        "value": [1],
    }
    with pytest.raises(ToolError, match="Dynatrace timeseries"):
        _records({"structuredContent": {"records": [{**row, field: value}]}}, "dynatrace")


@pytest.mark.parametrize(
    "series",
    [
        {"metric": {}, "values": [[1, "1"]]},
        {"metric": {"service": "a", "__name__": "cpu"}, "values": [[1, "NaN"]]},
        {"metric": {"service": "a", "__name__": "cpu"}, "values": [["bad", "1"]]},
    ],
)
def test_invalid_prometheus_matrix_values_and_labels_fail(series: dict) -> None:
    with pytest.raises(ToolError, match="Prometheus matrix"):
        _records(
            {"structuredContent": {"status": "success", "data": {"resultType": "matrix", "result": [series]}}},
            "prometheus",
        )


@pytest.mark.parametrize(
    "name,arguments,records",
    [
        ("search_logs", {"service_id": "app:a:prod"}, [{"service_id": "app:b:prod", "message": "fault"}]),
        ("query_metric", {"entity_id": "SERVICE-A"}, [{"backend_id": "SERVICE-B", "value": 1}]),
    ],
)
def test_live_responses_cannot_escape_the_requested_identifier(
    name: str,
    arguments: dict,
    records: list[dict],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = LiveTool(name, {}, case_id="scope-test")
    monkeypatch.setattr(tool, "_read", lambda backend, operation, arguments, vendor_arguments=None: records)
    with pytest.raises(ToolError, match="outside the requested identifier"):
        tool(**arguments)
REPLAY = {"run_id": "INC-076-20261126T1322", "namespace": "online-boutique",
          "window_start": "2026-11-26T13:22:00+00:00", "window_end": "2026-11-26T13:46:00.175868+00:00"}
EARLIEST, LATEST = "1795699320", "1795700762"  # 13:22:00 and 13:46:01 (+1: latest is exclusive)


class SplunkMCP:
    """Splunk MCP Server 2.1.0 as observed on the trial stack: answers only protocol 2025-11-25, issues no
    session id, marks splunk_run_query destructive, and wraps rows in {"results": [...]} as JSON text."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.versions: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.versions.append(request.headers.get("mcp-protocol-version", ""))
        if "id" not in body:
            return httpx.Response(202)
        if body["method"] == "initialize":
            result = {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}},
                      "serverInfo": {"name": "Splunk_MCP_Server", "version": "2.1.0"}}
        elif body["method"] == "tools/list":
            run_query = {"name": "splunk_run_query",
                         "inputSchema": {"type": "object", "required": ["query"],
                                         "properties": {key: {"type": "string"} for key in
                                                        ("query", "earliest_time", "latest_time", "app")}
                                         | {"row_limit": {"type": "integer", "maximum": 1000}}},
                         "annotations": {"readOnlyHint": False, "destructiveHint": True, "openWorldHint": False}}
            indexes = {"name": "splunk_get_indexes", "inputSchema": {"type": "object", "properties": {}},
                       "annotations": {"readOnlyHint": True, "destructiveHint": False}}
            result = {"tools": [indexes, run_query]}
        else:
            arguments = body["params"]["arguments"]
            self.calls.append(arguments)
            if "| stats count, sum(signal) as signal_lines by service_id" in arguments["query"]:
                rows = [{"service_id": "app:cartservice:prod", "count": "17778", "signal_lines": "0"},
                        {"service_id": "app:86a1b9:prod", "count": "20", "signal_lines": "12"}]
            else:
                service = re.search(r'service_id="([^"]+)"', arguments["query"])[1]
                rows = [{"_raw": "NullPointerException at AdService.getAds(AdService.java:121)", "level": "error",
                         "_time": "2026-11-26T13:45:59.969+00:00", "service_id": service, "_sourcetype": "rcaeval:log"},
                        {"_raw": "request complete", "_time": "2026-11-26T13:45:59.893+00:00", "service_id": service}]
            text = json.dumps({"results": rows, "truncated": False, "total_rows": len(rows)})
            result = {"content": [{"type": "text", "text": text}]}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})


def test_replay_window_spl_is_absolute_scoped_and_validated() -> None:
    window = LiveWindow.from_replay(REPLAY)
    search = build_spl("app:cartservice:prod", window)
    listing = build_splunk_listing(window)
    assert search == (f'index="main" namespace="online-boutique" service_id="app:cartservice:prod" '
                      f"earliest={EARLIEST} latest={LATEST} "
                      '| eval signal=if(match(_raw, "(?i)exception|error|traceback|panic|fatal"), 1, 0) '
                      "| sort 0 -signal -_time | head 1000 | eval _raw=substr(_raw, 1, 1000) "
                      "| fields _time _raw service_id level"), "failure-like lines first, each line capped"
    assert listing == (f'index="main" namespace="online-boutique" earliest={EARLIEST} latest={LATEST} '
                       '| eval signal=if(match(_raw, "(?i)exception|error|traceback|panic|fatal"), 1, 0) '
                       "| stats count, sum(signal) as signal_lines by service_id")
    validate_spl(search)
    validate_spl(listing)
    for tampered in (
        search.replace(f"earliest={EARLIEST}", "earliest=-30m"),  # relative start, absolute end
        search.replace(f"earliest={EARLIEST}", "earliest=1795600000"),  # longer than 6 hours
        search + " | delete",
        search.replace("substr(_raw, 1, 1000)", "substr(_raw, 1, 99999999)"),  # the line cap is fixed
        search.replace("| sort 0 -signal -_time ", "| sort 0 -signal -_time | outputlookup x "),
        search.replace("| fields _time _raw service_id level", "| outputlookup stolen"),
        listing + " | collect index=main",
        listing.replace("sum(signal)", "sum(x)"),
        listing.replace("(?i)exception|error", "(?i)exception|error|password"),  # only the fixed pattern
        listing.replace("| stats", "| outputlookup stolen | stats"),
    ):
        with pytest.raises(ToolError):
            validate_spl(tampered)
    with pytest.raises(ToolError, match="6 hours"):
        LiveWindow.from_replay({**REPLAY, "window_end": "2026-11-26T20:00:00+00:00"})
    with pytest.raises(ToolError):
        LiveWindow.from_replay({**REPLAY, "namespace": 'online-boutique" OR index=*'})


def test_splunk_mcp_server_lists_ids_and_reads_logs_inside_the_replay_window() -> None:
    server = SplunkMCP()
    client = MCPClient("https://splunk.test/mcp", transport=httpx.MockTransport(server),
                       reviewed_tools={"splunk_run_query"})
    window = LiveWindow.from_replay(REPLAY)
    entities = LiveTool("list_entities", {"splunk": client}, case_id="live", window=window)(backend="splunk")
    assert [(item.payload["backend_id"], item.payload["display_name"], item.payload["signal_lines"])
            for item in entities] == [("app:cartservice:prod", "cartservice", 0), ("app:86a1b9:prod", "86a1b9", 12)]
    assert entities[0].payload["log_lines"] == 17778
    assert all(item.service == "unknown" for item in entities), "only reconciliation names a service"
    logs = LiveTool("search_logs", {"splunk": client}, case_id="live", window=window)(service_id="app:86a1b9:prod")
    records = logs[0].payload["records"]
    assert records[0]["severity"] == "error" and records[0]["fault_signature"] == "code_exception"
    assert records[0]["stack_frame"] == "AdService.java:121" and records[1]["severity"] == "info"
    assert logs[0].query == build_spl("app:86a1b9:prod", window)
    for call in server.calls:  # the vendor's own window and row cap match the SPL, not its -6h/100 defaults
        assert (call["earliest_time"], call["latest_time"], call["row_limit"]) == (EARLIEST, LATEST, 1000)
        validate_spl(call["query"])
    assert set(server.versions[1:]) == {"2025-11-25"}
    client.close()


def test_splunk_run_query_is_refused_unless_reviewed() -> None:
    server = SplunkMCP()
    client = MCPClient("https://splunk.test/mcp", transport=httpx.MockTransport(server))
    with pytest.raises(ToolError, match="not explicitly read-only"):
        LiveTool("search_logs", {"splunk": client}, case_id="live")(service_id="app:86a1b9:prod")
    assert server.calls == []
    client.close()


START_S = 1795699320  # 13:22:00 UTC, the replay window's start
CPU = 'container_cpu_usage_seconds_total{namespace="online-boutique"}'
GRAFANA_REQUIRED = {"query_prometheus": ["datasourceUid", "expr", "endTime"],
                    "list_prometheus_label_values": ["datasourceUid", "labelName"],
                    "search_tempo_traces": ["datasourceUid", "query"], "get_tempo_trace": ["datasourceUid", "trace_id"],
                    "list_tempo_attribute_values": ["datasourceUid", "name"],
                    "query_tempo_metrics": ["datasourceUid", "query"]}
TRACES = ("16f46b37c99b7d8c962cb8d5d65befde", "2c1d34e8b0aa4f6f9e1b7c3d5a6f8e90")


def _cpu(service: str, step: int) -> float:
    """checkoutservice's CPU jumps at the fault (step 48 of 97); the others stay flat."""
    base = 0.1 + 0.002 * math.sin(step)
    return base + (0.8 if service == "checkoutservice" and step >= 48 else 0.0)


class GrafanaMCP:
    """mcp-grafana 2.3.0 as its source defines it: read-only Prometheus and Tempo tools, JSON replies in a text
    block, and for get_tempo_trace a differently shaped trace-viewer payload in structuredContent."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "id" not in body:
            return httpx.Response(202)
        if body["method"] == "initialize":
            result = {"protocolVersion": body["params"]["protocolVersion"], "capabilities": {"tools": {}},
                      "serverInfo": {"name": "mcp-grafana", "version": "2.3.0"}}
        elif body["method"] == "tools/list":
            result = {"tools": [{"name": name, "inputSchema": {"type": "object", "required": required},
                                 "annotations": {"readOnlyHint": True, "destructiveHint": False}}
                                for name, required in GRAFANA_REQUIRED.items()]}
        else:
            name, args = body["params"]["name"], body["params"]["arguments"]
            self.calls.append((name, args))
            reply, structured = self.reply(name, args), None
            if name == "get_tempo_trace":
                structured = {"traceId": args["trace_id"], "spans": [{"id": "x", "serviceName": "decoy"}]}
            result = {"content": [{"type": "text", "text": json.dumps(reply)}]}
            if structured:
                result["structuredContent"] = structured
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})

    @staticmethod
    def reply(name: str, args: dict) -> object:
        if name == "query_prometheus":
            if not args.get("expr", CPU).startswith("container_cpu_usage_seconds_total{"):
                return {"data": []}  # this fake holds only the CPU family; the others have no series
            return {"data": [{"metric": {"__name__": "container_cpu_usage_seconds_total", "service": service,
                                         "namespace": "online-boutique"},
                              "values": [[START_S + 15 * step, str(_cpu(service, step))] for step in range(97)]}
                             for service in ("checkoutservice", "frontend", "paymentservice")]}
        if name == "list_prometheus_label_values":
            return ["checkoutservice", "frontend", "paymentservice"]
        if name == "list_tempo_attribute_values" and args["name"] == "resource.service.name":
            return {"tagValues": [{"type": "string", "value": value}
                                  for value in ("checkoutservice", "frontendservice", "paymentservice")]}
        if name == "list_tempo_attribute_values":
            return {"tagValues": [{"type": "string", "value": "hipstershop.CheckoutService/PlaceOrder"}]}
        if name == "search_tempo_traces":
            return {"traces": [{"traceID": trace, "rootServiceName": "frontendservice"} for trace in TRACES]}
        if name == "get_tempo_trace":
            return {"traceId": args["trace_id"], "services": [
                {"serviceName": "frontendservice", "spans": [{"spanId": "a1", "name": "GET /cart"}]},
                {"serviceName": "checkoutservice", "spans": [{"spanId": "b1", "parentSpanId": "a1"},
                                                             {"spanId": "b2", "parentSpanId": "b1"}]},
                {"serviceName": "paymentservice", "spans": [{"spanId": "c1", "parentSpanId": "b2"}]}]}
        return {"series": [{"labels": {}, "samples": [{"timestampMs": (START_S + 60 * step) * 1000,
                                                        "value": 0.05 + step / 100} for step in range(3)]}]}


def test_mcp_grafana_prometheus_reads_the_replay_window_as_a_range_query() -> None:
    server = GrafanaMCP()
    client = MCPClient("https://grafana.test/mcp", transport=httpx.MockTransport(server))
    window = LiveWindow.from_replay(REPLAY)
    anomalies = LiveTool("detect_anomalies", {"prometheus": client}, case_id="live", window=window, apm="tempo")()
    assert {item.service for item in anomalies} == {"checkoutservice"}
    queries = [args for name, args in server.calls if name == "query_prometheus"]
    assert len(queries) == len(live_metric_names()), "one range query per replayed metric family"
    args = next(item for item in queries if item["expr"].startswith("container_cpu"))
    assert args == {
        "datasourceUid": "grafanacloud-prom", "expr": 'container_cpu_usage_seconds_total{namespace="online-boutique"}',
        "queryType": "range", "startTime": "2026-11-26T13:22:00Z", "endTime": "2026-11-26T13:46:01Z",
        "stepSeconds": 15}
    entities = LiveTool("list_entities", {"prometheus": client}, case_id="live", window=window)(backend="prometheus")
    assert [(item.payload["backend_id"], item.service) for item in entities][0] == (
        "k8s_container:checkoutservice", "checkoutservice")
    assert server.calls[-1][1]["matches"] == ['{namespace="online-boutique"}']
    client.close()


def test_tempo_plays_dynatrace_role_in_its_own_ids() -> None:
    server = GrafanaMCP()
    client = MCPClient("https://grafana.test/mcp", transport=httpx.MockTransport(server))
    window = LiveWindow.from_replay(REPLAY)

    def tool(name: str) -> LiveTool:
        return LiveTool(name, {"tempo": client}, case_id="live", window=window, apm="tempo")

    listing = tool("list_entities")(backend="tempo")
    assert [item.payload["display_name"] for item in listing] == ["checkoutservice", "frontendservice",
                                                                  "paymentservice"]
    assert all(item.service == "unknown" for item in listing), "Tempo's name is a vendor id, not a service"
    detail = tool("get_entity_details")(entity_id="checkoutservice")[0]
    assert detail.payload["operations"] == ["hipstershop.CheckoutService/PlaceOrder"]
    metric = tool("query_metric")(entity_id="checkoutservice")[0]
    assert {row["metric"] for row in metric.payload["samples"]} == {"tempo_span_duration_p99_seconds",
                                                                    "tempo_span_errors_per_second"}
    queries = [args["query"] for name, args in server.calls if name == "query_tempo_metrics"]
    assert queries == ['{ resource.service.namespace = "online-boutique" && resource.service.name = '
                       '"checkoutservice" } | quantile_over_time(span:duration, .99)',
                       '{ resource.service.namespace = "online-boutique" && resource.service.name = '
                       '"checkoutservice" && status = error } | rate()']
    edges = tool("get_service_topology")(namespace="tempo")
    assert [(e.payload["caller"], e.payload["callee"], e.payload["call_count"]) for e in edges] == [
        ("checkoutservice", "paymentservice", 2), ("frontendservice", "checkoutservice", 2)], "decoy ignored"
    assert "2 sampled traces" in edges[0].query
    assert all(args["start"] == "2026-11-26T13:22:00Z" and args["end"] == "2026-11-26T13:46:01Z"
               for _name, args in server.calls)
    assert "Tempo" in tool("query_metric").description and "Dynatrace" not in tool("query_metric").description
    for bad in ("SERVICE-ABC", 'checkout" || true'):
        with pytest.raises(ToolError, match="tempo namespace"):
            tool("query_metric")(entity_id=bad)
    with pytest.raises(ToolError, match="tempo namespace"):
        tool("get_service_topology")(namespace="dynatrace")
    client.close()


TEMPO_TOOLS = {  # Grafana Cloud Traces' own MCP server, as its tools/list showed (all read-only)
    "get-attribute-values": ["name", "filter-query"],
    "traceql-search": ["query", "start", "end"],
    "get-trace": ["trace_id", "start", "end"],
    "traceql-metrics-instant": ["query", "start", "end"],
    "traceql-metrics-range": ["query", "start", "end"],
}


class TempoNativeMCP:
    """Grafana Cloud Traces' MCP server with the reply shapes a real probe of the INC-076 replay returned."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "id" not in body:
            return httpx.Response(202)
        if body["method"] == "initialize":
            result = {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}}
        elif body["method"] == "tools/list":
            result = {"tools": [{"name": name, "annotations": {"readOnlyHint": True, "destructiveHint": False},
                                 "inputSchema": {"type": "object", "required": [args[0]],
                                                 "properties": {arg: {"type": "string"} for arg in args}}}
                                for name, args in TEMPO_TOOLS.items()]}
        else:
            name, args = body["params"]["name"], body["params"]["arguments"]
            self.calls.append((name, args))
            result = {"content": [{"type": "text", "text": json.dumps(self.reply(name, args))}]}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})

    @staticmethod
    def reply(name: str, args: dict) -> object:
        def label(key: str, value: str) -> dict:
            return {"labels": [{"key": key, "value": {"stringValue": value}}], "value": 10}

        if name == "get-attribute-values":
            return {"tagValues": {}}  # no time range: an older replay is outside its default window
        if name == "traceql-metrics-instant" and "by (resource.service.name)" in args["query"]:
            return {"series": [label("resource.service.name", value)
                               for value in ("checkoutservice", "frontendservice", "paymentservice")]}
        if name == "traceql-metrics-instant":
            return {"series": [label("name", "hipstershop.CheckoutService/PlaceOrder")]}
        if name == "traceql-search":
            return {"traces": [{"traceID": "1052b1e8d21f5e0a1a6c25c72879fb", "rootServiceName": "frontendservice"}],
                    "metrics": {}}
        if name == "get-trace":
            return {"trace": {"traceId": "001052b1e8d21f5e0a1a6c25c72879fb", "services": [
                {"serviceName": "frontendservice", "scopes": [{"name": "s", "spans": [{"spanId": "a1"}]}]},
                {"serviceName": "checkoutservice", "scopes": [{"name": "s", "spans": [
                    {"spanId": "b1", "parentSpanId": "a1"}, {"spanId": "b2", "parentSpanId": "b1"}]}]},
                {"serviceName": "paymentservice", "scopes": [{"name": "s", "spans": [
                    {"spanId": "c1", "parentSpanId": "b2"}]}]}]}, "status": {}}
        return {"series": [{"labels": [{"key": "p", "value": {"doubleValue": 0.99}}],
                            "samples": [{"timestampMs": str(START_S * 1000)},  # an empty step: no value
                                        {"timestampMs": str((START_S + 5) * 1000), "value": 2.147483648}]}],
                "step": 5000}


def test_grafana_cloud_traces_own_mcp_server_serves_tempo_in_dynatrace_role() -> None:
    server = TempoNativeMCP()
    client = MCPClient("https://stack.grafana.net/tempo/api/mcp", transport=httpx.MockTransport(server))
    window = LiveWindow.from_replay(REPLAY)

    def tool(name: str) -> LiveTool:
        return LiveTool(name, {"tempo": client}, case_id="live", window=window, apm="tempo")

    listing = tool("list_entities")(backend="tempo")
    assert [item.payload["backend_id"] for item in listing] == ["checkoutservice", "frontendservice", "paymentservice"]
    assert "count_over_time() by (resource.service.name)" in listing[0].query, "counted over the window"
    detail = tool("get_entity_details")(entity_id="checkoutservice")[0]
    assert detail.payload["operations"] == ["hipstershop.CheckoutService/PlaceOrder"]
    metric = tool("query_metric")(entity_id="checkoutservice")[0]
    assert [row["value"] for row in metric.payload["samples"]] == [2.147483648, 2.147483648], "empty steps skipped"
    edges = tool("get_service_topology")(namespace="tempo")
    assert [(e.payload["caller"], e.payload["callee"]) for e in edges] == [
        ("checkoutservice", "paymentservice"), ("frontendservice", "checkoutservice")]
    names = {name for name, _args in server.calls}
    assert "get-attribute-values" not in names, "its missing time range would hide an older replay"
    for name, args in server.calls:  # only declared arguments: no datasourceUid, limit or type
        assert set(args) <= set(TEMPO_TOOLS[name]), (name, args)
        assert (args["start"], args["end"]) == ("2026-11-26T13:22:00Z", "2026-11-26T13:46:01Z")
    client.close()


class PrometheusAPI:
    """Grafana Cloud's Prometheus query API (.../api/prom/api/v1/...), in the standard Prometheus envelope."""

    def __init__(self, status: int = 200) -> None:
        self.requests: list[httpx.Request] = []
        self.status = status

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.status != 200:
            return httpx.Response(self.status, text="unauthorized: token secret-value lacks scope")
        if request.url.path.endswith("/api/v1/query_range"):
            matrix = GrafanaMCP.reply("query_prometheus", {"expr": request.url.params["query"]})["data"]
            return httpx.Response(200, json={"status": "success", "data": {"resultType": "matrix", "result": matrix}})
        if request.url.path.endswith("/api/v1/label/service/values"):
            return httpx.Response(200, json={"status": "success", "data": ["checkoutservice", "frontend"]})
        return httpx.Response(404)


def _prometheus(server: PrometheusAPI) -> object:
    from nidan.access.live_tools import PrometheusHTTP

    return PrometheusHTTP("https://prometheus-prod-43.grafana.net/api/prom", "3799708", "read-token",
                          transport=httpx.MockTransport(server))


def test_prometheus_over_https_reads_the_replay_window_with_two_fixed_gets() -> None:
    server = PrometheusAPI()
    reader = _prometheus(server)
    window = LiveWindow.from_replay(REPLAY)
    anomalies = LiveTool("detect_anomalies", {}, case_id="live", window=window, apm="tempo",
                         prometheus_http=reader)()
    assert {item.service for item in anomalies} == {"checkoutservice"}
    assert anomalies[0].query.startswith(
        f'{{namespace="online-boutique"}} for {len(live_metric_names())} replayed metric families from')
    entities = LiveTool("list_entities", {}, case_id="live", window=window, prometheus_http=reader)(
        backend="prometheus")
    assert [(item.payload["backend_id"], item.service) for item in entities] == [
        ("k8s_container:checkoutservice", "checkoutservice"), ("k8s_container:frontend", "frontend")]
    ranges = [r for r in server.requests if r.url.path == "/api/prom/api/v1/query_range"]
    second = next(r for r in server.requests if r.url.path.endswith("/values"))
    first = next(r for r in ranges if r.url.params["query"].startswith("container_cpu"))
    assert len(ranges) == len(live_metric_names()) and all(r.method == "GET" for r in server.requests)
    assert dict(first.url.params) == {
        "query": 'container_cpu_usage_seconds_total{namespace="online-boutique"}',
        "start": "2026-11-26T13:22:00Z", "end": "2026-11-26T13:46:01Z", "step": "15"}
    assert second.url.path == "/api/prom/api/v1/label/service/values"
    assert dict(second.url.params)["match[]"] == '{namespace="online-boutique"}'
    assert first.headers["authorization"].startswith("Basic ")
    reader.close()


def test_prometheus_https_failures_are_tool_errors_without_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.access import live_tools
    from nidan.access.live_tools import PrometheusHTTP

    window = LiveWindow.from_replay(REPLAY)
    reader = _prometheus(PrometheusAPI(status=401))
    with pytest.raises(ToolError, match="metrics:read") as error:
        LiveTool("detect_anomalies", {}, case_id="live", window=window, prometheus_http=reader)()
    assert "secret" not in str(error.value) and "read-token" not in str(error.value)
    monkeypatch.setattr(live_tools, "settings", Settings(_env_file=None, mcp_max_response_bytes=100))
    with pytest.raises(ToolError, match="byte limit"):
        _prometheus(PrometheusAPI()).query_range(CPU, "a", "b", 15)
    for url in ("http://prometheus.test/api/prom", "https://user:pass@prometheus.test/api/prom"):
        with pytest.raises(ValueError, match="HTTPS"):
            PrometheusHTTP(url, "id", "token")
    assert PrometheusHTTP.from_settings() is None, "no read token configured"


def test_prometheus_mcp_samples_are_not_cut_by_the_log_row_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """17 services x 97 steps is ~1,650 samples: a 1,000-row cap would silently drop whole services."""
    from nidan.access import live_tools

    monkeypatch.setattr(live_tools, "settings", Settings(_env_file=None, live_result_limit=100))
    server = GrafanaMCP()
    client = MCPClient("https://grafana.test/mcp", transport=httpx.MockTransport(server))
    tool = LiveTool("detect_anomalies", {"prometheus": client}, case_id="live", window=LiveWindow.from_replay(REPLAY))
    rows = tool._read("prometheus", "query", {"query": CPU}, {"query_prometheus": {"datasourceUid": "u",
                                                                                     "expr": CPU, "endTime": "e"}})
    assert len(rows) == 3 * 97
    client.close()


def test_three_tool_stack_with_prometheus_over_https_and_tempo_on_its_own_mcp_server() -> None:
    from nidan.agent.graph import investigate_case
    from nidan.agent.llm import OfflineProvider

    tempo, splunk, prometheus = TempoNativeMCP(), SplunkMCP(), PrometheusAPI()
    clients = {"tempo": MCPClient("https://stack.grafana.net/tempo/api/mcp", transport=httpx.MockTransport(tempo)),
               "splunk": MCPClient("https://splunk.test/mcp", transport=httpx.MockTransport(splunk),
                                   reviewed_tools={"splunk_run_query"})}
    reader = _prometheus(prometheus)
    case = {"case_id": "live-3", "data_source": "live", "mcp_clients": clients, "prometheus_http": reader,
            "live_window": REPLAY, "live_backends": ["prometheus", "splunk", "tempo"]}
    try:
        verdict = investigate_case(case, provider=OfflineProvider())
    finally:
        for client in clients.values():
            client.close()
        reader.close()
    assert "checkoutservice" in verdict.answer
    assert any(link.backend == "tempo" and link.backend_id == "checkoutservice" for link in verdict.entity_map.values())
    assert {request.url.path.rsplit("/", 1)[-1] for request in prometheus.requests} == {"query_range", "values"}
    assert tempo.calls and splunk.calls


def test_api_accepts_prometheus_over_https_in_place_of_an_mcp_endpoint(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from nidan.access import live_tools
    from nidan.api import main

    monkeypatch.chdir(tmp_path)
    started = []
    monkeypatch.setattr(main.Investigations, "start", lambda self, case: started.append(case) or {"ok": "yes"})
    two = {name: f"https://{name}.test/mcp" for name in ("splunk", "tempo")}
    monkeypatch.setattr(main, "settings", Settings(_env_file=None, mcp_endpoints=two))
    monkeypatch.setattr(live_tools, "settings", Settings(_env_file=None, mcp_endpoints=two))
    with TestClient(main.create_app()) as client:
        response = client.post("/investigate/live")
        assert response.status_code == 503 and "NIDAN_PROMETHEUS_READ_TOKEN" in response.json()["detail"]
    https = Settings(_env_file=None, mcp_endpoints=two, prometheus_read_token="t",
                     prometheus_remote_write_url="https://prometheus-prod-43.grafana.net/api/prom/push")
    monkeypatch.setattr(main, "settings", https)
    monkeypatch.setattr(live_tools, "settings", https)
    with TestClient(main.create_app()) as client:
        assert client.post("/investigate/live").status_code == 202
        assert started[-1]["live_backends"] == ["prometheus", "splunk", "tempo"]


def test_live_stack_names_services_only_from_the_prometheus_anchor() -> None:
    from nidan.access.tools import make_observation
    from nidan.agent.nodes import _known_services

    def obs(kind: str, source: str, service: str, payload: dict) -> object:
        return make_observation(case_id="c", kind=kind, source=source, service=service, summary="s", payload=payload)

    observations = [
        obs("anomaly", "prometheus", "checkoutservice", {}),
        obs("entity", "prometheus", "frontend", {"backend_id": "k8s_container:frontend", "display_name": "frontend"}),
        obs("entity", "splunk", "unknown", {"backend_id": "app:86a1b9:prod", "display_name": "86a1b9"}),
        obs("entity", "tempo", "unknown", {"backend_id": "frontendservice", "display_name": "frontendservice"}),
        obs("topology", "tempo", "frontendservice", {"caller": "frontendservice", "callee": "checkoutservice",
                                                     "call_count": 2}),
    ]
    assert _known_services(observations, anchor_only=True) == ["checkoutservice", "frontend"]
    assert "frontendservice" in _known_services(observations), "fixtures and benchmark keep their rule"


def test_three_tool_live_investigation_runs_end_to_end_without_dynatrace_or_experience() -> None:
    from nidan.agent.graph import investigate_case
    from nidan.agent.llm import OfflineProvider

    grafana, splunk = GrafanaMCP(), SplunkMCP()
    clients = {
        "prometheus": MCPClient("https://prometheus.test/mcp", transport=httpx.MockTransport(grafana)),
        "tempo": MCPClient("https://tempo.test/mcp", transport=httpx.MockTransport(grafana)),
        "splunk": MCPClient("https://splunk.test/mcp", transport=httpx.MockTransport(splunk),
                            reviewed_tools={"splunk_run_query"}),
    }
    case = {"case_id": "live-3", "data_source": "live", "mcp_clients": clients, "live_window": REPLAY,
            "live_backends": ["prometheus", "splunk", "tempo"]}
    try:
        verdict = investigate_case(case, provider=OfflineProvider())
    finally:
        for client in clients.values():
            client.close()
    assert "checkoutservice" in verdict.answer
    assert verdict.claims and all(claim.verified for claim in verdict.claims)
    assert {link.backend for link in verdict.entity_map.values()} <= {"prometheus", "splunk", "tempo"}
    assert any(link.backend == "tempo" and link.backend_id == "checkoutservice" for link in verdict.entity_map.values())
    called = {name for name, _args in grafana.calls}
    assert {"query_prometheus", "search_tempo_traces", "get_tempo_trace", "list_tempo_attribute_values",
            "query_tempo_metrics", "list_prometheus_label_values"} <= called
    assert splunk.calls, "logs were read from Splunk"


def test_api_runs_the_three_tool_stack_without_dynatrace_or_experience(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from nidan.api import main

    monkeypatch.chdir(tmp_path)
    started = []
    monkeypatch.setattr(main.Investigations, "start", lambda self, case: started.append(case) or {"ok": "yes"})
    three = {name: f"https://{name}.test/mcp" for name in ("prometheus", "splunk", "tempo")}
    monkeypatch.setattr(main, "settings", Settings(_env_file=None, mcp_endpoints=three))
    with TestClient(main.create_app()) as client:
        assert client.post("/investigate/live").status_code == 202
        assert started[-1]["live_backends"] == ["prometheus", "splunk", "tempo"]
    monkeypatch.setattr(main, "settings", Settings(_env_file=None, mcp_endpoints={"prometheus": "https://p.test/mcp",
                                                                                 "splunk": "https://s.test/mcp"}))
    with TestClient(main.create_app()) as client:
        response = client.post("/investigate/live")
        assert response.status_code == 503 and "tempo" in response.json()["detail"]


def _replays(root, entries: list[dict]) -> None:
    live = root / "data" / "live"
    live.mkdir(parents=True)
    (live / "replays.json").write_text(json.dumps(entries), encoding="utf-8")


def test_only_completed_replays_can_be_investigated_newest_first(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.ingest import upload

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(upload, "_now", lambda: datetime.fromisoformat("2026-11-26T14:00:00+00:00").timestamp())
    with pytest.raises(FileNotFoundError, match="no completed replay"):
        upload.completed_replay()
    stopped = {**REPLAY, "run_id": "INC-076-20261126T1250", "window_start": "2026-11-26T12:50:00+00:00",
               "complete": False}
    older = {**REPLAY, "run_id": "INC-086-20261125T0900", "window_start": "2026-11-25T09:00:00+00:00",
             "complete": True}
    _replays(tmp_path, [stopped, older, {**REPLAY, "complete": True}])
    assert [entry["run_id"] for entry in upload.completed_replays()] == [REPLAY["run_id"], older["run_id"]]
    assert upload.completed_replay()["run_id"] == REPLAY["run_id"]
    assert upload.completed_replay(older["run_id"]) == older
    with pytest.raises(FileNotFoundError, match="no completed replay called"):
        upload.completed_replay(stopped["run_id"])


def test_api_pins_a_live_investigation_to_a_completed_replay(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from nidan.api import main
    from nidan.ingest import upload

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(upload, "_now", lambda: datetime.fromisoformat("2026-11-26T14:00:00+00:00").timestamp())
    _replays(tmp_path, [{**REPLAY, "incident": "INC-076", "signals": ["metrics"], "complete": True}])
    endpoints = {name: f"https://{name}.test/mcp" for name in ("splunk", "dynatrace", "prometheus", "tempo",
                                                                "experience")}
    monkeypatch.setattr(main, "settings", Settings(_env_file=None, mcp_endpoints=endpoints))
    started = []
    monkeypatch.setattr(main.Investigations, "start", lambda self, case: started.append(case) or {"ok": "yes"})
    with TestClient(main.create_app()) as client:
        assert [entry["run_id"] for entry in client.get("/replays").json()] == [REPLAY["run_id"]]
        page = client.get("/").text
        assert 'id="ingest-tab"' in page and 'id="ingestion"' in page and 'id="target"' in page
        assert "/ingest/replays" in page and 'id="model"' in page
        assert client.post("/investigate/live", json={"run_id": REPLAY["run_id"]}).status_code == 202
        assert started[-1]["live_window"] == {key: REPLAY[key] for key in REPLAY}
        assert client.post("/investigate/live").status_code == 202 and "live_window" not in started[-1]
        assert client.post("/investigate/live", json={"run_id": "INC-099-20261126T0000"}).status_code == 404
        assert client.post("/investigate/live", json={"run_id": "../../etc"}).status_code == 422


def test_live_knowledge_documents_use_the_same_blind_payload_as_fixture_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.access import live_tools
    from nidan.knowledge import store

    config = Settings(_env_file=None, enable_decoys=True)
    monkeypatch.setattr(live_tools, 'settings', config)
    monkeypatch.setattr(store, 'settings', config)
    tool = LiveTool('search_knowledge', {}, case_id='live-test', knowledge_store=store.KnowledgeStore())
    observations = tool(query='ledger connection pool timeout exhaustion database wait retries')
    assert observations
    for observation in observations:
        assert observation.payload['id'].startswith('doc-')
        assert observation.payload['source'] == 'knowledge_corpus'
        assert not {'is_decoy', 'plausibility'} & observation.payload.keys()


# ---------------------------------------------------------------- incident memory (confirmed postmortems)

def _live_record(investigation_id: str = "a" * 32, provider: str = "anthropic") -> dict:
    """A saved live run record, as the API writes it, for a checkoutservice CPU incident."""
    anomaly = {"kind": "anomaly", "service": "checkoutservice", "source": "prometheus", "observation_id": "o1",
               "payload": {"metric": "container_cpu_usage_seconds_total:rate", "direction": "increase",
                           "z_score": 25.7}}
    logs = {"kind": "logs", "service": "unknown", "source": "splunk", "observation_id": "o2",
            "payload": {"records": [{"fault_signature": "cpu_saturation", "severity": "error",
                                     "template": "worker queue full"}]}}
    return {"run_id": f"api-{investigation_id}", "live_window": REPLAY, "provider": provider,
            "events": [{"stage": "triage", "update": {"observations": [anomaly, logs]}}],
            "verdict": {"remediation": {"action_class": "scale_capacity", "description": "add worker capacity"}}}


def test_a_confirmed_incident_becomes_a_retrievable_postmortem(tmp_path) -> None:
    from nidan.knowledge import memory

    path = tmp_path / "memory.json"
    with pytest.raises(ValueError, match="unknown fault class"):
        memory.entry_from_run(_live_record(), service="checkoutservice", fault_type="cpu", incident="INC-076")
    entry = memory.entry_from_run(_live_record(), service="checkoutservice", fault_type="cpu_saturation",
                                  note="confirmed from the CPU graph", incident="INC-076")
    assert entry["memory_id"].startswith("mem-") and entry["action_class"] == "scale_capacity"
    for words in ("INC-076", "checkoutservice cpu saturation", "container_cpu_usage_seconds_total",
                  "cpu_saturation", "worker queue full", "scale_capacity", "confirmed from the CPU graph"):
        assert words in entry["text"], words
    memory.add(entry, path)
    memory.add(entry, path)  # the same run, service and fault replaces rather than duplicates
    assert [item["memory_id"] for item in memory.load(path)] == [entry["memory_id"]]
    (document,) = memory.documents(path)
    assert document["document_type"] == "incident_memory" and document["service"] is None, "unscoped library"
    assert memory.delete(entry["memory_id"], path) and memory.load(path) == []
    assert not memory.delete(entry["memory_id"], path)


def test_memory_retrieves_only_hosted_model_diagnoses(tmp_path) -> None:
    from nidan.knowledge import memory

    runs = tmp_path / "runs"
    runs.mkdir()
    hosted = memory.entry_from_run(_live_record("a" * 32), service="checkoutservice", fault_type="cpu_saturation")
    offline = memory.entry_from_run(_live_record("b" * 32, provider="offline"), service="checkoutservice",
                                    fault_type="disk_pressure")
    assert hosted["provider"] == "anthropic" and offline["provider"] == "offline"
    # Entries saved before the provider was stored: looked up in their run record; untraceable ones are left out.
    legacy_hosted = {key: value for key, value in {**hosted, "memory_id": "mem-00000000000c",
                                                    "run_id": "api-" + "c" * 32}.items() if key != "provider"}
    legacy_offline = {**legacy_hosted, "memory_id": "mem-00000000000d", "run_id": "api-" + "d" * 32}
    legacy_unknown = {**legacy_hosted, "memory_id": "mem-00000000000e", "run_id": "api-" + "e" * 32}
    (runs / ("api-" + "c" * 32 + ".json")).write_text(json.dumps(_live_record("c" * 32)), encoding="utf-8")
    (runs / ("api-" + "d" * 32 + ".json")).write_text(json.dumps(_live_record("d" * 32, provider="offline")),
                                                      encoding="utf-8")
    entries = [hosted, offline, legacy_hosted, legacy_offline, legacy_unknown]
    kept = [document["id"] for document in memory.documents(entries=entries, runs=runs)]
    assert kept == [hosted["memory_id"], "mem-00000000000c"], "offline and untraceable entries are never retrieved"


def _memory_run(use_memory: bool) -> list:
    """One live 3-tool investigation on fakes; the incident-memory knowledge observations it retrieved."""
    from nidan.agent.graph import build_investigation_graph
    from nidan.agent.llm import OfflineProvider

    tempo, splunk, prometheus = TempoNativeMCP(), SplunkMCP(), PrometheusAPI()
    clients = {"tempo": MCPClient("https://t.test/mcp", transport=httpx.MockTransport(tempo)),
               "splunk": MCPClient("https://s.test/mcp", transport=httpx.MockTransport(splunk),
                                   reviewed_tools={"splunk_run_query"})}
    reader = _prometheus(prometheus)
    case = {"case_id": "live-m", "data_source": "live", "mcp_clients": clients, "prometheus_http": reader,
            "live_window": REPLAY, "live_backends": ["prometheus", "splunk", "tempo"], "incident_memory": use_memory}
    try:
        graph = build_investigation_graph(case, provider=OfflineProvider())
        state = graph.invoke({"case_id": "live-m", "observations": [], "tool_errors": [], "cost_inr": 0.0,
                              "started_at": 0.0, "retry_fired": False, "repair_fired": False})
    finally:
        for client in clients.values():
            client.close()
        reader.close()
    return [item for item in state["observations"]
            if item.kind == "knowledge" and item.payload.get("document_type") == "incident_memory"]


def test_live_investigation_retrieves_memory_only_when_asked(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.knowledge import memory

    monkeypatch.chdir(tmp_path)
    memory.add(memory.entry_from_run(_live_record(), service="checkoutservice", fault_type="cpu_saturation",
                                     incident="INC-005"))
    hits = _memory_run(True)
    assert hits and "INC-005" in hits[0].payload["text"], "the recurring incident finds its confirmed postmortem"
    assert not hits[0].payload["id"].startswith("mem-"), "the agent sees an opaque document id"
    assert _memory_run(False) == [], "memory is never read unless the investigation asks for it"


def test_memory_endpoints_confirm_list_and_forget(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from nidan.api import main

    monkeypatch.chdir(tmp_path)
    runs = tmp_path / "data" / "runs"
    runs.mkdir(parents=True)
    (runs / ("api-" + "a" * 32 + ".json")).write_text(json.dumps(_live_record()), encoding="utf-8")
    (runs / ("api-" + "b" * 32 + ".json")).write_text(json.dumps({"run_id": "api-" + "b" * 32}), encoding="utf-8")
    (runs / ("api-" + "f" * 32 + ".json")).write_text(json.dumps(_live_record("f" * 32, provider="offline")),
                                                      encoding="utf-8")
    body = {"investigation_id": "a" * 32, "service": "checkoutservice", "fault_type": "cpu_saturation"}
    with TestClient(main.create_app()) as client:
        assert client.get("/memory").json() == []
        assert client.post("/memory", json={**body, "investigation_id": "c" * 32}).status_code == 404
        assert client.post("/memory", json={**body, "investigation_id": "b" * 32}).status_code == 409, "not live"
        assert client.post("/memory", json={**body, "fault_type": "cpu"}).status_code == 422
        offline = client.post("/memory", json={**body, "investigation_id": "f" * 32})
        assert offline.status_code == 409 and "hosted model" in offline.json()["detail"], "offline runs refused"
        saved = client.post("/memory", json=body)
        assert saved.status_code == 201 and saved.json()["incident"] == "INC-076", "incident from the replay run"
        memory_id = saved.json()["memory_id"]
        listed = client.get("/memory").json()
        assert [item["memory_id"] for item in listed] == [memory_id] and listed[0]["retrievable"] is True
        assert client.delete("/memory/" + memory_id).json() == {"deleted": memory_id}
        assert client.delete("/memory/" + memory_id).status_code == 404


# ---------------------------------------------------------------- free-text incident reports (intake)

@pytest.mark.parametrize("text,applications,services,symptoms,minutes", [
    ("go and check cpu issue", ["online-boutique", "sock-shop", "train-ticket"], [], ["cpu"], 30),
    ("checkout is slow since last 10 min", ["online-boutique"], ["checkoutservice"], ["latency"], 10),
    ("the user says checkout is slow", ["online-boutique"], ["checkoutservice"], ["latency"], 30),
    ("errors in sock-shop for the last 2 hours", ["sock-shop"], [], ["errors"], 120),
    ("auth service is timing out", ["train-ticket"], ["ts-auth-service"], ["latency"], 30),
    ("NullPointerException in adservice", ["online-boutique"], ["adservice"], ["errors"], 30),
    ("there is an issue in sock-shop", ["sock-shop"], [], [], 30),
    ("an AWS outage is slowing our checkout", ["online-boutique"], ["checkoutservice"], ["latency", "errors"], 30),
    ("packet loss between services", ["online-boutique", "sock-shop", "train-ticket"], [], ["network"], 30),
])
def test_reports_are_understood(text, applications, services, symptoms, minutes) -> None:
    from nidan.api.intake import parse_report

    parsed = parse_report(text)
    assert parsed.accepted, parsed.message
    assert (parsed.applications, parsed.services, parsed.symptoms, parsed.minutes) == (
        applications, services, symptoms, minutes)


OUT = "out of context for Nidan and can't be processed. Please reach out to technical support"


@pytest.mark.parametrize("text,reason", [
    ("hi", "describe the incident"),
    ("x" * 600, "under 500 characters"),
    ("what is the weather today", OUT),
    ("write me a poem about clouds", OUT),
    ("Tell me about Microsoft outage", OUT),
    ("Pulwama incident", OUT),
    ("AWS outage", OUT),
    ("CrowdStrike incident", OUT),
    ("Kashmir attack news", OUT),
    ("my phone is slow", OUT),
    ("cpu usage of my laptop is high", OUT),
    ("tell me a joke about servers", OUT),
    ("there is an issue", "Please say what is wrong"),
    ("restart checkoutservice", "never changes a system"),
])
def test_reports_that_are_not_incidents_are_refused_kindly(text, reason) -> None:
    from nidan.api.intake import parse_report

    parsed = parse_report(text)
    assert not parsed.accepted and reason in parsed.message


def test_report_notes_explain_what_was_assumed() -> None:
    from nidan.api.intake import parse_report

    parsed = parse_report("please fix the cpu issue in the last 5 minutes")
    assert parsed.accepted and parsed.minutes == 10, "look-back is limited to 10-120 minutes"
    assert any("will not change anything" in note for note in parsed.notes)
    assert any("limited to 10 minutes" in note for note in parsed.notes)


def test_scan_finds_matching_signals_and_ranks_the_strongest_first() -> None:
    from types import SimpleNamespace

    from nidan.api.intake import Scanner, families_for, parse_report

    def anomaly(service: str, metric: str, z: float) -> object:
        return SimpleNamespace(service=service, payload={"metric": metric, "onset": "2026-11-26T13:34:15Z",
                                                         "z_score": z, "direction": "increase"})

    asked = []

    def detect(namespace, start, end, families):
        asked.append((namespace, families))
        return {"online-boutique": [anomaly("checkoutservice", "container_cpu_usage_seconds_total:rate", 25.7)],
                "sock-shop": [anomaly("carts", "cpu", 6.0)]}.get(namespace, [])

    spans = []
    scanner = Scanner(detect=detect, error_spans=lambda namespace, start, end: spans.append(namespace) or {},
                      replay_for=lambda namespace, start, end: "INC-076" if namespace == "online-boutique" else None)
    candidates = scanner.scan(parse_report("go and check cpu issue"))
    assert [c["namespace"] for c in candidates] == ["online-boutique", "sock-shop"], "train-ticket had nothing"
    assert candidates[0]["summary"] == "CPU on checkoutservice (z 25.7)" and candidates[0]["replay"] == "INC-076"
    assert {families for _ns, families in asked} == {families_for(["cpu"], live_metric_names())}
    assert set(families_for(["cpu"], live_metric_names())) == {"container_cpu_usage_seconds_total", "cpu"}
    assert spans == [], "failed spans are counted only for errors or an unspecific report"
    scanner.scan(parse_report("there is an issue in online-boutique, sock-shop and train-ticket"))
    assert sorted(spans) == ["online-boutique", "sock-shop", "train-ticket"]


def test_scan_reads_only_the_reported_symptoms_metric_families() -> None:
    server = PrometheusAPI()
    reader = _prometheus(server)
    tool = LiveTool("detect_anomalies", {}, case_id="scan", window=LiveWindow.from_replay(REPLAY), apm="tempo",
                    prometheus_http=reader, metrics=("container_cpu_usage_seconds_total", "cpu"))
    assert {item.service for item in tool()} == {"checkoutservice"}
    assert sorted(r.url.params["query"].split("{")[0] for r in server.requests) == [
        "container_cpu_usage_seconds_total", "cpu"]
    with pytest.raises(ValueError, match="not replayed"):
        LiveTool("detect_anomalies", {}, case_id="scan", metrics=("made_up_metric",))
    reader.close()


def test_failed_spans_are_counted_per_tempo_service() -> None:
    server = TempoNativeMCP()
    client = MCPClient("https://stack.grafana.net/tempo/api/mcp", transport=httpx.MockTransport(server))
    counts = LiveTool("query_metric", {"tempo": client}, case_id="scan", window=LiveWindow.from_replay(REPLAY),
                      apm="tempo").error_span_counts()
    assert counts == {"checkoutservice": 10, "frontendservice": 10, "paymentservice": 10}
    name, args = server.calls[-1]
    assert name == "traceql-metrics-instant" and "status = error" in args["query"]
    client.close()


def test_intake_and_recent_endpoints(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from nidan.api import main
    from nidan.api.intake import Scanner

    monkeypatch.chdir(tmp_path)
    endpoints = {name: f"https://{name}.test/mcp" for name in ("prometheus", "splunk", "tempo")}
    monkeypatch.setattr(main, "settings", Settings(_env_file=None, mcp_endpoints=endpoints))
    found = SimpleNamespace(service="checkoutservice", payload={
        "metric": "container_cpu_usage_seconds_total:rate", "onset": "2026-11-26T13:34:15Z", "z_score": 25.7,
        "direction": "increase"})
    monkeypatch.setattr(main, "_live_scanner", lambda: Scanner(
        detect=lambda ns, start, end, families: [found] if ns == "online-boutique" else [],
        error_spans=None, replay_for=lambda ns, start, end: None))
    started = []
    monkeypatch.setattr(main.Investigations, "start", lambda self, case: started.append(case) or {"ok": "yes"})
    with TestClient(main.create_app()) as client:
        refused = client.post("/intake", json={"text": "what is the weather today"}).json()
        assert refused["accepted"] is False and refused["candidates"] == []
        answer = client.post("/intake", json={"text": "go and check cpu issue"}).json()
        assert answer["accepted"] and [c["namespace"] for c in answer["candidates"]] == ["online-boutique"]
        assert answer["message"].startswith("Found 1 application(s) with CPU signals")
        assert [c["namespace"] for c in client.get("/live/recent").json()["candidates"]] == ["online-boutique"]
        assert client.post("/investigate/live", json={"namespace": "online-boutique", "minutes": 20, "provider":
                                                      "offline", "report": "go and check cpu issue"}).status_code == 202
        case = started[-1]
        span = (datetime.fromisoformat(case["live_window"]["window_end"])
                - datetime.fromisoformat(case["live_window"]["window_start"]))
        assert span.total_seconds() == 20 * 60 and case["report"] == "go and check cpu issue"
        assert client.post("/investigate/live", json={"namespace": "online-boutique", "minutes": 5}).status_code == 422
    disk = SimpleNamespace(service="checkoutservice", payload={
        "metric": "container_fs_writes_bytes_total:rate", "onset": "2026-11-28T10:45:53Z", "z_score": 6.1e14,
        "direction": "increase"})

    def detect(ns, start, end, families):  # INC-077: a disk fault, reported as an exception
        if ns == "train-ticket":
            raise ToolError("Prometheus returned HTTP 401")
        return [disk] if ns == "online-boutique" and (families is None or "container_fs_writes_bytes_total"
                                                       in families) else []

    monkeypatch.setattr(main, "_live_scanner", lambda: Scanner(detect=detect, error_spans=None,
                                                               replay_for=lambda ns, start, end: None))
    with TestClient(main.create_app()) as client:
        broken = client.post("/intake", json={"text": "an application exception in the last 2 hours"}).json()
        assert broken["candidates"] == [] and broken["problems"] == ["train-ticket: metrics: Prometheus returned "
                                                                     "HTTP 401"]
        assert broken["message"].startswith("Could not check every application"), "never 'nothing to investigate'"
        other = client.post("/intake", json={"text": "exception in online-boutique in the last 2 hours"}).json()
        assert other["candidates"] == [] and [c["namespace"] for c in other["other_signals"]] == ["online-boutique"]
        assert "Other signals were found (online-boutique: Disk I/O on checkoutservice (from a flat baseline))" \
            in other["message"], other["message"]
        assert "Nothing to investigate" not in other["message"]
    monkeypatch.setattr(main, "settings", Settings(_env_file=None))
    with TestClient(main.create_app()) as client:
        assert client.post("/intake", json={"text": "write me a poem"}).json()["accepted"] is False, "no stack needed"
        assert client.post("/intake", json={"text": "check the cpu issue"}).status_code == 503


# ---------------------------------------------------------------- vendor-call trail (logs and Langfuse)

def test_each_real_vendor_request_is_recorded_under_the_agent_tool_that_made_it() -> None:
    from nidan.access.registry import ToolRegistry

    splunk = SplunkMCP()
    client = MCPClient("https://splunk.test/mcp", transport=httpx.MockTransport(splunk),
                       reviewed_tools={"splunk_run_query"}, label="splunk")
    prometheus = PrometheusAPI()
    reader = _prometheus(prometheus)
    window = LiveWindow.from_replay(REPLAY)
    tools = [LiveTool("search_logs", {"splunk": client}, case_id="live", window=window),
             LiveTool("detect_anomalies", {}, case_id="live", window=window, apm="tempo", prometheus_http=reader,
                      metrics=("container_cpu_usage_seconds_total", "cpu"))]
    registry = ToolRegistry(tools, capture_tool_content=True)
    registry.call("search_logs", service_id="app:86a1b9:prod")
    registry.call("detect_anomalies")
    logs, metrics = registry.audit_log
    assert [(c["backend"], c["transport"], c["operation"]) for c in logs["vendor_calls"]] == [
        ("splunk", "mcp", "splunk_run_query")]
    assert logs["vendor_calls"][0]["request"]["query"] == build_spl("app:86a1b9:prod", window)
    assert "AdService.java" in logs["vendor_calls"][0]["response"] and logs["vendor_calls"][0]["success"]
    assert [(c["backend"], c["transport"]) for c in metrics["vendor_calls"]] == [("prometheus", "https")] * 2
    assert all(c["operation"] == "GET /api/v1/query_range" and c["response_bytes"] > 0
               for c in metrics["vendor_calls"])
    assert "read-token" not in json.dumps(registry.audit_log), "credentials never enter the trail"

    hidden = ToolRegistry([LiveTool("search_logs", {"splunk": client}, case_id="live", window=window)])
    hidden.call("search_logs", service_id="app:86a1b9:prod")
    call = hidden.audit_log[0]["vendor_calls"][0]
    assert call["operation"] == "splunk_run_query" and not {"request", "response"} & call.keys(), (
        "without live tool data capture only the call's shape is kept")
    client.close()
    reader.close()


def test_vendor_requests_become_child_spans_of_their_tool_in_the_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.agent import graph

    monkeypatch.setattr(graph, "langfuse_configured", lambda: True)
    recorder = graph.TraceRecorder("live-1", "0" * 32, {"incident": "INC-086"})
    recorder.stage("triage", 1, 2, failed=False, cost_inr=0.0, tokens=0, tool_calls=1, calls=[], tools=[{
        "tool": "search_logs", "success": True, "elapsed_ms": 5.0, "started_unix_ns": 10, "vendor_calls": [
            {"backend": "splunk", "transport": "mcp", "operation": "splunk_run_query", "success": True,
             "error": None, "elapsed_ms": 4.0, "started_unix_ns": 11, "response_bytes": 120,
             "request": {"query": "search index=main"}, "response": '{"rows": 1}'},
            {"backend": "splunk", "transport": "mcp", "operation": "splunk_run_query", "success": False,
             "error": "MCP tools/call failed with HTTP 502", "elapsed_ms": 1.0, "started_unix_ns": 16,
             "response_bytes": 0}]}])
    stage, tool, ok, failed = recorder.spans

    def attributes(span):
        return {item["key"]: next(iter(item["value"].values())) for item in span["attributes"]}

    assert tool["parentSpanId"] == stage["spanId"]
    assert attributes(tool)["langfuse.observation.metadata.backends"] == "splunk"
    assert ok["parentSpanId"] == failed["parentSpanId"] == tool["spanId"]
    assert ok["name"] == "splunk · splunk_run_query"
    assert attributes(ok)["langfuse.observation.input"] == '{"query": "search index=main"}'
    assert attributes(ok)["langfuse.observation.metadata.response_bytes"] == "120", "OTLP sends ints as strings"
    assert attributes(failed)["langfuse.observation.level"] == "WARNING"
    assert "langfuse.observation.input" not in attributes(failed)


def test_live_probes_read_the_splunk_ids_with_failure_lines_first_on_every_run() -> None:
    """INC-086: adservice logs under an opaque id; probing 3 of 10 ids by a hash of the random case id
    found its NullPointerException only on some runs."""
    from nidan.access.registry import ToolRegistry
    from nidan.agent.llm import OfflineProvider
    from nidan.agent.nodes import ReasoningNodes
    from nidan.models import Observation

    class Logs:
        name, description, read_only = "search_logs", "read logs", True

        def __init__(self) -> None:
            self.asked: list[str] = []

        def __call__(self, **kwargs: object) -> list[Observation]:
            self.asked.append(str(kwargs["service_id"]))
            return []

    def entity(app: str, signal: int, case: str) -> Observation:
        backend_id = f"app:{app}:prod"
        return Observation(observation_id=f"{hash((case, app)) & 0xFFFF:016x}", kind="entity", source="splunk",
                           service="unknown", summary="id",
                           payload={"backend_id": backend_id, "display_name": app, "signal_lines": signal})

    apps = {"cartservice": 0, "paymentservice": 0, "gl-519311": 0, "gl-592638": 234, "86a1b9": 3, "gl-affea4": 0}
    anomaly = Observation(observation_id="a1", kind="anomaly", source="prometheus", service="cartservice",
                          summary="cpu", payload={})
    picked = set()
    for case in ("live-1", "live-2", "live-3"):  # a different random case id each run
        logs = Logs()
        nodes = ReasoningNodes(OfflineProvider(), ToolRegistry([logs]), vendor_backends=("splunk",))
        nodes._collect_entity_evidence([anomaly, *(entity(app, signal, case) for app, signal in apps.items())])
        picked.add(tuple(logs.asked))
    assert picked == {("app:gl-592638:prod", "app:86a1b9:prod", "app:cartservice:prod")}, picked


def _stub_live_graph(monkeypatch: pytest.MonkeyPatch, tools: list, provider: object,
                     namespace: str = "online-boutique"):
    from nidan.access import live_tools
    from nidan.agent import graph

    seen = {}

    def build(case, knowledge_store=None):
        seen["knowledge"] = knowledge_store
        return tools

    monkeypatch.setattr(live_tools, "build_live_tools", build)
    case = {"case_id": "live-x", "data_source": "live", "live_backends": ["prometheus", "splunk", "tempo"],
            "live_window": {"run_id": None, "namespace": namespace, "window_start": "2026-11-27T10:04:43+00:00",
                            "window_end": "2026-11-27T10:34:43+00:00"}}
    compiled = graph.build_investigation_graph(case, provider=provider)
    return compiled, seen


class _StubTool:
    read_only = True
    description = "stub"

    def __init__(self, name: str, result=None, error: str | None = None) -> None:
        self.name, self.result, self.error = name, result or [], error

    def __call__(self, **kwargs):
        if self.error:
            raise ToolError(self.error)
        return list(self.result)


def test_an_empty_live_window_abstains_without_calling_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    class NoModel:
        name, family = "must-not-run", "test"

        def complete(self, system, user, *, cheap=False):
            raise AssertionError("the model must not be called for an empty window")

    tools = [_StubTool("detect_anomalies", error="Prometheus returned no raw samples for anomaly detection"),
             _StubTool("get_service_topology")]
    compiled, _ = _stub_live_graph(monkeypatch, tools, NoModel())
    stages = []
    for update in compiled.stream({"case_id": "live-x", "observations": [], "tool_errors": [], "cost_inr": 0.0,
                                   "started_at": time.perf_counter(), "retry_fired": False, "repair_fired": False},
                                  stream_mode="updates"):
        stages.extend(update)
        verdict = next(iter(update.values())).get("verdict")
    assert stages == ["triage", "topology", "no_telemetry", "finalize"]
    assert verdict.answer.startswith("No telemetry was found for online-boutique between 27 Nov 10:04 and 10:34 UTC")
    assert "no raw samples" in verdict.answer and "abstains" in verdict.answer and verdict.cost_inr == 0.0


def test_live_investigations_search_only_their_applications_runbooks(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.agent.llm import OfflineProvider
    from nidan.knowledge.store import application_services

    _, seen = _stub_live_graph(monkeypatch, [_StubTool("detect_anomalies")], OfflineProvider())
    services = {document.get("service") for document in seen["knowledge"].corpus()}
    assert services <= set(application_services("online-boutique")) | {None}
    assert "adservice" in services and not any(str(s).startswith("ts-") for s in services)
    assert application_services("not-an-app") is None


def test_replays_leave_the_page_after_6_hours_and_stay_investigable_for_7_days(tmp_path) -> None:
    from nidan.ingest import upload

    def entry(run_id: str, end: str, complete: bool = True) -> dict:
        return {**REPLAY, "run_id": run_id, "window_end": end, "complete": complete}

    now = datetime.fromisoformat("2026-11-27T12:00:00+00:00").timestamp()
    recent = entry("INC-079-20261127T1104", "2026-11-27T11:28:00+00:00")  # 32 min ago
    earlier = entry("INC-086-20261127T0300", "2026-11-27T03:28:00+00:00")  # 8.5 hours ago
    stale = entry("INC-076-20261119T1322", "2026-11-19T13:46:00+00:00")  # 8 days ago
    playing = entry("INC-082-20261119T0911", "2026-11-19T09:35:00+00:00", complete=False)
    _replays(tmp_path, [recent, earlier, stale, playing])
    live = tmp_path / "data" / "live"

    on_page = [e for e in (recent, earlier, stale) if not upload.replay_is_old(e, now, upload.REPLAY_SHOWN_S)]
    assert on_page == [recent], "the Ingestion page shows the last 6 hours only"
    assert upload.completed_replays(live, now_s=now) == [recent, earlier], "earlier windows stay investigable"
    assert upload.prune_replays(now, live, keep={playing["run_id"]}) == [stale["run_id"]]
    assert [e["run_id"] for e in json.loads((live / "replays.json").read_text())] == [
        recent["run_id"], earlier["run_id"], playing["run_id"]], "a replay still playing is never archived"
    assert json.loads((live / "replays-archive.json").read_text()) == [stale], "nothing is deleted"
    assert upload.prune_replays(now, live, keep={playing["run_id"]}) == [], "pruning twice is a no-op"
    assert upload.prune_replays(now, live) == [playing["run_id"]]


def test_a_live_stack_without_a_user_experience_backend_is_not_offered_get_user_impact() -> None:
    """INC-077: offered anyway, the model called get_user_impact with a service name and lost an investigate read."""
    from nidan.access.live_tools import TOOL_DESCRIPTIONS, build_live_tools

    stack = ["prometheus", "splunk", "tempo"]
    three = build_live_tools({"case_id": "live-x", "mcp_clients": {}, "live_backends": stack})
    assert {tool.name for tool in three} == set(TOOL_DESCRIPTIONS) - {"get_user_impact"}
    four = build_live_tools({"case_id": "live-y", "mcp_clients": {}})  # the four-vendor live path is unchanged
    assert {tool.name for tool in four} == set(TOOL_DESCRIPTIONS)


def test_replay_sends_page_cache_and_process_memory() -> None:
    """Disk writes fill the page cache, which memory usage also counts: these two tell a disk fault from a leak."""
    assert {"container_memory_cache", "container_memory_rss"} <= set(live_metric_names())
