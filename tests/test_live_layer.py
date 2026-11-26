"""Prove live protocol and query boundaries without keys, network or vendor installations."""

from __future__ import annotations

import json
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
            if arguments["query"].startswith("| tstats"):
                rows = [{"service_id": "app:cartservice:prod", "count": "17778"},
                        {"service_id": "app:86a1b9:prod", "count": "20"}]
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
                      f"earliest={EARLIEST} latest={LATEST} | head 1000 | fields _time _raw service_id level")
    assert listing == (f'| tstats count where index="main" namespace="online-boutique" '
                       f"earliest={EARLIEST} latest={LATEST} by service_id")
    validate_spl(search)
    validate_spl(listing)
    for tampered in (
        search.replace(f"earliest={EARLIEST}", "earliest=-30m"),  # relative start, absolute end
        search.replace(f"earliest={EARLIEST}", "earliest=1795600000"),  # longer than 6 hours
        search + " | delete",
        search.replace("| fields _time _raw service_id level", "| outputlookup stolen"),
        listing + " | collect index=main",
        listing.replace("tstats count", "tstats sum(x)"),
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
    assert [(item.payload["backend_id"], item.payload["display_name"]) for item in entities] == [
        ("app:cartservice:prod", "cartservice"), ("app:86a1b9:prod", "86a1b9")]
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
    name, args = server.calls[0]
    assert name == "query_prometheus" and args == {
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
            matrix = GrafanaMCP.reply("query_prometheus", {})["data"]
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
    assert anomalies[0].query.startswith('container_cpu_usage_seconds_total{namespace="online-boutique"} from')
    entities = LiveTool("list_entities", {}, case_id="live", window=window, prometheus_http=reader)(
        backend="prometheus")
    assert [(item.payload["backend_id"], item.service) for item in entities] == [
        ("k8s_container:checkoutservice", "checkoutservice"), ("k8s_container:frontend", "frontend")]
    first, second = server.requests
    assert first.method == second.method == "GET"
    assert first.url.path == "/api/prom/api/v1/query_range" and dict(first.url.params) == {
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
        _prometheus(PrometheusAPI()).query_range("x", "a", "b", 15)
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
    rows = tool._read("prometheus", "query", {"query": "x"}, {"query_prometheus": {"datasourceUid": "u",
                                                                                     "expr": "x", "endTime": "e"}})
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

    monkeypatch.chdir(tmp_path)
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

