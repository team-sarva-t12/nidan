"""Prove live protocol and query boundaries without keys, network or vendor installations."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from nidan.access.live_tools import (
    LiveTool,
    _records,
    build_dql,
    build_promql,
    build_spl,
    validate_dql,
    validate_promql,
    validate_spl,
)
from nidan.access.mcp import MCPClient
from nidan.config.settings import Settings
from nidan.models import ToolError


class FakeServer:
    """Expose controlled protocol replies so tests can assert which requests actually crossed HTTP."""

    def __init__(self, *, sse: bool = False, read_only: bool = True) -> None:
        self.requests: list[tuple[dict, dict]] = []
        self.sse = sse
        self.read_only = read_only
        self.result: dict = {"structuredContent": {"records": []}}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append((body, dict(request.headers)))
        method = body["method"]
        if "id" not in body:
            return httpx.Response(202)
        if method == "initialize":
            result = {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}}
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": "search",
                        "annotations": {"readOnlyHint": self.read_only},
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
    monkeypatch.setattr(tool, "_read", lambda backend, operation, arguments: records)
    with pytest.raises(ToolError, match="outside the requested identifier"):
        tool(**arguments)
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

