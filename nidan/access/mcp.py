"""Constrain MCP HTTP traffic so vendor failures stay local to one read-only investigation."""

from __future__ import annotations

import json
import time
from collections.abc import Collection, Mapping
from typing import Any

import httpx

from nidan.access.registry import record_vendor_call
from nidan.config.settings import settings
from nidan.models import ToolError


class MCPClient:
    """Own one negotiated session; never retry a call whose remote outcome is unknown."""

    def __init__(
        self,
        endpoint: str,
        *,
        headers: Mapping[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
        reviewed_tools: Collection[str] = (),
        label: str | None = None,
    ) -> None:
        """reviewed_tools: names callable despite missing read-only annotations (settings.mcp_reviewed_tools).
        The caller must send them only arguments it generated and validated itself.
        label: the backend this server serves (splunk, tempo, ...), used in logs and traces."""
        url = httpx.URL(endpoint)
        if url.scheme not in {"http", "https"} or not url.host or url.userinfo:
            raise ValueError("MCP endpoint must be an HTTP URL without embedded credentials")
        self._client = httpx.Client(
            transport=transport,
            timeout=settings.mcp_timeout_s,
            follow_redirects=False,
            headers={**dict(headers or {}), "Accept": "application/json, text/event-stream"},
        )
        self._endpoint = endpoint
        self._session: str | None = None
        self._version: str | None = None
        self._sequence = 0
        self._tools: dict[str, dict[str, Any]] | None = None
        self._reviewed = frozenset(reviewed_tools)
        self.label = label or str(url.host)

    @property
    def protocol_version(self) -> str | None:
        """The version the server negotiated (None before initialize)."""
        return self._version

    def initialize(self) -> None:
        """Negotiate before discovery because some servers allocate state during initialization.

        MCP rule: the server answers with the requested version if it supports it, else with one it does
        support; the client continues only if it speaks that version too.
        """
        if self._version:
            return
        result = self._request(
            "initialize",
            {
                "protocolVersion": settings.mcp_protocol_version,
                "capabilities": {},
                "clientInfo": {"name": "nidan", "version": "1.0"},
            },
        )
        accepted = {settings.mcp_protocol_version, *settings.mcp_accepted_protocol_versions}
        if result.get("protocolVersion") not in accepted:
            raise ToolError("MCP server did not negotiate a protocol version this client supports")
        capabilities = result.get("capabilities")
        if not isinstance(capabilities, dict) or not isinstance(capabilities.get("tools"), dict):
            raise ToolError("MCP server does not advertise tools capability")
        self._version = str(result["protocolVersion"])
        try:
            self._request("notifications/initialized", {}, notification=True)
        except ToolError:
            self._version = None
            raise

    def list_tools(self) -> list[dict[str, Any]]:
        """Read every discovery page so resolution errors name the actual available surface."""
        self.initialize()
        if self._tools is not None:
            return list(self._tools.values())
        tools: dict[str, dict[str, Any]] = {}
        cursor = None
        seen: set[str] = set()
        for _ in range(100):
            result = self._request("tools/list", {"cursor": cursor} if cursor else {})
            page = result.get("tools")
            if not isinstance(page, list):
                raise ToolError("MCP tools/list returned malformed tools")
            for tool in page:
                if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
                    raise ToolError("MCP discovery returned malformed tool metadata")
                if tool["name"] in tools:
                    raise ToolError("MCP discovery returned duplicate tool names")
                tools[tool["name"]] = tool
            cursor = result.get("nextCursor")
            if cursor is None:
                self._tools = tools
                return list(tools.values())
            if not isinstance(cursor, str) or not cursor or cursor in seen:
                raise ToolError("MCP discovery returned an invalid or repeated cursor")
            seen.add(cursor)
        raise ToolError("MCP discovery exceeded the page limit")

    def call_tool(self, name: str, arguments: Mapping[str, object]) -> dict[str, Any]:
        """Refuse unadvertised or mutating operations before sending any tools/call request."""
        tools = {tool["name"]: tool for tool in self.list_tools()}
        if name not in tools:
            raise ToolError(f"MCP tool {name} unavailable; exposed tools: {', '.join(sorted(tools))}")
        annotations = tools[name].get("annotations", {})
        if name not in self._reviewed:
            if not isinstance(annotations, dict) or annotations.get("readOnlyHint") is not True:
                raise ToolError(f"MCP tool {name} is not explicitly read-only")
            if annotations.get("destructiveHint") is True:
                raise ToolError(f"MCP tool {name} is not explicitly read-only")
        schema = tools[name].get("inputSchema", {})
        if not isinstance(schema, dict):
            raise ToolError(f"MCP tool {name} has a malformed argument schema")
        required = schema.get("required", [])
        if not isinstance(required, list) or any(not isinstance(key, str) for key in required):
            raise ToolError(f"MCP tool {name} has malformed required arguments")
        if any(key not in arguments for key in required):
            raise ToolError(f"MCP tool {name} arguments do not satisfy the discovered required fields")
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            raise ToolError(f"MCP tool {name} has malformed argument properties")
        if schema.get("additionalProperties") is False and set(arguments) - set(properties):
            raise ToolError(f"MCP tool {name} received arguments outside its discovered schema")
        started_ns, started = time.time_ns(), time.perf_counter()
        result: dict[str, Any] | None = None
        error: str | None = None
        try:
            result = self._request("tools/call", {"name": name, "arguments": dict(arguments)})
            if result.get("isError"):
                error = f"MCP tool {name} reported an execution error"
                raise ToolError(error)
            return result
        except ToolError as exc:
            error = str(exc)
            raise
        finally:
            record_vendor_call(self.label, "mcp", name, arguments, started_unix_ns=started_ns,
                               elapsed_ms=(time.perf_counter() - started) * 1000.0, response=result, error=error)

    def close(self) -> None:
        """Release local connections without issuing any monitored-system operation."""
        self._client.close()

    def _request(
        self,
        method: str,
        params: Mapping[str, object],
        *,
        notification: bool = False,
    ) -> dict[str, Any]:
        self._sequence += 1
        request_id = self._sequence
        payload: dict[str, object] = {"jsonrpc": "2.0", "method": method, "params": dict(params)}
        if not notification:
            payload["id"] = request_id
        headers = {}
        if self._session:
            headers["Mcp-Session-Id"] = self._session
        if self._version:
            headers["MCP-Protocol-Version"] = self._version
        try:
            with self._client.stream("POST", self._endpoint, json=payload, headers=headers) as response:
                if response.status_code >= 300:
                    raise ToolError(f"MCP {method} failed with HTTP {response.status_code}")
                if notification:
                    return {}
                if method == "initialize":
                    self._session = response.headers.get("mcp-session-id")
                media = response.headers.get("content-type", "").split(";", 1)[0].strip()
                size = 0
                if media == "text/event-stream":
                    data: list[str] = []
                    for line in response.iter_lines():
                        size += len(line.encode("utf-8"))
                        self._check_size(size)
                        if line.startswith("data:"):
                            data.append(line[5:].lstrip(" "))
                        elif not line and data:
                            message = json.loads("\n".join(data))
                            data = []
                            if isinstance(message, dict) and message.get("id") == request_id:
                                return self._result(message, request_id)
                    raise ToolError("MCP event stream ended without a matching response")
                if media != "application/json":
                    raise ToolError("MCP response must be JSON or SSE")
                chunks = []
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    self._check_size(size)
                    chunks.append(chunk)
                return self._result(json.loads(b"".join(chunks)), request_id)
        except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ToolError(f"MCP {method} failed ({type(exc).__name__})") from exc

    @staticmethod
    def _check_size(size: int) -> None:
        if size > settings.mcp_max_response_bytes:
            raise ToolError("MCP response exceeded the configured byte limit")

    @staticmethod
    def _result(message: object, request_id: int) -> dict[str, Any]:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or message.get("id") != request_id:
            raise ToolError("MCP returned a malformed or mismatched JSON-RPC response")
        if "error" in message:
            raise ToolError("MCP server returned a JSON-RPC error")
        result = message.get("result")
        if not isinstance(result, dict):
            raise ToolError("MCP returned no result object")
        return result
