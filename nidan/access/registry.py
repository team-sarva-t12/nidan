"""Enforce read-only tool governance, budgets, and an auditable call trail."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping
from contextvars import ContextVar
from typing import Protocol

import structlog

from nidan.config.settings import settings
from nidan.models import Observation, ToolError

_TOOL_NAMES = frozenset(
    {
        "detect_anomalies",
        "get_service_topology",
        "list_entities",
        "get_entity_details",
        "search_logs",
        "query_metric",
        "get_user_impact",
        "search_knowledge",
    }
)
_CURATED_TOOLS = frozenset(_TOOL_NAMES - {"list_entities", "get_entity_details"})
_LOG = structlog.get_logger(__name__)
# Vendor requests made inside the agent tool call now running on this thread (None outside one).
_VENDOR_CALLS: ContextVar[list[dict[str, object]] | None] = ContextVar("nidan_vendor_calls", default=None)
_RESPONSE_EXCERPT_CHARS = 4000


def record_vendor_call(
    backend: str,
    transport: str,
    operation: str,
    request: Mapping[str, object],
    *,
    started_unix_ns: int,
    elapsed_ms: float,
    response: object = None,
    error: str | None = None,
) -> None:
    """Log one request Nidan sent to a monitoring vendor and attach it to the agent tool call in progress.

    Called by the transports themselves (MCPClient.call_tool and the Prometheus HTTPS reader), so every real
    Splunk, Prometheus or Tempo request is visible: in the server log always, and in the Langfuse trace as a
    child of the agent tool that made it. Requests are Nidan-built queries and never carry credentials
    (those travel in headers); the response is kept only as a bounded excerpt.
    """
    text = "" if response is None else json.dumps(response, default=str)
    entry: dict[str, object] = {
        "backend": backend,
        "transport": transport,
        "operation": operation,
        "success": error is None,
        "error": error,
        "elapsed_ms": elapsed_ms,
        "started_unix_ns": started_unix_ns,
        "response_bytes": len(text.encode("utf-8")),
        "request": dict(request),
        "response": text[:_RESPONSE_EXCERPT_CHARS] + (f"... [+{len(text) - _RESPONSE_EXCERPT_CHARS} chars]"
                                                     if len(text) > _RESPONSE_EXCERPT_CHARS else ""),
    }
    _LOG.info(
        "vendor_call",
        backend=backend,
        transport=transport,
        operation=operation,
        success=error is None,
        elapsed_ms=round(elapsed_ms, 1),
        response_bytes=entry["response_bytes"],
        error=error,
    )
    calls = _VENDOR_CALLS.get()
    if calls is not None:
        calls.append(entry)


class Tool(Protocol):
    """Describe the shared read-only interface used by fixture and live backends."""

    name: str
    description: str
    read_only: bool

    def __call__(self, **kwargs: object) -> list[Observation]: ...


class ToolRegistry:
    """Keep tool governance outside the reasoning graph so every backend is constrained equally."""

    def __init__(
        self,
        tools: Iterable[Tool] = (),
        *,
        max_tool_calls: int | None = None,
        tool_surface: str | None = None,
        capture_tool_content: bool = False,
    ) -> None:
        self.max_tool_calls = max_tool_calls if max_tool_calls is not None else settings.max_tool_calls
        self.tool_surface = tool_surface or settings.tool_surface
        self.capture_tool_content = capture_tool_content
        if self.max_tool_calls <= 0:
            raise ValueError("max_tool_calls must be positive")
        if self.tool_surface not in {"curated", "full"}:
            raise ValueError("tool_surface must be curated or full")
        self._tools: dict[str, Tool] = {}
        self.audit_log: list[dict[str, object]] = []
        self.call_count = 0
        self._node: str | None = None
        self._node_counts: dict[str, int] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        """Reject unsafe or unknown tools before the agent can discover them.

        read_only must be exactly True. A truthy stand-in such as the string "no" or a
        non-empty object would otherwise pass a plain truthiness check.
        """
        if tool.name not in _TOOL_NAMES:
            raise ValueError(f"unsupported tool name: {tool.name}")
        if getattr(tool, "read_only", None) is not True:
            raise ValueError(f"tool {tool.name} must be read-only")
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    @property
    def stage(self) -> str | None:
        """Name the investigation stage currently charged for tool calls, if any."""
        return self._node

    def set_stage(self, stage: str | None) -> None:
        """Charge subsequent calls to one stage's quota; None stops per-stage charging.

        The graph sets this around each node. A public method keeps that coupling explicit,
        so the registry's internal counters can change without breaking the agent layer.
        """
        self._node = stage

    def stage_calls(self, stage: str) -> int:
        """Return the cumulative calls charged to a stage, including failed attempts and retries."""
        return self._node_counts.get(stage, 0)

    def specs(self) -> list[dict[str, str]]:
        """Expose only the configured tool surface because it is an experimental variable."""
        allowed = _CURATED_TOOLS if self.tool_surface == "curated" else _TOOL_NAMES
        return [
            {"name": name, "description": tool.description}
            for name, tool in sorted(self._tools.items())
            if name in allowed
        ]

    def call(self, name: str, **kwargs: object) -> list[Observation]:
        """Record each read attempt and convert backend bugs into investigation-local failures."""
        started = time.perf_counter()
        if name not in self._tools:
            self._record(name, started, False, "unknown or unavailable tool", arguments=kwargs)
            raise ToolError(f"unknown or unavailable tool: {name}")
        if self.call_count >= self.max_tool_calls:
            self._record(name, started, False, f"tool call budget exhausted ({self.max_tool_calls})", arguments=kwargs)
            raise ToolError(f"tool call budget exhausted ({self.max_tool_calls})")
        if self._node is not None:
            limit = settings.node_tool_limits.get(self._node, 0)
            if self._node_counts.get(self._node, 0) >= limit:
                self._record(
                    name,
                    started,
                    False,
                    f"node tool budget exhausted ({self._node}: {limit})",
                    arguments=kwargs,
                )
                raise ToolError(f"node tool budget exhausted ({self._node}: {limit})")
            self._node_counts[self._node] = self._node_counts.get(self._node, 0) + 1
        self.call_count += 1
        vendor_calls: list[dict[str, object]] = []
        token = _VENDOR_CALLS.set(vendor_calls)
        try:
            observations = self._tools[name](**kwargs)
            if not isinstance(observations, list) or any(not isinstance(item, Observation) for item in observations):
                raise TypeError("tools must return list[Observation]")
        except ToolError as exc:
            self._record(name, started, False, str(exc), arguments=kwargs, vendor_calls=vendor_calls)
            raise
        except Exception as exc:
            _LOG.exception("tool execution failed", tool=name, error_type=type(exc).__name__)
            self._record(name, started, False, "tool execution failed", arguments=kwargs, vendor_calls=vendor_calls)
            raise ToolError(f"tool execution failed: {name}") from exc
        finally:
            _VENDOR_CALLS.reset(token)
        self._record(name, started, True, None, arguments=kwargs, result=observations, vendor_calls=vendor_calls)
        return observations

    def _record(
        self,
        name: str,
        started: float,
        success: bool,
        error: str | None,
        *,
        arguments: dict[str, object] | None = None,
        result: list[Observation] | None = None,
        vendor_calls: list[dict[str, object]] | None = None,
    ) -> None:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        # Wall-clock start, so a trace viewer can place the call on the investigation's timeline.
        started_unix_ns = time.time_ns() - int(elapsed_ms * 1_000_000)
        record: dict[str, object] = {
            "tool": name,
            "success": success,
            "elapsed_ms": elapsed_ms,
            "error": error,
            "stage": self._node,
            "started_unix_ns": started_unix_ns,
        }
        if self.capture_tool_content:
            if arguments is not None:
                record["input"] = dict(arguments)
            if result is not None:
                record["output"] = [item.model_dump(mode="json") for item in result]
        if vendor_calls:
            # Which vendor requests this tool made, how long each took and how much came back, always;
            # the query sent and a response excerpt only when tool content may be captured.
            hidden = set() if self.capture_tool_content else {"request", "response"}
            record["vendor_calls"] = [{k: v for k, v in call.items() if k not in hidden} for call in vendor_calls]
        self.audit_log.append(record)
        _LOG.info("tool_call", tool=name, stage=self._node, success=success, elapsed_ms=round(elapsed_ms, 1),
                  vendor_calls=len(vendor_calls or []), error=error)
