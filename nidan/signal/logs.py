"""Normalize log noise without erasing stack evidence or deterministic fault signatures."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

_NUMBER = re.compile(r"(?<![A-Za-z_])\b\d+(?:\.\d+)?\b")
_IDENTIFIER = re.compile(r"\b(?:request_id|trace_id|span_id)=[A-Za-z0-9_-]+", re.IGNORECASE)
_FAULT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("connection_pool", re.compile(r"pool.*(?:exhaust|timeout)|acquiretimeout", re.IGNORECASE)),
    ("cpu_saturation", re.compile(r"cpu.*(?:saturat|throttl)|workerloop", re.IGNORECASE)),
    ("memory_leak", re.compile(r"memory.*(?:growth|leak|budget)|allocator", re.IGNORECASE)),
    ("code_exception", re.compile(r"(?:exception|traceback|keyerror|typeerror|nil pointer)", re.IGNORECASE)),
)
_UPSTREAM = re.compile(r"\b(?:upstream|dependency|callee|target_service)=([A-Za-z0-9_.:-]+)", re.IGNORECASE)
_SOURCE_FRAME = re.compile(r"(?:[A-Za-z]:)?[\w./\\-]+\.(?:py|go|java|js|ts|rb):\d+")
_PYTHON_FRAME = re.compile(r'File "([^"\n]+)", line (\d+)')


def _template_message(message: str) -> str:
    templated = _IDENTIFIER.sub("request_id=<ID>", message)
    return _NUMBER.sub("<NUM>", templated)


def classify_severity(record: Mapping[str, object]) -> str:
    """Normalize vendor severity labels so downstream comparisons are reproducible."""
    raw = str(record.get("level") or record.get("severity") or "INFO").upper()
    if raw in {"FATAL", "CRITICAL", "ERROR", "ERR"}:
        return "error"
    if raw in {"WARN", "WARNING"}:
        return "warn"
    if raw in {"DEBUG", "TRACE"}:
        return "debug"
    return "info"


def classify_fault_signature(message: str) -> str | None:
    """Map known deterministic patterns to fault classes without model inference."""
    for fault, pattern in _FAULT_PATTERNS:
        if pattern.search(message):
            return fault
    return None


def extract_upstream_target(message: str) -> str | None:
    """Extract an explicit dependency target while avoiding guesses from generic latency."""
    match = _UPSTREAM.search(message)
    return match.group(1) if match else None


def template_logs(records: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    """Collapse volatile values while preserving source frames used for code localization."""
    output: list[dict[str, object]] = []
    for record in records:
        message = str(record.get("message", ""))
        frame = str(record.get("stack_frame") or "")
        if not frame:
            source_match = _SOURCE_FRAME.search(message)
            python_match = _PYTHON_FRAME.search(message)
            frame = (
                source_match.group()
                if source_match
                else (f"{python_match[1]}:{python_match[2]}" if python_match else "")
            )
        output.append(
            {
                "timestamp": record.get("timestamp"),
                "service": str(record.get("service", "")),
                "severity": classify_severity(record),
                "template": _template_message(message),
                "stack_frame": frame,
                "fault_signature": classify_fault_signature(message),
                "upstream_target": extract_upstream_target(message),
            }
        )
    return output
