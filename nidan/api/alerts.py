"""Normalize vendor webhooks and reserve deduplication keys before starting investigations."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Mapping


def normalize_alerts(payload: Mapping[str, object]) -> list[dict[str, str]]:
    """Keep external identity explicit and reject ambiguous payloads rather than guess a case."""
    if isinstance(payload.get("alerts"), list):
        raw = [("alertmanager", row) for row in payload["alerts"]]
    elif "ProblemID" in payload or "problemId" in payload:
        raw = [("dynatrace", payload)]
    elif "search_name" in payload and isinstance(payload.get("result"), Mapping):
        raw = [("splunk", payload)]
    else:
        raise ValueError("Expected Alertmanager alerts, a Splunk search result, or a Dynatrace problem")
    alerts = []
    for source, row in raw:
        if not isinstance(row, Mapping):
            raise TypeError("Every alert must be an object")
        if str(row.get("status", row.get("State", "firing"))).lower() in {"resolved", "closed"}:
            continue
        labels = row.get("labels", {}) if source == "alertmanager" else row.get("result", row)
        if not isinstance(labels, Mapping):
            raise TypeError("Alert labels must be an object")
        external_id = row.get("fingerprint") or row.get("ProblemID") or row.get("problemId")
        identity = external_id or {"labels": dict(labels), "search_name": row.get("search_name")}
        serialized = json.dumps({"source": source, "identity": identity}, sort_keys=True, default=str)
        alerts.append(
            {
                "source": source,
                "dedup_key": hashlib.sha256(serialized.encode()).hexdigest(),
                "case_id": str(labels.get("nidan_case_id", "")),
                "service": str(labels.get("service", labels.get("Service", ""))),
            }
        )
    return alerts


class AlertDeduplicator:
    """Reserve atomically so simultaneous webhook deliveries cannot launch duplicate agents."""

    def __init__(self, ttl_seconds: float, *, max_entries: int = 4096) -> None:
        if ttl_seconds <= 0 or max_entries < 1:
            raise ValueError("Deduplication TTL and capacity must be positive")
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._entries: dict[str, tuple[float, str]] = {}
        self._lock = threading.Lock()

    def reserve(self, key: str, investigation_id: str) -> tuple[bool, str]:
        with self._lock:
            now = time.monotonic()
            self._entries = {name: value for name, value in self._entries.items() if value[0] > now}
            if key in self._entries:
                return False, self._entries[key][1]
            if len(self._entries) >= self.max_entries:
                raise ValueError("Alert deduplication capacity reached; retry after expiry")
            self._entries[key] = (now + self.ttl_seconds, investigation_id)
            return True, investigation_id

    def release(self, key: str) -> None:
        """Release failed starts so delivery can be retried after capacity or backend recovery."""
        with self._lock:
            self._entries.pop(key, None)
