"""Incident memory: postmortems of past live investigations whose root cause a person confirmed.

After a live investigation, the operator confirms (or corrects) the root cause on the web page; only then is a
short postmortem stored: the confirmed service and fault, the symptoms Nidan observed, log signatures, and the
remediation proposed then. Later live investigations that ask for memory retrieve these postmortems beside the
runbooks, so a recurring fault (the same service and fault again) finds its earlier, confirmed investigation.

- Confirmed only: a wrong answer in memory would steer later investigations (the anchoring risk the decoy
  experiments measure), so nothing is stored automatically.
- Live only, on request: fixture and benchmark runs never read memory, so evaluation results stay independent.
- Hosted model only: an offline (rule-based) run cannot be remembered, and an entry from one (made before this
  rule) is never retrieved, so memory holds only diagnoses the hosted model reasoned out and a person confirmed.
- Local: data/memory/ is git-ignored (entries name incidents' root causes).
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nidan.knowledge.store import fault_action_class

MEMORY_FILE = Path("data/memory/incidents.json")
RUNS_DIR = Path("data/runs")
FAULT_CLASSES = ("cpu_saturation", "memory_leak", "disk_pressure", "network_delay", "packet_loss",
                 "code_exception", "connection_pool", "socket_failure", "unknown")
_LOCK = threading.Lock()


def hosted_provider(provider: object) -> bool:
    """True for a run reasoned by a hosted model; False for the offline rules or an unknown provider."""
    return isinstance(provider, str) and provider not in {"", "offline"}


def entry_provider(entry: Mapping[str, Any], runs: Path) -> object:
    """The provider stored with the entry, else (entries made before it was stored) its run record's."""
    if "provider" in entry:
        return entry["provider"]
    record = runs / f"{entry.get('run_id', '')}.json"
    try:
        return json.loads(record.read_text(encoding="utf-8")).get("provider")
    except (OSError, ValueError):
        return None


def load(path: Path = MEMORY_FILE) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def _save(entries: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(entries, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _observations(record: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [item for event in record.get("events", []) if isinstance(event, Mapping)
            for item in (event.get("update") or {}).get("observations", []) if isinstance(item, Mapping)]


def entry_from_run(record: Mapping[str, Any], *, service: str, fault_type: str, note: str = "",
                   incident: str | None = None) -> dict[str, Any]:
    """Build one postmortem from a saved live run record and the root cause the operator confirmed."""
    if fault_type not in FAULT_CLASSES:
        raise ValueError(f"unknown fault class {fault_type!r}")
    observations = _observations(record)
    anomalies = sorted(
        (item for item in observations if item.get("kind") == "anomaly" and item.get("service") == service),
        key=lambda item: -abs(float((item.get("payload") or {}).get("z_score", 0.0))))
    symptoms = [f"{service} {item['payload'].get('metric')} {item['payload'].get('direction')}"
                f" (z={float(item['payload'].get('z_score', 0.0)):.1f})" for item in anomalies[:5]]
    signatures: Counter[str] = Counter()
    errors: Counter[str] = Counter()
    for item in observations:
        if item.get("kind") != "logs":
            continue
        for row in (item.get("payload") or {}).get("records", []):
            if isinstance(row, Mapping) and row.get("fault_signature"):
                signatures[str(row["fault_signature"])] += 1
            if isinstance(row, Mapping) and row.get("severity") == "error" and row.get("template"):
                errors[str(row["template"])[:160]] += 1
    window = record.get("live_window") or {}
    remediation = (record.get("verdict") or {}).get("remediation") or {}
    action_class = str(remediation.get("action_class") or fault_action_class(fault_type))
    fault_words = fault_type.replace("_", " ")
    when = str(window.get("window_start") or datetime.now(UTC).isoformat())[:10]
    text = (
        f"Confirmed past incident {incident or '(no incident number)'} in {window.get('namespace', 'unknown')} on "
        f"{when}: root cause {service} {fault_words} ({fault_type}). "
        f"Symptoms observed: {'; '.join(symptoms) or 'no metric anomaly on this service'}. "
        f"Log signatures: {', '.join(signatures) or 'none'}. "
        f"Error logs: {' | '.join(template for template, _ in errors.most_common(3)) or 'none'}. "
        f"Remediation proposed: {action_class}: {remediation.get('description', 'none')}."
        + (f" Operator note: {note.strip()}" if note.strip() else "")
    )
    run_id = str(record.get("run_id", ""))
    return {
        "memory_id": "mem-" + hashlib.sha256(f"{run_id}/{service}/{fault_type}".encode()).hexdigest()[:12],
        "created": datetime.now(UTC).isoformat(timespec="seconds"), "incident": incident,
        "provider": record.get("provider"),
        "namespace": window.get("namespace"), "window_start": window.get("window_start"),
        "window_end": window.get("window_end"), "run_id": run_id, "service": service, "fault_type": fault_type,
        "action_class": action_class, "symptoms": symptoms, "signatures": list(signatures),
        "note": note.strip(), "text": text,
    }


def add(entry: Mapping[str, Any], path: Path = MEMORY_FILE) -> dict[str, Any]:
    """Store (or replace, for the same run, service and fault) one confirmed postmortem."""
    with _LOCK:
        entries = [item for item in load(path) if item["memory_id"] != entry["memory_id"]]
        entries.append(dict(entry))
        _save(entries, path)
    return dict(entry)


def delete(memory_id: str, path: Path = MEMORY_FILE) -> bool:
    with _LOCK:
        entries = load(path)
        kept = [item for item in entries if item["memory_id"] != memory_id]
        if len(kept) == len(entries):
            return False
        _save(kept, path)
    return True


def documents(path: Path = MEMORY_FILE, entries: Sequence[Mapping[str, Any]] | None = None,
              runs: Path = RUNS_DIR) -> list[dict[str, Any]]:
    """Memory entries as knowledge documents, searched with the runbooks (document_type 'incident_memory').

    Unscoped (service None), like a postmortem library: an entry competes in every service's search on how
    well its text (service, fault, metrics, log signatures) matches the symptoms, so a recurring incident is
    found even when its service is not among the first retrieval candidates. The text names the service.
    Entries from offline runs (or whose run cannot be traced to a hosted model) are left out.
    """
    return [
        {"id": item["memory_id"], "service": None, "fault_type": item["fault_type"],
         "action_class": item["action_class"], "source": "incident_memory", "is_decoy": False,
         "document_type": "incident_memory", "text": item["text"]}
        for item in (load(path) if entries is None else entries)
        if hosted_provider(entry_provider(item, runs))
    ]
