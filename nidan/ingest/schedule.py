"""Incident catalog and replay timing: where each case's data lands in time when it is replayed.

Grafana Cloud's Prometheus accepts samples at most 2 hours old (measured: 115 min accepted, 125 min
rejected) and Tempo indexes traces by arrival time, so RCAEval's history (2023-05 to 2024-11) cannot be
bulk-loaded into the past. Instead, one incident at a time is REPLAYED: its recording is played into all
three tools as if it were happening now.

Each replay moves the case by ONE time shift: shift = replay start - original start. The same shift is
applied to every timestamp in every file (metrics, logs, traces, the fault-injection time), so the three
tools agree to the nanosecond and the order and spacing of events inside the incident are unchanged.

The catalog fixes incident numbers (INC-001..INC-087, original chronological order) and each service's
Splunk id, so replays of the same incident always look the same. The private files (catalog.json,
runs/*.json) hold benchmark truth (the case folder names the root cause and fault) and live in the
git-ignored data/live/ folder; agents only ever see incidents.json and replays.json.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nidan.access.entities import EntityRegistry
from nidan.config.settings import settings
from nidan.data.rcaeval import _canonical_service, _split_metric_column, case_labels, rcaeval_inventory

LIVE_DIR = Path("data/live")
CATALOG_FILE = LIVE_DIR / "catalog.json"
INCIDENTS_FILE = LIVE_DIR / "incidents.json"
NS_PER_S = 1_000_000_000
MINUTE_NS = 60 * NS_PER_S
# Two replays of one application must be this far apart, more than Prometheus' 5-minute lookback, so
# no query or rate() blends two incidents.
GAP_NS = 6 * MINUTE_NS
# RCAEval system code -> the namespace label the live tools use for that application.
NAMESPACES = {"OB": "online-boutique", "SS": "sock-shop", "TT": "train-ticket"}
# Pod-name suffix (e.g. checkoutservice-5f8d7c9b6-x2x4k) stripped to the service, as the offline loader does.
POD_SUFFIX = re.compile(r"-[a-f0-9]{6,10}-[a-z0-9]{5}$")


@dataclass(frozen=True)
class CaseSlot:
    """One case placed in time. Every *_ns value is integer nanoseconds since epoch; shift_ns is 0 in the
    catalog (original times) and replay start - original start once a replay is planned."""

    incident: str
    case_id: str
    directory: str
    namespace: str
    original_start_ns: int
    original_end_ns: int
    shift_ns: int
    slot_start_ns: int
    slot_end_ns: int
    fault_start_ns: int | None
    has_logs: bool
    has_traces: bool
    root_service: str
    fault_type: str

    def shifted(self, original_ns: int) -> int:
        return original_ns + self.shift_ns

    @property
    def path(self) -> Path:
        return Path(self.directory)

    @property
    def signals(self) -> list[str]:
        return ["metrics"] + (["logs"] if self.has_logs else []) + (["traces"] if self.has_traces else [])


@dataclass(frozen=True)
class Catalog:
    cases: tuple[CaseSlot, ...]
    splunk_ids: dict[str, dict[str, str]]

    def case(self, key: str) -> CaseSlot:
        for slot in self.cases:
            if key in (slot.case_id, slot.incident):
                return slot
        raise KeyError(f"no incident or case called {key}; see data/live/incidents.json")


def namespace_of(case_id: str) -> str:
    """'RE2-OB_checkoutservice_cpu_1' -> 'online-boutique'."""
    code = case_id.split("_", 1)[0].split("-")[-1]
    if code not in NAMESPACES:
        raise ValueError(f"unknown RCAEval system in case id: {case_id}")
    return NAMESPACES[code]


def metrics_file(directory: Path) -> Path:
    for name in ("metrics.csv", "data.csv"):
        if (directory / name).is_file():
            return directory / name
    raise FileNotFoundError(f"no metrics.csv or data.csv in {directory}")


def seconds_to_ns(values: pd.Series) -> pd.Series:
    """Epoch seconds (int or float) to integer nanoseconds, rounded to the millisecond to avoid float noise."""
    return (pd.to_numeric(values, errors="coerce") * 1000).round().astype("Int64") * 1_000_000


def trace_start_ns(frame: pd.DataFrame) -> pd.Series:
    """Span start in ns: the microsecond startTime column when present, else startTimeMillis."""
    if "startTime" in frame.columns:
        micros = pd.to_numeric(frame["startTime"], errors="coerce")
        if micros.notna().all():
            return micros.astype("int64") * 1000
    return pd.to_numeric(frame["startTimeMillis"], errors="raise").astype("int64") * 1_000_000


def case_window(directory: Path) -> tuple[int, int]:
    """Earliest and latest original timestamp across ALL of a case's files, in ns, so a log line or span
    outside the metrics' range can never fall outside the incident's window after shifting."""
    metric_times = seconds_to_ns(pd.read_csv(metrics_file(directory), usecols=["time"])["time"]).dropna()
    starts, ends = [int(metric_times.min())], [int(metric_times.max())]
    if (directory / "logs.csv").is_file():
        stamps = pd.to_numeric(pd.read_csv(directory / "logs.csv", usecols=["timestamp"])["timestamp"], errors="coerce")
        stamps = stamps.dropna().astype("int64")
        starts.append(int(stamps.min()))
        ends.append(int(stamps.max()))
    if (directory / "traces.csv").is_file():
        frame = pd.read_csv(directory / "traces.csv", usecols=["startTimeMillis", "startTime", "duration"])
        span_start = trace_start_ns(frame)
        starts.append(int(span_start.min()))
        ends.append(int((span_start + pd.to_numeric(frame["duration"]).astype("int64") * 1000).max()))
    return min(starts), max(ends)


def log_services(directory: Path) -> set[str]:
    if not (directory / "logs.csv").is_file():
        return set()
    names = pd.read_csv(directory / "logs.csv", usecols=["container_name"], dtype=str)["container_name"]
    return {POD_SUFFIX.sub("", name) for name in names.dropna().unique() if name}


def metric_services(directory: Path) -> list[str]:
    columns = pd.read_csv(metrics_file(directory), nrows=0).columns
    services = {POD_SUFFIX.sub("", _split_metric_column(str(column))[0]) for column in columns if column != "time"}
    return sorted(service for service in services if service)


def canonical_log_service(name: str, known: list[str]) -> str:
    """A log container name mapped to the metrics' service name when unambiguous, else kept as written."""
    service = _canonical_service(POD_SUFFIX.sub("", name), known)
    return POD_SUFFIX.sub("", name) if service == "unknown" else service


def build_catalog(root: str | Path = "data/rcaeval", inventory: Iterable[tuple[str, Path]] | None = None) -> Catalog:
    """Number every case in original chronological order and give each service its Splunk id."""
    entries = []
    for case_id, directory in inventory if inventory is not None else rcaeval_inventory(root):
        start, end = case_window(directory)
        entries.append((start, case_id, directory, end))
    if not entries:
        raise ValueError("no RCAEval cases found")
    entries.sort(key=lambda item: (item[0], item[1]))

    services_by_namespace: dict[str, set[str]] = {}
    slots = []
    for number, (start, case_id, directory, end) in enumerate(entries, 1):
        namespace = namespace_of(case_id)
        _, root_service, fault_type = case_labels(case_id)
        inject = directory / "inject_time.txt"
        fault = None
        if inject.is_file():
            fault = int(seconds_to_ns(pd.Series([inject.read_text(encoding="utf-8").strip()])).iloc[0])
        if (directory / "logs.csv").is_file():
            known = metric_services(directory)
            services_by_namespace.setdefault(namespace, set()).update(
                canonical_log_service(name, known) for name in log_services(directory)
            )
        slots.append(CaseSlot(
            incident=f"INC-{number:03d}", case_id=case_id, directory=directory.as_posix(), namespace=namespace,
            original_start_ns=start, original_end_ns=end, shift_ns=0, slot_start_ns=start, slot_end_ns=end,
            fault_start_ns=fault, has_logs=(directory / "logs.csv").is_file(),
            has_traces=(directory / "traces.csv").is_file(), root_service=root_service, fault_type=fault_type,
        ))

    # Splunk names services with Nidan's simulated vendor ids (some readable, some opaque or aliased), one
    # registry per application, so the cross-tool name-matching problem (Q1) exists on the live stack too.
    splunk_ids: dict[str, dict[str, str]] = {}
    for namespace, services in sorted(services_by_namespace.items()):
        registry = EntityRegistry(
            sorted(services), opaque_fraction=settings.opaque_fraction, alias_fraction=settings.alias_fraction
        )
        splunk_ids[namespace] = {service: registry.identifier(service, "splunk") for service in sorted(services)}
    return Catalog(cases=tuple(slots), splunk_ids=splunk_ids)


def replay_slot(case: CaseSlot, now_ns: int, lead_s: int = 30) -> CaseSlot:
    """Place a case so its recording starts on the next whole minute at least `lead_s` from now.

    The shift is a whole number of seconds, so 1-second metric samples stay on whole seconds and the
    15-second scrape grid lines up with the start of the incident.
    """
    start = -(-(now_ns + lead_s * NS_PER_S) // MINUTE_NS) * MINUTE_NS
    shift = start - (case.original_start_ns // NS_PER_S) * NS_PER_S
    return CaseSlot(**{
        **asdict(case),
        "shift_ns": shift,
        "slot_start_ns": start,
        "slot_end_ns": case.original_end_ns + shift,
        "fault_start_ns": None if case.fault_start_ns is None else case.fault_start_ns + shift,
    })


def iso(ns: int | None) -> str | None:
    return None if ns is None else datetime.fromtimestamp(ns / NS_PER_S, UTC).isoformat()


def incidents(catalog: Catalog) -> list[dict[str, object]]:
    """The agent-safe list: no case folder, root service, fault type or injection time."""
    return [
        {
            "incident": slot.incident,
            "namespace": slot.namespace,
            "duration_minutes": round((slot.original_end_ns - slot.original_start_ns) / MINUTE_NS, 1),
            "signals": slot.signals,
        }
        for slot in catalog.cases
    ]


def save_catalog(catalog: Catalog, directory: Path = LIVE_DIR) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    catalog_path, incidents_path = directory / CATALOG_FILE.name, directory / INCIDENTS_FILE.name
    record = {"cases": [asdict(slot) for slot in catalog.cases], "splunk_ids": catalog.splunk_ids}
    catalog_path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    incidents_path.write_text(json.dumps(incidents(catalog), indent=1) + "\n", encoding="utf-8")
    return catalog_path, incidents_path


def load_catalog(path: Path = CATALOG_FILE) -> Catalog:
    if not path.is_file():
        raise FileNotFoundError(f"no catalog at {path}; run 'python -m nidan.ingest catalog' first")
    record = json.loads(path.read_text(encoding="utf-8"))
    return Catalog(cases=tuple(CaseSlot(**slot) for slot in record["cases"]), splunk_ids=record["splunk_ids"])
