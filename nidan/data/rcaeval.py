"""Load locally present RCAEval cases into the fixture contract without downloading data."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from functools import lru_cache
from numbers import Real
from pathlib import Path
from typing import Any

import pandas as pd

from nidan.access.entities import EntityRegistry
from nidan.config.settings import settings
from nidan.signal.detection import detect_anomalies

_METRIC_SUFFIXES = (
    "latency-99",
    "latency-90",
    "latency-50",
    "latency_99",
    "latency_50",
    "latency",
    "lat_99",
    "lat_50",
    "lat50",
    "lat99",
    "memory",
    "socket",
    "error",
    "cpu",
    "mem",
    "disk",
    "loss",
    "delay",
    "rss",
    "tcp",
)
_SERVICE_COLUMNS = (
    "service",
    "service_name",
    "serviceName",
    "app",
    "application",
    "container",
    "container_name",
    "pod",
)
_MESSAGE_COLUMNS = ("message", "log", "msg", "content", "body", "event")
_TIME_COLUMNS = ("timestamp", "time", "ts", "datetime")
# RCAEval ships CSV/JSON. Parquet support was removed: it needed pyarrow, which is outside the approved
# stack, and measured load time is dominated by row-wise Python processing, not file parsing.
METRIC_FILES = ("metrics.json", "metrics.csv", "data.csv")
_CALLER_COLUMNS = ("caller", "source", "src", "parent_service", "from_service", "service_from")
_CALLEE_COLUMNS = ("callee", "target", "dst", "child_service", "to_service", "service_to", "service")


def case_identity(directory: Path) -> str:
    """Use the original archive layout without renaming downloaded telemetry."""
    identity = directory.name
    if len(identity.split("_")) < 4 and "_" in directory.parent.name:
        return f"{directory.parent.parent.name}_{directory.parent.name}_{identity}"
    return identity


def rcaeval_inventory(root: str | Path = "data/rcaeval") -> list[tuple[str, Path]]:
    """List case identities without loading telemetry or exposing scoring labels to a reasoning node."""
    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(f"RCAEval data directory is missing: {base}")
    directories = sorted({path.parent for pattern in METRIC_FILES
                          for path in base.rglob(pattern)})
    return [(case_identity(directory), directory) for directory in directories]


def load_rcaeval_suite(
    root: str | Path = "data/rcaeval",
    *,
    dataset: str | None = None,
) -> list[dict[str, object]]:
    """Read installed case directories and leave benchmark truth in the scoring-only field."""
    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(f"RCAEval data directory is missing: {base}")
    directories = sorted(
        {path.parent for pattern in METRIC_FILES
         for path in base.rglob(pattern)},
        key=lambda path: path.as_posix(),
    )
    if dataset:
        filter_text = dataset.casefold()
        directories = [
            path
            for path in directories
            if any(filter_text in name.casefold() for name in (path.name, path.parent.name, path.parent.parent.name))
        ]
    if not directories:
        raise FileNotFoundError(f"no RCAEval metrics files found below {base}")
    return [_load_case(directory) for directory in directories]


def _load_case(case_dir: Path) -> dict[str, object]:
    case_id = case_identity(case_dir)
    dataset_name, root_service, fault_type = case_labels(case_id)
    metrics = _read_metrics(case_dir)
    long_metrics, metric_services = _to_long_metrics(metrics)
    services = sorted(metric_services)
    if not long_metrics:
        raise ValueError(f"RCAEval case has no usable metric samples: {case_dir}")
    logs = _read_logs(case_dir, services)
    edges = _read_edges(case_dir, services)
    entities = EntityRegistry(
        services,
        opaque_fraction=settings.opaque_fraction,
        alias_fraction=settings.alias_fraction,
    )
    truth = {
        "root_cause_service": root_service,
        "root_cause_indicator": "",
        "fault_type": fault_type,
        "code_location": None,
        "true_ids": entities.truth_ids(),
        "hard_links": entities.hard_links(),
    }
    return {
        "case_id": case_id,
        "data_source": "rcaeval",
        "category": "rcaeval",
        "dataset": dataset_name,
        "services": services,
        "metrics": pd.DataFrame(long_metrics),
        "logs": logs,
        "edges": edges,
        "impact": [],
        "entities": entities,
        "ground_truth": truth,
        "signal_strength": _signal_strength(long_metrics, root_service),
        "provenance": {
            "directory": str(case_dir),
            "injection_time": _injection_time(case_dir),
            "code_location_available": False,
            "identity_mode": "simulated_vendor_namespaces",
            "files": sorted(path.name for path in case_dir.iterdir() if path.is_file()),
        },
    }


def case_labels(case_id: str) -> tuple[str, str, str]:
    """Split a benchmark case id into (dataset, root service, fault type) for scoring-only labels.

    Service names may contain underscores, so the root service is everything between the
    dataset prefix and the last two parts (fault type and repetition number).
    """
    parts = case_id.split("_")
    if len(parts) < 4:
        raise ValueError(f"RCAEval case directory does not match benchmark_service_fault_instance: {case_id}")
    dataset_name = parts[0]
    root_service = "_".join(parts[1:-2])
    fault_type = parts[-2].lower()
    if not root_service or not fault_type:
        raise ValueError(f"RCAEval case directory is missing service or fault label: {case_id}")
    return dataset_name, root_service, fault_type


def _read_metrics(case_dir: Path) -> pd.DataFrame:
    json_path = case_dir / "metrics.json"
    if json_path.is_file():
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"RCAEval metrics JSON must contain a series map: {json_path}")
        points = {str(name): values for name, values in raw.items() if isinstance(values, list)}
        timestamps = sorted({sample[0] for series in points.values() for sample in series if _valid_pair(sample)})
        rows: list[dict[str, object]] = []
        values_by_series = {
            name: {sample[0]: sample[1] for sample in series if _valid_pair(sample)} for name, series in points.items()
        }
        for timestamp in timestamps:
            row: dict[str, object] = {"time": timestamp}
            row.update({name: values.get(timestamp) for name, values in values_by_series.items()})
            rows.append(row)
        frame = pd.DataFrame(rows)
    elif (case_dir / "metrics.csv").is_file():
        frame = pd.read_csv(case_dir / "metrics.csv")
    elif (case_dir / "data.csv").is_file():
        frame = pd.read_csv(case_dir / "data.csv")
    else:
        raise FileNotFoundError(f"RCAEval case has no metrics.json, metrics.csv or data.csv: {case_dir}")
    if frame.empty:
        raise ValueError(f"RCAEval metric frame is empty: {case_dir}")
    return frame


def _valid_pair(value: object) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 2 and value[1] is not None


def _to_long_metrics(frame: pd.DataFrame) -> tuple[list[dict[str, object]], set[str]]:
    time_column = next((name for name in ("time", "Time", "timestamp") if name in frame.columns), None)
    if time_column is None:
        raise ValueError("RCAEval metric frame requires a time column")
    service_metrics = [column for column in frame.columns if column != time_column and not str(column).endswith(".1")]
    anchors = {
        re.sub(r"-[a-f0-9]{6,10}-[a-z0-9]{5}$", "", service)
        for column in service_metrics
        for service, metric in [_split_metric_column(str(column))]
        if metric == "cpu" or metric.startswith(("container-cpu-", "container-memory-"))
    }
    rows: list[dict[str, object]] = []
    services: set[str] = set()
    for column in service_metrics:
        service, metric = _split_metric_column(str(column))
        if not service or not metric or metric.startswith("node-"):
            continue
        service = re.sub(r"-[a-f0-9]{6,10}-[a-z0-9]{5}$", "", service)
        if anchors and service not in anchors:
            matches = [candidate for candidate in anchors if candidate.startswith(f"{service}-")]
            if len(matches) > 1 or not matches and metric.startswith("container-network-"):
                continue
            if matches:
                service = matches[0]
        services.add(service)
        for timestamp, raw_value in zip(frame[time_column], frame[column], strict=True):
            if pd.isna(raw_value):
                continue
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(value):
                continue
            rows.append(
                {
                    "timestamp": _timestamp(timestamp),
                    "service": service,
                    "metric": metric,
                    "value": value,
                    "unit": "",
                }
            )
    return rows, services


def _split_metric_column(column: str) -> tuple[str, str]:
    lowered = column.casefold()
    for suffix in _METRIC_SUFFIXES:
        marker = f"_{suffix}"
        if lowered.endswith(marker):
            return column[: -len(marker)], column[-len(suffix) :]
    service, separator, metric = column.rpartition("_")
    return (service, metric) if separator else ("", "")


def _timestamp(value: object) -> datetime:
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    if isinstance(value, Real) or isinstance(value, str) and re.fullmatch(r"-?\d+(?:\.\d+)?", value):
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError("telemetry timestamp must be finite")
        magnitude = abs(numeric)
        divisor = 1e9 if magnitude >= 1e17 else 1e6 if magnitude >= 1e14 else 1e3 if magnitude >= 1e11 else 1
        return datetime.fromtimestamp(numeric / divisor, tz=UTC)
    parsed = pd.to_datetime(value, utc=True, errors="raise")
    return parsed.to_pydatetime()


def _injection_time(case_dir: Path) -> str | None:
    """Keep injection metadata outside tool observations so evaluation cannot reveal the answer."""
    path = case_dir / "inject_time.txt"
    return _timestamp(path.read_text(encoding="utf-8").strip()).isoformat() if path.is_file() else None


def _read_logs(case_dir: Path, services: list[str]) -> list[dict[str, object]]:
    csv_path = case_dir / "logs.csv"
    if csv_path.is_file():
        frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False, low_memory=False)
    else:
        return []
    result = []
    for record in frame.to_dict(orient="records"):
        raw_service = _pick(record, _SERVICE_COLUMNS)
        service = _canonical_service(raw_service, services) if raw_service else _service_from_record(record, services)
        message = _pick(record, _MESSAGE_COLUMNS)
        if not message:
            message = " ".join(f"{key}={value}" for key, value in record.items() if value not in (None, ""))
        result.append(
            {
                "timestamp": _timestamp(_pick(record, _TIME_COLUMNS)).isoformat()
                if _pick(record, _TIME_COLUMNS)
                else None,
                "service": service,
                "level": _pick(record, ("level", "severity", "log_level")) or "INFO",
                "message": message,
                "stack_frame": _pick(record, ("stack_frame", "stack", "traceback", "code_location")),
            }
        )
    return result


def _read_edges(case_dir: Path, services: list[str]) -> list[dict[str, object]]:
    csv_path = case_dir / "traces.csv"
    if csv_path.is_file():
        frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False, low_memory=False)
    else:
        return []
    if frame.empty:
        return []
    caller_column = next((name for name in _CALLER_COLUMNS if name in frame.columns), None)
    callee_column = next((name for name in _CALLEE_COLUMNS if name in frame.columns and name != caller_column), None)
    if caller_column is not None and callee_column is not None:
        pairs = zip(frame[caller_column], frame[callee_column], strict=True)
    elif {"traceID", "spanID", "parentSpanID", "serviceName"} <= set(frame.columns):
        spans: dict[tuple[str, str], str] = {}
        for row in frame.to_dict(orient="records"):
            key = (row["traceID"], row["spanID"])
            service = _canonical_service(row["serviceName"], services)
            if key in spans and spans[key] != service:
                raise ValueError("conflicting services for one trace/span identifier")
            spans[key] = service
        pairs = (
            (spans.get((row["traceID"], row["parentSpanID"]), "unknown"), row["serviceName"])
            for row in frame.to_dict(orient="records")
        )
    else:
        return []
    counts = Counter(
        (_canonical_service(str(caller), services), _canonical_service(str(callee), services))
        for caller, callee in pairs
        if caller and callee and str(caller) != str(callee)
    )
    return [
        {"caller": caller, "callee": callee, "call_count": count}
        for (caller, callee), count in sorted(counts.items())
        if caller != "unknown" and callee != "unknown" and caller != callee
    ]


def _pick(record: Mapping[str, Any], names: Sequence[str]) -> str:
    for name in names:
        value = record.get(name)
        if value not in (None, "", "nan"):
            return str(value)
    return ""


def _service_from_record(record: Mapping[str, Any], services: Sequence[str]) -> str:
    matches = {match for value in record.values() if (match := _canonical_service(str(value), services)) != "unknown"}
    return next(iter(matches)) if len(matches) == 1 else "unknown"


def _canonical_service(value: str, services: Sequence[str]) -> str:
    """Resolve exact service labels and unambiguous pod-name prefixes without stripping arbitrary text."""
    return _match_service(value, tuple(services))


@lru_cache(maxsize=4096)
def _match_service(value: str, services: tuple[str, ...]) -> str:
    """Cache repeated pod names because large benchmark logs repeat a small service vocabulary."""
    normalized = value.casefold()
    ordered = sorted(services, key=lambda service: (-len(service), service))
    for service in ordered:
        candidate = service.casefold()
        if normalized == candidate or normalized.startswith((f"{candidate}-", f"{candidate}_")):
            return service
    matches = [
        service
        for service in ordered
        if re.search(rf"(?<![\w-]){re.escape(service)}(?![\w-])", value, flags=re.IGNORECASE)
    ]
    return matches[0] if len(matches) == 1 else "unknown"


def _signal_strength(metrics: list[dict[str, object]], root_service: str) -> str:
    """Separate root-visible failures from weak or absent metric manifestations for scoring."""
    anomalies = detect_anomalies(pd.DataFrame(metrics))
    if any(item.service == root_service for item in anomalies):
        return "strong"
    return "weak" if anomalies else "none"
