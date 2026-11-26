"""Turn one case's CSV files into shifted records for each tool, without leaking the benchmark answer.

Rules applied to every tool:
- every timestamp moves by the case's single shift (schedule.CaseSlot.shift_ns), including timestamps
  written inside log message text, so all three tools agree to the nanosecond;
- nothing that names the case folder, the root cause or the fault is attached to any record (the folder
  name IS the answer), and RCAEval's derived columns (log_template, cluster_id, the HH:MM 'time' column)
  are not sent.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from nidan.data.rcaeval import _split_metric_column
from nidan.ingest.schedule import (
    NS_PER_S,
    POD_SUFFIX,
    CaseSlot,
    canonical_log_service,
    metric_services,
    metrics_file,
    seconds_to_ns,
    trace_start_ns,
)

# The metric families Nidan reasons with (CPU, memory, network, disk, sockets, request/error/latency), not all
# ~50: this keeps the stack at roughly 1,700 series, far below Grafana Cloud Free's 10,000-series cap.
# RE1-OB uses short names (cpu, mem, ...); every other system uses cAdvisor/Istio names.
METRIC_FAMILIES = frozenset(
    {
        "cpu", "mem", "latency", "latency-50", "latency-90", "load", "workload", "error",
        "container-cpu-usage-seconds-total",
        "container-memory-usage-bytes",
        "container-memory-working-set-bytes",
        "container-memory-failures-total",
        "container-network-receive-bytes-total",
        "container-network-transmit-bytes-total",
        "container-network-receive-packets-dropped-total",
        "container-network-transmit-packets-dropped-total",
        "container-fs-reads-bytes-total",
        "container-fs-writes-bytes-total",
        "container-sockets",
        "istio-request-total",
        "istio-error-total",
        "istio-latency-50",
        "istio-latency-99",
    }
)
_EMBEDDED_STAMP = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})([ T])(\d{2}:\d{2}:\d{2})(\.\d{1,9})?(?!\d)")


def metric_name(family: str) -> str:
    """'container-cpu-usage-seconds-total' -> 'container_cpu_usage_seconds_total' (hyphens are not valid)."""
    name = re.sub(r"[^A-Za-z0-9_]", "_", family)
    return f"_{name}" if name[:1].isdigit() else name


def metric_points(slot: CaseSlot, resolution_s: int, families: frozenset[str] | None = METRIC_FAMILIES) -> pd.DataFrame:
    """Long table (ts_ns, name, service, value), time-ascending, one sample per series per resolution step.

    Downsampling keeps the FIRST sample in each step at its true shifted time (what a Prometheus scrape
    every `resolution_s` seconds would have recorded), rather than averaging values that never existed.
    Two pod columns of the same service and metric would be two samples at one timestamp for one series,
    which Prometheus rejects, so only the first such column is kept.
    """
    frame = pd.read_csv(metrics_file(slot.path))
    frame = frame.loc[:, [column for column in frame.columns if not str(column).endswith(".1")]]
    stamps = seconds_to_ns(frame["time"])
    valid = stamps.notna()
    frame, stamps = frame.loc[valid], stamps[valid].astype("int64") + slot.shift_ns
    order = stamps.argsort(kind="stable")
    frame, stamps = frame.iloc[order], stamps.iloc[order]
    keep = ~(stamps // (resolution_s * NS_PER_S)).duplicated()
    frame, stamps = frame.loc[keep.values], stamps[keep.values]

    pieces = []
    seen: set[tuple[str, str]] = set()
    for column in frame.columns:
        if column == "time":
            continue
        service, family = _split_metric_column(str(column))
        service = POD_SUFFIX.sub("", service)
        if not service or not family or (families is not None and family not in families):
            continue
        key = (metric_name(family), service)
        if key in seen:
            continue
        seen.add(key)
        values = pd.to_numeric(frame[column], errors="coerce")
        finite = pd.Series(np.isfinite(values.fillna(np.nan).to_numpy(dtype=float)), index=values.index)
        if finite.any():
            pieces.append(
                pd.DataFrame({"ts_ns": stamps[finite].values, "name": key[0], "service": service,
                              "value": values[finite].astype(float).values})
            )
    if not pieces:
        return pd.DataFrame(columns=["ts_ns", "name", "service", "value"])
    return pd.concat(pieces, ignore_index=True).sort_values(["ts_ns", "name", "service"], kind="stable",
                                                            ignore_index=True)


def shift_embedded_timestamps(message: str, slot: CaseSlot) -> str:
    """Move timestamps written inside log text (train-ticket's Java logs start with one) by the case shift.

    Only stamps within an hour of the case's original window are moved, so business dates inside a
    message (e.g. a travel date) are left alone. The text keeps its original format and precision.
    """
    if "-" not in message:
        return message
    low = datetime.fromtimestamp(slot.original_start_ns / NS_PER_S, UTC) - timedelta(hours=1)
    high = datetime.fromtimestamp(slot.original_end_ns / NS_PER_S, UTC) + timedelta(hours=1)
    shift = timedelta(microseconds=slot.shift_ns // 1000)

    def replace(match: re.Match[str]) -> str:
        date, separator, clock, fraction = match.group(1), match.group(2), match.group(3), match.group(4) or ""
        try:
            stamp = datetime.fromisoformat(f"{date}T{clock}{fraction[:7]}").replace(tzinfo=UTC)
        except ValueError:
            return match.group(0)
        if not low <= stamp <= high:
            return match.group(0)
        moved = stamp + shift
        text = moved.strftime(f"%Y-%m-%d{separator}%H:%M:%S")
        if fraction:
            text += "." + f"{moved.microsecond:06d}"[: len(fraction) - 1].ljust(len(fraction) - 1, "0")
        return text

    return _EMBEDDED_STAMP.sub(replace, message)


def log_events(slot: CaseSlot, splunk_ids: dict[str, str]) -> list[dict[str, object]]:
    """Splunk events, time-ascending: original message text (timestamps shifted) plus searchable fields.

    The service is identified only by its Splunk-namespace id (service_id), which may be readable
    (app:carts:prod), opaque or an alias, exactly as Nidan's live Splunk tool expects. container_name and
    pod_name are not sent: they would hand the agent the answer to the identity-matching problem.
    """
    if not slot.has_logs:
        return []
    frame = pd.read_csv(slot.path / "logs.csv", dtype=str, keep_default_na=False)
    known = metric_services(slot.path)
    events = []
    for row in frame.to_dict(orient="records"):
        try:
            stamp = int(row["timestamp"]) + slot.shift_ns
        except (KeyError, ValueError):
            continue
        service = canonical_log_service(row.get("container_name", ""), known)
        if service not in splunk_ids:
            continue
        fields = {"service_id": splunk_ids[service], "namespace": slot.namespace}
        for column in ("level", "req_path", "error"):
            if row.get(column):
                fields[column] = row[column]
        events.append(
            {
                "time_ns": stamp,
                "host": row.get("node_name") or slot.namespace,
                "message": shift_embedded_timestamps(row.get("message", ""), slot),
                "fields": fields,
            }
        )
    events.sort(key=lambda event: event["time_ns"])
    return events


def spans(slot: CaseSlot) -> pd.DataFrame:
    """Spans, start-ascending, with shifted start/end. IDs, parent links and durations are unchanged."""
    if not slot.has_traces:
        return pd.DataFrame()
    frame = pd.read_csv(slot.path / "traces.csv", dtype=str, keep_default_na=False)
    numeric = frame.copy()
    numeric["startTimeMillis"] = pd.to_numeric(numeric["startTimeMillis"])
    start = trace_start_ns(numeric) + slot.shift_ns
    duration_ns = pd.to_numeric(frame["duration"]).astype("int64") * 1000
    result = pd.DataFrame(
        {
            "trace_id": frame["traceID"].str.lower(),
            "span_id": frame["spanID"].str.lower(),
            "parent_span_id": frame["parentSpanID"].str.lower(),
            "service": frame["serviceName"],
            "name": frame["operationName"].where(frame["operationName"] != "", frame["methodName"]),
            "method": frame["methodName"],
            "status_code": frame["statusCode"],
            "start_ns": start.values,
            "end_ns": (start + duration_ns).values,
        }
    )
    valid = result["trace_id"].str.fullmatch(r"[0-9a-f]{32}") & result["span_id"].str.fullmatch(r"[0-9a-f]{16}")
    return result[valid].sort_values("start_ns", kind="stable", ignore_index=True)
