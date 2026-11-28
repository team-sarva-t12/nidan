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
        # Page cache vs process memory: disk writes fill the page cache, which container-memory-usage-bytes
        # also counts, so without these two a disk fault reads as a memory leak (INC-077: cache x28000, rss x1.1).
        "container-memory-cache",
        "container-memory-rss",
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
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_MONTH = "|".join(_MONTHS)
# The timestamp formats found inside RCAEval log text (scan of all 12 log-bearing incidents):
# ISO, written by Java/Go/Node/Mongo:  2024-01-22 09:56:25.001 | 2024-01-18T16:30:59.299983714Z | ...+00:00
_ISO_STAMP = re.compile(
    r"(?<!\d)(\d{4})-(\d{2})-(\d{2})([ T])(\d{2}):(\d{2}):(\d{2})(\.\d{1,9})?(Z|[+-]\d{2}:?\d{2})?(?!\d)"
)
# Redis and HTTP Date headers:  15 Jan 2024 21:43:50.139 | Thu, 18 Jan 2024 16:30:58 GMT
_DAY_MONTH_STAMP = re.compile(
    rf"(?<!\w)(?:({'|'.join(_WEEKDAYS)}), )?(\d{{1,2}}) ({_MONTH}) (\d{{4}}) (\d{{2}}):(\d{{2}}):(\d{{2}})"
    r"(\.\d{1,9})?(?: (GMT|UTC|[+-]\d{4}))?(?!\d)"
)
# nginx access logs (train-ticket's UI dashboard), in local time with an offset:  22/Jan/2024:17:56:25 +0800
_CLF_STAMP = re.compile(rf"(?<!\d)(\d{{2}})/({_MONTH})/(\d{{4}}):(\d{{2}}):(\d{{2}}):(\d{{2}}) ([+-]\d{{4}})(?!\d)")
# Unix epoch seconds, optionally with milliseconds (Mongo checkpoint records):  1705595504 | 1705595504157
_EPOCH_STAMP = re.compile(r"(?<![\w.-])(1\d{9})(\d{3})?(?![\w.])")
# java.util.Date.toString(), train-ticket's travel dates:  Mon Jan 22 00:00:00 GMT 2024
_JAVA_DATE = re.compile(
    rf"(?<!\w)({'|'.join(_WEEKDAYS)}) ({_MONTH}) (\d{{2}}) (\d{{2}}):(\d{{2}}):(\d{{2}}) ([A-Z]{{3,4}}) (\d{{4}})(?!\d)"
)
# A bare calendar date, e.g. train-ticket's "The handle date is 2024-01-22" (not part of a date-time).
_DATE_ONLY = re.compile(r"(?<![\d-])(\d{4})-(\d{2})-(\d{2})(?![\d-]|[ T]\d{2}:)")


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


def _offset(zone: str | None) -> timedelta:
    """'Z', 'GMT', 'UTC', '+08:00', '+0800' or nothing (taken as UTC) -> offset from UTC."""
    if not zone or zone in {"Z", "GMT", "UTC"}:
        return timedelta(0)
    sign = -1 if zone[0] == "-" else 1
    digits = zone[1:].replace(":", "")
    return sign * timedelta(hours=int(digits[:2]), minutes=int(digits[2:]))


def shift_embedded_timestamps(message: str, slot: CaseSlot) -> str:
    """Move timestamps written inside log text by the case shift, in each format RCAEval's services write.

    - A stamp within an hour of the case's original window is an incident time: it moves by the exact
      shift, so it matches the record's own time.
    - A date or time on the incident's own calendar day(s) but outside that hour is a business date
      ("today's" travel date, a handle date): it moves by whole days, so "today" stays "today" in the
      replay and the original day is not shown.
    - Anything else (another day's travel date, an old epoch constant) is left alone.

    A stamp's own UTC offset is honoured (nginx writes +0800 local time). The text keeps its original
    format, offset and precision; weekdays are recomputed. The shift is whole seconds
    (schedule.replay_slot), so fractional seconds are kept exactly as written.
    """
    if not any(char.isdigit() for char in message):
        return message
    low = datetime.fromtimestamp(slot.original_start_ns / NS_PER_S, UTC) - timedelta(hours=1)
    high = datetime.fromtimestamp(slot.original_end_ns / NS_PER_S, UTC) + timedelta(hours=1)
    shift = timedelta(seconds=slot.shift_ns // NS_PER_S)
    days = {low.date() + timedelta(days=index) for index in range((high.date() - low.date()).days + 1)}
    day_shift = timedelta(days=(datetime.fromtimestamp(slot.slot_start_ns / NS_PER_S, UTC).date()
                                - datetime.fromtimestamp(slot.original_start_ns / NS_PER_S, UTC).date()).days)

    def moved(local: datetime, zone: str | None, *, whole_days: bool = True) -> datetime | None:
        """The shifted local time, or None when the stamp is neither an incident time nor on its day."""
        instant = local - _offset(zone)
        if low <= instant <= high:
            return local + shift
        if whole_days and instant.date() in days:
            return local + day_shift
        return None

    def iso(match: re.Match[str]) -> str:
        year, month, day, sep, hour, minute, second, fraction, zone = match.groups()
        try:
            new = moved(datetime(int(year), int(month), int(day), int(hour), int(minute), int(second),
                                 tzinfo=UTC), zone)
        except ValueError:
            return match.group(0)
        if new is None:
            return match.group(0)
        return new.strftime(f"%Y-%m-%d{sep}%H:%M:%S") + (fraction or "") + (zone or "")

    def day_month(match: re.Match[str]) -> str:
        weekday, day, month, year, hour, minute, second, fraction, zone = match.groups()
        try:
            new = moved(datetime(int(year), _MONTHS.index(month) + 1, int(day), int(hour), int(minute),
                                 int(second), tzinfo=UTC), zone)
        except ValueError:
            return match.group(0)
        if new is None:
            return match.group(0)
        text = f"{new.day:0{len(day)}d} {_MONTHS[new.month - 1]} {new.year} {new:%H:%M:%S}{fraction or ''}"
        return (f"{_WEEKDAYS[new.weekday()]}, " if weekday else "") + text + (f" {zone}" if zone else "")

    def clf(match: re.Match[str]) -> str:
        day, month, year, hour, minute, second, zone = match.groups()
        try:
            new = moved(datetime(int(year), _MONTHS.index(month) + 1, int(day), int(hour), int(minute),
                                 int(second), tzinfo=UTC), zone)
        except ValueError:
            return match.group(0)
        if new is None:
            return match.group(0)
        return f"{new.day:02d}/{_MONTHS[new.month - 1]}/{new.year}:{new:%H:%M:%S} {zone}"

    def epoch(match: re.Match[str]) -> str:
        """Epoch values move only as incident times: a same-day number may be an id, not a date."""
        seconds, millis = match.groups()
        new = moved(datetime.fromtimestamp(int(seconds), UTC), None, whole_days=False)
        if new is None:
            return match.group(0)
        return str(int(seconds) + slot.shift_ns // NS_PER_S) + (millis or "")

    def java_date(match: re.Match[str]) -> str:
        _weekday, month, day, hour, minute, second, zone, year = match.groups()
        try:
            local = datetime(int(year), _MONTHS.index(month) + 1, int(day), int(hour), int(minute), int(second),
                             tzinfo=UTC)
        except ValueError:
            return match.group(0)
        new = moved(local, zone if zone in {"GMT", "UTC"} else None)
        if new is None:
            return match.group(0)
        return f"{_WEEKDAYS[new.weekday()]} {_MONTHS[new.month - 1]} {new.day:02d} {new:%H:%M:%S} {zone} {new.year}"

    def date_only(match: re.Match[str]) -> str:
        try:
            day = datetime(int(match[1]), int(match[2]), int(match[3]), tzinfo=UTC)
        except ValueError:
            return match.group(0)
        return (day + day_shift).strftime("%Y-%m-%d") if day.date() in days else match.group(0)

    for pattern, replace in ((_ISO_STAMP, iso), (_DAY_MONTH_STAMP, day_month), (_CLF_STAMP, clf),
                             (_EPOCH_STAMP, epoch), (_JAVA_DATE, java_date), (_DATE_ONLY, date_only)):
        message = pattern.sub(replace, message)
    return message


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
