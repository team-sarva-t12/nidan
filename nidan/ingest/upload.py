"""Replay one incident into Grafana Cloud (metrics and traces over OTLP/HTTP) and Splunk (HEC), live.

How a replay behaves:
- Each tool's data is cut into time slices: one 15-second scrape of metrics, 5 seconds of finished spans,
  5 seconds of log lines. A slice is sent only once its time has passed, exactly when a live system would
  have sent it, so Prometheus' 2-hour limit and Tempo's arrival-time indexing are always satisfied.
- The three tools run side by side (one thread each) on the same clock. If one tool fails, all stop:
  continuing with only some tools would break the sync the replay exists to provide.
- Progress is saved after every slice (data/live/runs/<run>.<tool>.json). `replay --resume <run>` continues
  with the next slice, so nothing is sent twice (a re-sent Splunk event would be a duplicate).
- Credentials come from settings, go only into request headers, and are never printed.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import ssl
import threading
import time
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit

import httpx
import numpy as np
import pandas as pd

from nidan.config.settings import settings
from nidan.ingest import records
from nidan.ingest.schedule import GAP_NS, LIVE_DIR, NS_PER_S, CaseSlot, iso

TOOLS = ("prometheus", "tempo", "splunk")
RUNS_DIR = LIVE_DIR / "runs"
REPLAYS_FILE = LIVE_DIR / "replays.json"
REPLAYS_ARCHIVE_FILE = LIVE_DIR / "replays-archive.json"
# The Ingestion page lists replays whose window ended within REPLAY_SHOWN_S (recent ingestion). A completed
# replay stays investigable for REPLAY_KEPT_S: its data is still in the tools (Grafana Cloud and Splunk keep
# it for longer), so it can be re-investigated without re-ingesting. Older entries move to the archive.
REPLAY_SHOWN_S = 6 * 60 * 60
REPLAY_KEPT_S = 7 * 24 * 60 * 60
_now = time.time  # wall clock for replay ages (a test seam)
_REPLAYS_LOCK = threading.RLock()  # replays.json is read-modified-written by replay threads and the page
SPLUNK_USAGE_FILE = LIVE_DIR / "splunk_usage.json"
SPLUNK_CERT_FILE = LIVE_DIR / "splunk_hec_cert.pem"
METRIC_STEP_S = 15  # one Prometheus scrape interval
EVENT_STEP_S = 5  # spans and log lines are sent every 5 seconds of incident time
MAX_SLICE_ROWS = 5_000
HEC_MAX_BYTES = 900_000  # Splunk Cloud's HEC request limit is about 1 MB
TOO_OLD_S = 110 * 60  # Grafana Cloud rejects samples older than 2 hours (measured); stop well before
_RETRYABLE = {408, 425, 429, 500, 502, 503, 504}


class UploadError(RuntimeError):
    """A tool refused data or a replay cannot continue; the message says why, with no credentials in it."""


# ---------------------------------------------------------------- payloads

def _attr(key: str, value: str) -> dict[str, object]:
    return {"key": key, "value": {"stringValue": value}}


def metrics_payload(points: pd.DataFrame, namespace: str) -> dict[str, object]:
    """OTLP gauges labelled only with service and namespace, nothing case-specific.

    Gauge, not counter: RCAEval's *-total columns rise AND fall (they are not true counters), and a gauge
    keeps Grafana from adding or stripping Prometheus name suffixes.
    """
    metrics = []
    for name, group in points.groupby("name", sort=True):
        metrics.append({"name": name, "gauge": {"dataPoints": [
            {"timeUnixNano": str(int(stamp)), "asDouble": float(value),
             "attributes": [_attr("service", service), _attr("namespace", namespace)]}
            for stamp, service, value in zip(group["ts_ns"], group["service"], group["value"], strict=True)
        ]}})
    return {"resourceMetrics": [{"resource": {}, "scopeMetrics": [{"scope": {"name": "nidan.ingest"},
                                                                     "metrics": metrics}]}]}


def _span_status(code: str) -> dict[str, int]:
    """RCAEval statusCode: '0.0' is gRPC OK, '' is unset, any other number is an error code."""
    try:
        return {"code": 2} if code and float(code) not in (0.0, 200.0) else {}
    except ValueError:
        return {}


def traces_payload(batch: pd.DataFrame, namespace: str) -> dict[str, object]:
    """OTLP spans grouped by the service name RCAEval recorded (e.g. 'frontendservice', unlike the metrics'
    'frontend': a real naming mismatch between tools, kept on purpose)."""
    resource_spans = []
    for service, group in batch.groupby("service", sort=True):
        items = []
        for row in group.itertuples(index=False):
            span: dict[str, object] = {
                "traceId": row.trace_id, "spanId": row.span_id, "name": row.name or service,
                "startTimeUnixNano": str(int(row.start_ns)), "endTimeUnixNano": str(int(row.end_ns)),
            }
            if row.parent_span_id:
                span["parentSpanId"] = row.parent_span_id
            attributes = [_attr("rpc.method", row.method)] if row.method else []
            if row.status_code:
                attributes.append(_attr("rpc.status_code", row.status_code))
            if attributes:
                span["attributes"] = attributes
            status = _span_status(row.status_code)
            if status:
                span["status"] = status
            items.append(span)
        resource_spans.append({
            "resource": {"attributes": [_attr("service.name", service), _attr("service.namespace", namespace)]},
            "scopeSpans": [{"scope": {"name": "nidan.ingest"}, "spans": items}],
        })
    return {"resourceSpans": resource_spans}


def hec_line(event: dict[str, object], namespace: str, index: str) -> bytes:
    """One HEC JSON event per log line; Splunk's _time comes from 'time' (epoch seconds, ms precision)."""
    body = {"time": round(int(event["time_ns"]) / NS_PER_S, 3), "host": event["host"],
            "source": f"rcaeval:{namespace}", "sourcetype": "rcaeval:log",
            "event": event["message"], "fields": event["fields"]}
    if index:
        body["index"] = index
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------- time slices

@dataclass
class Slice:
    body: bytes
    count: int
    due_ns: int  # when a live system would send it: the end of its time step
    oldest_ns: int
    gzip: bool = True


def _steps(stamps: np.ndarray, start_ns: int, step_s: int, max_rows: int) -> Iterator[tuple[int, int, int]]:
    """(first row, end row, due time) for each step of `step_s` seconds; stamps must be ascending."""
    if not len(stamps):
        return
    step = step_s * NS_PER_S
    buckets = (stamps - start_ns) // step
    edges = np.flatnonzero(np.diff(buckets)) + 1
    for lo, hi in zip(np.r_[0, edges], np.r_[edges, len(stamps)], strict=True):
        due = start_ns + (int(buckets[lo]) + 1) * step
        for part in range(int(lo), int(hi), max_rows):
            yield part, min(part + max_rows, int(hi)), due


def metric_slices(slot: CaseSlot) -> list[Slice]:
    points = records.metric_points(slot, METRIC_STEP_S)
    stamps = points["ts_ns"].to_numpy(dtype=np.int64)
    return [
        Slice(json.dumps(metrics_payload(points.iloc[lo:hi], slot.namespace)).encode(), hi - lo, due,
              int(stamps[lo]))
        for lo, hi, due in _steps(stamps, slot.slot_start_ns, METRIC_STEP_S, MAX_SLICE_ROWS)
    ]


def span_slices(slot: CaseSlot) -> list[Slice]:
    """Spans are sent once they FINISH (as tracing SDKs export them), so slices follow end time."""
    table = records.spans(slot).sort_values("end_ns", kind="stable", ignore_index=True)
    stamps = table["end_ns"].to_numpy(dtype=np.int64) if len(table) else np.array([], dtype=np.int64)
    return [
        Slice(json.dumps(traces_payload(table.iloc[lo:hi], slot.namespace)).encode(), hi - lo, due,
              int(table["start_ns"].iloc[lo:hi].min()))
        for lo, hi, due in _steps(stamps, slot.slot_start_ns, EVENT_STEP_S, MAX_SLICE_ROWS)
    ]


def log_slices(slot: CaseSlot, splunk_ids: dict[str, str], index: str) -> list[Slice]:
    events = records.log_events(slot, splunk_ids)
    stamps = np.array([event["time_ns"] for event in events], dtype=np.int64)
    result = []
    for lo, hi, due in _steps(stamps, slot.slot_start_ns, EVENT_STEP_S, MAX_SLICE_ROWS):
        lines, size, first = [], 0, lo
        for position in range(lo, hi):
            line = hec_line(events[position], slot.namespace, index)
            if lines and size + len(line) + 1 > HEC_MAX_BYTES:
                result.append(Slice(b"\n".join(lines), len(lines), due, int(stamps[first]), gzip=False))
                lines, size, first = [], 0, position
            lines.append(line)
            size += len(line) + 1
        result.append(Slice(b"\n".join(lines), len(lines), due, int(stamps[first]), gzip=False))
    return result


def slices(tool: str, slot: CaseSlot, splunk_ids: dict[str, str]) -> list[Slice]:
    if tool == "prometheus":
        return metric_slices(slot)
    if tool == "tempo":
        return span_slices(slot)
    return log_slices(slot, splunk_ids, settings.splunk_index)


def applies(tool: str, slot: CaseSlot) -> bool:
    return tool == "prometheus" or (tool == "tempo" and slot.has_traces) or (tool == "splunk" and slot.has_logs)


# ---------------------------------------------------------------- transport

def _otlp_headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    for entry in settings.otel_exporter_otlp_headers.get_secret_value().split(","):
        key, separator, value = entry.partition("=")
        if separator and key.strip():
            headers[key.strip()] = unquote(value.strip())
    return headers


def destination(tool: str) -> tuple[str, dict[str, str]]:
    """URL and auth headers for a tool, failing with the missing setting's NAME (never its value)."""
    if tool in {"prometheus", "tempo"}:
        base = settings.otel_exporter_otlp_endpoint.rstrip("/")
        if tool == "tempo" and settings.otel_exporter_otlp_traces_endpoint:
            url = settings.otel_exporter_otlp_traces_endpoint
        elif base:
            url = f"{base}/v1/{'metrics' if tool == 'prometheus' else 'traces'}"
        else:
            raise UploadError("set OTEL_EXPORTER_OTLP_ENDPOINT in .env")
        if not settings.otel_exporter_otlp_headers.get_secret_value():
            raise UploadError("set OTEL_EXPORTER_OTLP_HEADERS in .env")
        return url, _otlp_headers()
    if not settings.splunk_hec_url or not settings.splunk_hec_token.get_secret_value():
        raise UploadError("set NIDAN_SPLUNK_HEC_URL and NIDAN_SPLUNK_HEC_TOKEN in .env")
    return settings.splunk_hec_url, {"Authorization": f"Splunk {settings.splunk_hec_token.get_secret_value()}",
                                     "Content-Type": "application/json"}


def splunk_certificate_path() -> Path:
    return Path(settings.splunk_hec_certificate) if settings.splunk_hec_certificate else SPLUNK_CERT_FILE


def fetch_server_certificate(url: str) -> tuple[str, str]:
    """The certificate a server presents (PEM) and its SHA-256 fingerprint. Connects without verifying
    and sends nothing, so no token is exposed while looking."""
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise UploadError("NIDAN_SPLUNK_HEC_URL must be an https:// URL")
    pem = ssl.get_server_certificate((parsed.hostname, parsed.port or 443), timeout=15)
    return pem, fingerprint(pem)


def fingerprint(pem: str) -> str:
    digest = hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem)).hexdigest().upper()
    return ":".join(digest[index:index + 2] for index in range(0, len(digest), 2))


def pinned_context(pem_path: Path) -> ssl.SSLContext:
    """Trust exactly one server certificate, and nothing else.

    Splunk Cloud trials serve HEC with Splunk's stock 'SplunkServerDefaultCert', signed by
    'SplunkCommonCA'. That CA's key ships inside every Splunk download, so trusting the CA would let anyone
    impersonate the server. The server certificate's own key, though, was generated on this stack, so
    pinning that certificate is sound. It names no host, so the host-name check is replaced by the pin:
    with PARTIAL_CHAIN the pinned certificate itself is the only trust anchor, and only a server holding
    its private key can complete the handshake.
    """
    context = ssl.create_default_context(cafile=str(pem_path))
    context.check_hostname = False
    context.verify_mode = ssl.CERT_REQUIRED
    context.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
    return context


def client_for(tool: str) -> httpx.Client:
    """Splunk uses the pinned certificate when one was saved; everything else uses public-CA checks."""
    if tool == "splunk" and splunk_certificate_path().is_file():
        return httpx.Client(timeout=60.0, verify=pinned_context(splunk_certificate_path()))
    return httpx.Client(timeout=60.0)


@dataclass
class Sender:
    client: httpx.Client
    sleep: Callable[[float], None] = time.sleep
    attempts: int = 5

    def send(self, tool: str, url: str, headers: dict[str, str], item: Slice) -> None:
        body, extra = (gzip.compress(item.body), {"Content-Encoding": "gzip"}) if item.gzip else (item.body, {})
        delay = 1.0
        for attempt in range(1, self.attempts + 1):
            try:
                response = self.client.post(url, content=body, headers={**headers, **extra})
            except httpx.TransportError as exc:
                if "CERTIFICATE_VERIFY_FAILED" in str(exc):
                    raise UploadError(
                        f"{tool}: the server's TLS certificate is not trusted. For a Splunk Cloud trial run "
                        "'python -m nidan.ingest trust-splunk' once; if you already did, the certificate has "
                        "CHANGED since it was pinned: check why before trusting the new one"
                    ) from None
                if attempt == self.attempts:
                    raise UploadError(f"{tool}: network error after {attempt} attempts: {type(exc).__name__}") from None
                self.sleep(delay)
                delay = min(delay * 2, 30)
                continue
            if response.status_code in _RETRYABLE and attempt < self.attempts:
                self.sleep(delay)
                delay = min(delay * 2, 30)
                continue
            _check(tool, response)
            return


def _check(tool: str, response: httpx.Response) -> None:
    text = response.text.strip().replace("\n", " ")[:400]
    if response.is_error:
        raise UploadError(f"{tool}: HTTP {response.status_code}: {text}")
    try:
        result = response.json() if response.content else {}
    except ValueError:
        return
    if tool == "splunk":
        if result.get("code", 0) != 0:
            raise UploadError(f"splunk: HEC refused the slice: {text}")
        return
    partial = result.get("partialSuccess") or {}
    rejected = int(partial.get("rejectedDataPoints", 0) or partial.get("rejectedSpans", 0) or 0)
    if rejected:
        raise UploadError(f"{tool}: {rejected} records rejected: {partial.get('errorMessage', '')[:400]}")


# ---------------------------------------------------------------- run files

def _windows_retry(action: Callable[[], object]) -> object:
    """Windows briefly refuses to replace a file another thread has open (the web UI reads progress files while
    a replay rewrites them): retry for up to about a second instead of failing the replay or the page."""
    for attempt in range(50):
        try:
            return action()
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.02)
    return None


def _read(path: Path, default: object) -> object:
    if not path.is_file():
        return default
    return json.loads(_windows_retry(lambda: path.read_text(encoding="utf-8")))


def _write(path: Path, value: object) -> None:
    """Write atomically (a reader never sees half a file): to a temporary file, then rename it over the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{threading.get_ident()}.tmp")  # one per writer thread
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    _windows_retry(lambda: temporary.replace(path))


@dataclass(frozen=True)
class Run:
    """One replay of one incident. The run file is private (it holds the case); replays.json is not."""

    run_id: str
    slot: CaseSlot
    splunk_ids: dict[str, str]
    live_dir: Path = LIVE_DIR

    @property
    def runs_dir(self) -> Path:
        return self.live_dir / "runs"

    def progress_path(self, tool: str) -> Path:
        return self.runs_dir / f"{self.run_id}.{tool}.json"

    def progress(self, tool: str) -> dict[str, object]:
        return dict(_read(self.progress_path(tool), {"slices_done": 0, "records": 0, "done": False}))

    def save(self) -> None:
        _write(self.runs_dir / f"{self.run_id}.json", {"run_id": self.run_id, "slot": asdict(self.slot),
                                                       "splunk_ids": self.splunk_ids})
        with _REPLAYS_LOCK:
            replays = [entry for entry in _read(self.live_dir / REPLAYS_FILE.name, [])
                       if entry["run_id"] != self.run_id]
            replays.append({"run_id": self.run_id, "incident": self.slot.incident, "namespace": self.slot.namespace,
                            "window_start": iso(self.slot.slot_start_ns), "window_end": iso(self.slot.slot_end_ns),
                            "signals": self.slot.signals, "complete": False})
            _write(self.live_dir / REPLAYS_FILE.name, replays)

    def mark_complete(self) -> None:
        """Flag the replay as whole in the agent-safe list, so a stopped, partial one is never mistaken for it."""
        with _REPLAYS_LOCK:
            replays = _read(self.live_dir / REPLAYS_FILE.name, [])
            for entry in replays:
                if entry["run_id"] == self.run_id:
                    entry["complete"] = True
            _write(self.live_dir / REPLAYS_FILE.name, replays)

    @classmethod
    def load(cls, run_id: str, live_dir: Path = LIVE_DIR) -> Run:
        record = _read(live_dir / "runs" / f"{run_id}.json", None)
        if record is None:
            raise FileNotFoundError(f"no replay called {run_id}; see 'python -m nidan.ingest status'")
        return cls(run_id, CaseSlot(**record["slot"]), record["splunk_ids"], live_dir)


def replay_is_old(entry: Mapping[str, object], now_s: float, limit_s: float = REPLAY_KEPT_S) -> bool:
    """True once a replay's window ended more than limit_s ago (default: no longer investigable)."""
    try:
        end = datetime.fromisoformat(str(entry["window_end"])).timestamp()
    except (KeyError, ValueError):
        return False
    return now_s - end > limit_s


def prune_replays(now_s: float, live_dir: Path = LIVE_DIR, keep: Collection[str] = ()) -> list[str]:
    """Move replays older than REPLAY_KEPT_S from replays.json to replays-archive.json; return their run ids.

    Past that age a replay is no longer offered for investigation; re-run it instead. Nothing is deleted: the
    archive keeps the entries (and runs/ the run files), so saved investigation records still resolve.
    keep: run ids never pruned (replays still playing in this server).
    """
    with _REPLAYS_LOCK:
        entries = _read(live_dir / REPLAYS_FILE.name, [])
        old = [entry for entry in entries if entry["run_id"] not in keep and replay_is_old(entry, now_s)]
        if not old:
            return []
        archive = live_dir / REPLAYS_ARCHIVE_FILE.name
        _write(archive, [*_read(archive, []), *old])
        removed = {entry["run_id"] for entry in old}
        _write(live_dir / REPLAYS_FILE.name, [entry for entry in entries if entry["run_id"] not in removed])
    return sorted(removed)


def completed_replays(live_dir: Path = LIVE_DIR, now_s: float | None = None) -> list[dict[str, object]]:
    """Replays that reached every tool in full and ended within REPLAY_KEPT_S, newest first: investigable.

    Reads the agent-safe replays.json only (incident number, application, window, signals), never the
    private run files, so nothing here names the case.
    """
    now = _now() if now_s is None else now_s
    entries = [entry for entry in _read(live_dir / REPLAYS_FILE.name, [])
               if entry.get("complete") is True and not replay_is_old(entry, now)]
    return sorted(entries, key=lambda entry: str(entry["window_start"]), reverse=True)


def completed_replay(run_id: str | None = None, live_dir: Path = LIVE_DIR) -> dict[str, object]:
    """One completed replay by run id, or the newest one when no id is given."""
    entries = completed_replays(live_dir)
    if run_id is None:
        if not entries:
            raise FileNotFoundError("no completed replay; run 'python -m nidan.ingest replay INC-xxx' first")
        return entries[0]
    for entry in entries:
        if entry["run_id"] == run_id:
            return entry
    raise FileNotFoundError(f"no completed replay called {run_id}; see 'python -m nidan.ingest status'")


def new_run(slot: CaseSlot, splunk_ids: dict[str, str], live_dir: Path = LIVE_DIR) -> Run:
    """Name the run and refuse to overlap a replay of the same application still on screen."""
    for entry in _read(live_dir / REPLAYS_FILE.name, []):
        if entry["namespace"] != slot.namespace:
            continue
        end = int(datetime.fromisoformat(entry["window_end"]).timestamp() * NS_PER_S)
        if slot.slot_start_ns < end + GAP_NS:
            raise UploadError(
                f"{entry['incident']} ({entry['run_id']}) occupies {slot.namespace} until {entry['window_end']}; "
                f"start this replay after {iso(end + GAP_NS)} or pick another application, so the two "
                "incidents never blend in one query"
            )
    stamp = datetime.fromtimestamp(slot.slot_start_ns / NS_PER_S, UTC).strftime("%Y%m%dT%H%M")
    return Run(f"{slot.incident}-{stamp}", slot, splunk_ids, live_dir)


# ---------------------------------------------------------------- replay

def replay_tool(
    tool: str,
    run: Run,
    *,
    sender: Sender,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    stop: threading.Event,
    report: Callable[[str], None],
    splunk_daily_mb: int = 4500,
    items: list[Slice] | None = None,
) -> dict[str, int]:
    """Send one tool's slices on schedule; returns {'records', 'requests'} sent by this call.

    items: the tool's slices when already built (the web UI builds them once to show progress totals)."""
    url, headers = destination(tool)
    items = items if items is not None else slices(tool, run.slot, run.splunk_ids)
    progress = run.progress(tool)
    sent = {"records": 0, "requests": 0}
    next_report = 0
    late_warned = False
    usage_path = run.live_dir / SPLUNK_USAGE_FILE.name
    for number, item in enumerate(items):
        if number < int(progress["slices_done"]):
            continue
        while not stop.is_set() and clock() * NS_PER_S < item.due_ns:
            sleep(min(1.0, max(0.05, item.due_ns / NS_PER_S - clock())))
        if stop.is_set():
            return sent
        if tool == "tempo" and not late_warned and clock() - item.due_ns / NS_PER_S > 120:
            late_warned = True
            report("[tempo] warning: sending spans more than 2 minutes after they finished (resumed late?); "
                   "Tempo may not find them by time-range search, only by trace id")
        if tool == "prometheus" and clock() - item.oldest_ns / NS_PER_S > TOO_OLD_S:
            raise UploadError(
                "prometheus: this data is now older than Grafana Cloud's 2-hour limit, so it can no longer be "
                "sent; start a fresh replay of the incident instead of resuming"
            )
        if tool == "splunk":
            usage = dict(_read(usage_path, {}))
            today = datetime.now(UTC).date().isoformat()
            if int(usage.get(today, 0)) + len(item.body) > splunk_daily_mb * 1_000_000:
                raise UploadError(f"splunk: today's {splunk_daily_mb} MB cap reached; resume tomorrow or raise "
                                  "--splunk-daily-mb if your licence allows")
        sender.send(tool, url, headers, item)
        if tool == "splunk":
            usage[today] = int(usage.get(today, 0)) + len(item.body)
            _write(usage_path, usage)
        progress["slices_done"] = number + 1
        progress["records"] = int(progress["records"]) + item.count
        _write(run.progress_path(tool), progress)
        sent["records"] += item.count
        sent["requests"] += 1
        if item.due_ns >= next_report:
            report(f"[{tool}] {run.slot.incident} up to {iso(item.due_ns)[11:19]} UTC: "
                   f"{int(progress['records']):,} records sent")
            next_report = item.due_ns + 60 * NS_PER_S
    progress["done"] = True
    _write(run.progress_path(tool), progress)
    report(f"[{tool}] {run.slot.incident} complete: {int(progress['records']):,} records")
    return sent


def replay(
    run: Run,
    tools: tuple[str, ...] = TOOLS,
    *,
    client: httpx.Client | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    report: Callable[[str], None] = print,
    splunk_daily_mb: int = 4500,
    stop: threading.Event | None = None,
    prepared: Mapping[str, list[Slice]] | None = None,
) -> dict[str, dict[str, int]]:
    """Run every applicable tool side by side on the same clock; any failure stops them all."""
    stop = stop or threading.Event()
    wanted = [tool for tool in tools if applies(tool, run.slot) and not run.progress(tool)["done"]]
    for tool in wanted:
        destination(tool)  # fail before starting anything if a setting is missing
    results: dict[str, dict[str, int]] = {}
    errors: list[BaseException] = []

    def work(tool: str) -> None:
        http = client or client_for(tool)  # one connection pool per tool thread
        try:
            results[tool] = replay_tool(tool, run, sender=Sender(http, sleep), clock=clock, sleep=sleep,
                                        stop=stop, report=report, splunk_daily_mb=splunk_daily_mb,
                                        items=(prepared or {}).get(tool))
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller's thread below
            errors.append(exc)
            stop.set()
        finally:
            if client is None:
                http.close()

    threads = [threading.Thread(target=work, args=(tool,), name=f"replay-{tool}", daemon=True) for tool in wanted]
    try:
        for thread in threads:
            thread.start()
        while any(thread.is_alive() for thread in threads):
            for thread in threads:
                thread.join(timeout=0.5)
    except KeyboardInterrupt:
        stop.set()
        for thread in threads:
            thread.join(timeout=10)
        raise
    if errors:
        raise errors[0]
    if all(run.progress(tool)["done"] for tool in tools if applies(tool, run.slot)):
        run.mark_complete()
    return results


# ---------------------------------------------------------------- verification

def prometheus_query_url() -> str:
    """Grafana Cloud's Prometheus query API sits beside its write path: .../api/prom/push -> .../api/prom."""
    return settings.prometheus_remote_write_url.strip().strip('"').removesuffix("/push") + "/api/v1/query"


def prometheus_samples(slot: CaseSlot, client: httpx.Client) -> int | None:
    """Samples Prometheus holds inside this replay's window; None when no token can read.

    Uses the metrics:read token when configured (the remote-write token is usually write-only). Counted one
    replayed metric family at a time: count_over_time drops metric names, so over several metrics at once the
    series of one service would share a label set and Prometheus rejects the query.
    """
    token = (settings.prometheus_read_token.get_secret_value()
             or settings.prometheus_remote_write_token.get_secret_value())
    if not settings.prometheus_remote_write_url or not token:
        return None
    seconds = (slot.slot_end_ns - slot.slot_start_ns) // NS_PER_S + 2
    total = 0
    for name in sorted({records.metric_name(family) for family in records.METRIC_FAMILIES}):
        response = client.get(
            prometheus_query_url(),
            params={"query": f'sum(count_over_time({name}{{namespace="{slot.namespace}"}}[{seconds}s]))',
                    "time": f"{slot.slot_end_ns / NS_PER_S + 1:.3f}"},
            auth=(settings.prometheus_remote_write_username.strip().strip('"'), token),
        )
        if response.status_code in {401, 403}:
            return None
        if response.is_error:
            raise UploadError(f"prometheus read: HTTP {response.status_code}: {response.text[:300]}")
        result = response.json().get("data", {}).get("result", [])
        total += int(float(result[0]["value"][1])) if result else 0
    return total


def manual_checks(slot: CaseSlot) -> list[str]:
    """Queries to paste into Grafana Explore and Splunk Search for one replay (times in UTC)."""
    start, end = slot.slot_start_ns // NS_PER_S, slot.slot_end_ns // NS_PER_S + 1
    lines = [
        f"Time range (UTC): {iso(slot.slot_start_ns)} -> {iso(slot.slot_end_ns)}",
        f'Grafana Explore > Prometheus:  container_cpu_usage_seconds_total{{namespace="{slot.namespace}"}}',
    ]
    if slot.has_traces:
        lines.append(f'Grafana Explore > Tempo (TraceQL):  {{ resource.service.namespace = "{slot.namespace}" }}')
    if slot.has_logs:
        lines.append(f'Splunk Search:  index={settings.splunk_index} source="rcaeval:{slot.namespace}" '
                     f"earliest={start} latest={end} | stats count by service_id")
    return lines
