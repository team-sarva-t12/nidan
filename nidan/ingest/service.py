"""Run incident replays from the web UI: prepare the catalog, preview, start, stop, resume, verify and watch.

Replays run in background threads inside the API server, on the same engine as `python -m nidan.ingest`.
Their progress lives in data/live/runs/ (per tool, per slice), so a replay cut off by a server restart can be
resumed from the page. Everything returned here is for the human operator's screen: incident number,
application, window, signals, per-tool progress and when the fault starts in the replay. Never the case
folder, root service or fault type, which stay in the private catalog and run files.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from nidan.ingest import schedule as timeline
from nidan.ingest import upload
from nidan.ingest.schedule import CATALOG_FILE, INCIDENTS_FILE, LIVE_DIR, MINUTE_NS, NS_PER_S, CaseSlot, iso

MAX_ACTIVE = 3  # one per application is the realistic maximum (online-boutique, sock-shop, train-ticket)
ACTIVE = {"preparing", "running", "stopping"}

# The answer key shown behind "Show answer key" on the Ingestion tab (never sent to a tool or the agent).
# Code-fault wording comes from the RE3 telemetry itself (adservice logs and the frontend's failing GetAds spans).
_ANSWER_KEY = {
    "cpu": ("Infrastructure · CPU", "CPU exhaustion injected into {service}"),
    "mem": ("Infrastructure · Memory", "Memory pressure injected into {service}"),
    "disk": ("Infrastructure · Disk", "Disk I/O pressure injected into {service}"),
    "delay": ("Network · Delay", "Network latency injected into {service}'s traffic"),
    "loss": ("Network · Packet loss", "Packet loss injected into {service}'s traffic"),
    "f3": ("Code · Broken method", "Code fault in {service}: its RPC method is broken, so callers get UNIMPLEMENTED "
                                   "(gRPC 12); the service logs no error"),
    "f4": ("Code · Exception", "Code fault in {service}: a NullPointerException on each request, so callers get "
                               "UNKNOWN errors (gRPC 2)"),
    "f5": ("Code · Startup failure", "Code fault in {service}: it cannot start (BindException: Address in use), so "
                                     "callers get UNAVAILABLE (gRPC 14)"),
}


@dataclass
class _Job:
    run: upload.Run
    stop: threading.Event = field(default_factory=threading.Event)
    state: str = "preparing"  # preparing -> running -> complete | stopped | failed
    error: str = ""
    log: deque = field(default_factory=lambda: deque(maxlen=40))
    thread: threading.Thread | None = None


class ReplayManager:
    """Start, stop, resume and report replays for the web UI."""

    def __init__(
        self,
        live_dir: Path = LIVE_DIR,
        *,
        client: httpx.Client | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        rcaeval_root: str | Path = "data/rcaeval",
    ) -> None:
        """client, clock, sleep: test seams (one fake transport for every tool, a fast clock)."""
        self._live_dir = Path(live_dir)
        self._rcaeval_root = Path(rcaeval_root)
        self._client = client
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.RLock()
        self._jobs: dict[str, _Job] = {}
        self._previews: dict[str, dict[str, object]] = {}

    # ------------------------------------------------------------ catalog

    def incidents(self) -> dict[str, object]:
        """The agent-safe incident list (no folder, root service, fault or injection time)."""
        ready = self.catalog_ready()
        rows = json.loads((self._live_dir / INCIDENTS_FILE.name).read_text(encoding="utf-8")) if ready else []
        return {"catalog_ready": ready, "incidents": rows}

    def catalog_ready(self) -> bool:
        """Whether the catalog has been prepared (both its private and its agent-safe file exist)."""
        return (self._live_dir / INCIDENTS_FILE.name).is_file() and (self._live_dir / CATALOG_FILE.name).is_file()

    def playing(self) -> int:
        """Replays preparing, running or stopping right now (a restart would cut them off)."""
        with self._lock:
            return sum(job.state in ACTIVE for job in self._jobs.values())

    def build_catalog(self) -> dict[str, object]:
        """Number the RCAEval incidents INC-001.. in original order and fix each service's Splunk id."""
        timeline.save_catalog(timeline.build_catalog(self._rcaeval_root), self._live_dir)
        self._previews.clear()
        return self.incidents()

    def answer_key(self) -> list[dict[str, str]]:
        """Each incident's category and a one-line description, from the private catalog. For the operator's
        screen only (it names the root service and fault), behind the page's "Show answer key" switch."""
        catalog = timeline.load_catalog(self._live_dir / CATALOG_FILE.name)
        rows = []
        for case in catalog.cases:
            category, text = _ANSWER_KEY.get(case.fault_type, ("Code · Other", "Code fault ({fault}) in {service}"))
            rows.append({"incident": case.incident, "category": category,
                         "description": text.format(service=case.root_service, fault=case.fault_type)})
        return rows

    def _case(self, incident: str) -> tuple[CaseSlot, dict[str, str]]:
        catalog = timeline.load_catalog(self._live_dir / CATALOG_FILE.name)
        case = catalog.case(incident)
        return case, catalog.splunk_ids.get(case.namespace, {})

    def preview(self, incident: str) -> dict[str, object]:
        """What a replay would send to each tool and how long it plays (nothing is sent)."""
        if incident not in self._previews:
            case, ids = self._case(incident)
            slot = timeline.replay_slot(case, int(self._clock() * NS_PER_S), lead_s=0)
            tools = {}
            for tool in upload.TOOLS:
                if upload.applies(tool, slot):
                    items = upload.slices(tool, slot, ids)
                    tools[tool] = {"records": sum(item.count for item in items), "requests": len(items)}
            self._previews[incident] = {
                "incident": slot.incident, "namespace": slot.namespace, "signals": slot.signals,
                "minutes": round((slot.slot_end_ns - slot.slot_start_ns) / MINUTE_NS, 1),
                "fault_after_minutes": (None if slot.fault_start_ns is None
                                        else round((slot.fault_start_ns - slot.slot_start_ns) / MINUTE_NS, 1)),
                "tools": tools,
            }
        return self._previews[incident]

    # ------------------------------------------------------------ replays

    def start(self, incident: str, lead_seconds: int = 60) -> dict[str, object]:
        """Schedule a replay starting on the next whole minute at least lead_seconds away, then play it."""
        with self._lock:
            if sum(job.state in ACTIVE for job in self._jobs.values()) >= MAX_ACTIVE:
                raise upload.UploadError(f"at most {MAX_ACTIVE} replays can play at once; stop one first")
            case, ids = self._case(incident)
            slot = timeline.replay_slot(case, int(self._clock() * NS_PER_S), lead_s=lead_seconds)
            run = upload.new_run(slot, ids, self._live_dir)  # refuses to overlap a replay of the same application
            for tool in self._tools(run):
                upload.destination(tool)  # fail now, not mid-replay, if a tool's setting is missing
            run.save()
            self._launch(run)
        return self.describe(run.run_id)

    def resume(self, run_id: str) -> dict[str, object]:
        """Continue a stopped or failed replay from its last sent slice (Prometheus allows ~2 hours)."""
        with self._lock:
            job = self._jobs.get(run_id)
            if job is not None and job.state in ACTIVE:
                raise upload.UploadError(f"{run_id} is already playing")
            run = upload.Run.load(run_id, self._live_dir)
            if all(run.progress(tool)["done"] for tool in self._tools(run)):
                raise upload.UploadError(f"{run_id} is already complete")
            self._launch(run)
        return self.describe(run_id)

    def stop(self, run_id: str) -> dict[str, object]:
        job = self._jobs.get(run_id)
        if job is None or job.state not in ACTIVE:
            raise upload.UploadError(f"{run_id} is not playing")
        job.state = "stopping"
        job.stop.set()
        return self.describe(run_id)

    def shutdown(self) -> None:
        """Server stopping: stop every replay where it is (each can be resumed later)."""
        for job in list(self._jobs.values()):
            job.stop.set()
        for job in list(self._jobs.values()):
            if job.thread is not None:
                job.thread.join(timeout=5)

    def verify(self, run_id: str) -> dict[str, object]:
        """Read Prometheus back (needs the metrics:read token) and report what each tool accepted."""
        run = upload.Run.load(run_id, self._live_dir)
        sent = int(run.progress("prometheus")["records"])
        with httpx.Client(timeout=60.0) as client:
            found = upload.prometheus_samples(run.slot, client)
        verdict = "not checked (no read token)" if found is None else ("PASS" if found == sent and sent else "FAIL")
        tools = {"prometheus": {"sent": sent, "found": found, "verdict": verdict}}
        for tool in ("tempo", "splunk"):
            if upload.applies(tool, run.slot):
                tools[tool] = {"sent": int(run.progress(tool)["records"]), "verdict": "accepted by the tool"}
        return {"run_id": run_id, "tools": tools}

    # ------------------------------------------------------------ reporting

    def replays(self) -> list[dict[str, object]]:
        """Recent replays (window ended within upload.REPLAY_SHOWN_S), newest first, with state and progress.

        Each read first archives replays past upload.REPLAY_KEPT_S. Replays between the two ages are not listed
        here but stay investigable (GET /replays, the Live target's earlier windows). One still playing in this
        server is always listed.
        """
        now = self._clock()
        with self._lock:
            playing = {run_id for run_id, job in self._jobs.items() if job.state in ACTIVE}
        upload.prune_replays(now, self._live_dir, keep=playing)
        entries = [entry for entry in upload._read(self._live_dir / upload.REPLAYS_FILE.name, [])
                   if entry["run_id"] in playing or not upload.replay_is_old(entry, now, upload.REPLAY_SHOWN_S)]
        ordered = sorted(entries, key=lambda entry: str(entry["window_start"]), reverse=True)
        return [self.describe(entry["run_id"], entry) for entry in ordered]

    def describe(self, run_id: str, entry: dict[str, object] | None = None) -> dict[str, object]:
        run = upload.Run.load(run_id, self._live_dir)
        slot = run.slot
        totals = upload._read(self._totals_path(run), {})
        tools = {}
        for tool in self._tools(run):
            progress = run.progress(tool)
            total = (totals.get(tool) or {}).get("records")
            sent = int(progress["records"])
            tools[tool] = {"sent": sent, "total": total, "done": bool(progress["done"]),
                           "percent": 100.0 if progress["done"] else (round(100 * sent / total, 1) if total else None)}
        job = self._jobs.get(run_id)
        complete = all(item["done"] for item in tools.values())
        state = job.state if job is not None else ("complete" if complete else "stopped")
        now_ns = int(self._clock() * NS_PER_S)
        span = max(1, slot.slot_end_ns - slot.slot_start_ns)
        # Grafana Cloud takes metrics up to ~2 hours old, so an interrupted replay can only be resumed that long.
        fresh = now_ns - slot.slot_start_ns < upload.TOO_OLD_S * NS_PER_S
        return {
            "run_id": run_id, "incident": slot.incident, "namespace": slot.namespace, "signals": slot.signals,
            "window_start": iso(slot.slot_start_ns), "window_end": iso(slot.slot_end_ns),
            "fault_at": iso(slot.fault_start_ns), "state": state, "error": job.error if job else "",
            "complete": complete, "resumable": state in {"stopped", "failed"} and not complete and fresh,
            "expired": state in {"stopped", "failed"} and not complete and not fresh,
            "starts_in_s": max(0, (slot.slot_start_ns - now_ns) // NS_PER_S),
            "timeline_percent": round(100 * min(1.0, max(0.0, (now_ns - slot.slot_start_ns) / span)), 1),
            "tools": tools, "log": list(job.log)[-8:] if job else [],
        }

    # ------------------------------------------------------------ internals

    @staticmethod
    def _tools(run: upload.Run) -> tuple[str, ...]:
        return tuple(tool for tool in upload.TOOLS if upload.applies(tool, run.slot))

    def _totals_path(self, run: upload.Run) -> Path:
        return run.runs_dir / f"{run.run_id}.totals.json"

    def _launch(self, run: upload.Run) -> None:
        job = _Job(run)
        self._jobs[run.run_id] = job
        job.thread = threading.Thread(target=self._work, args=(job,), name=f"replay-{run.run_id}", daemon=True)
        job.thread.start()

    def _work(self, job: _Job) -> None:
        run = job.run
        try:
            tools = self._tools(run)
            prepared = {tool: upload.slices(tool, run.slot, run.splunk_ids) for tool in tools}
            upload._write(self._totals_path(run), {
                tool: {"records": sum(item.count for item in items), "requests": len(items)}
                for tool, items in prepared.items()})
            if job.state == "preparing":
                job.state = "running"
            upload.replay(run, tools, client=self._client, clock=self._clock, sleep=self._sleep,
                          report=job.log.append, stop=job.stop, prepared=prepared)
            done = all(run.progress(tool)["done"] for tool in tools)
            job.state = "complete" if done else "stopped"
        except Exception as exc:  # noqa: BLE001 - shown on the page; messages carry no credentials
            job.state = "stopped" if job.stop.is_set() and not isinstance(exc, upload.UploadError) else "failed"
            job.error = str(exc)[:500]
            job.log.append(f"error: {job.error}")
