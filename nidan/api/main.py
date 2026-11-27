"""Serve bounded investigations and replayable traces so viewers can inspect deterministic checks."""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import structlog
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi import Path as FastAPIPath
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sse_starlette.sse import EventSourceResponse

from nidan.access.live_tools import LiveTool, LiveWindow, PrometheusHTTP
from nidan.access.mcp import MCPClient
from nidan.agent.graph import build_investigation_graph, telemetry
from nidan.agent.llm import OfflineProvider, build_provider, describe_error
from nidan.api.alerts import AlertDeduplicator, normalize_alerts
from nidan.api.intake import APPLICATIONS as _APPLICATIONS
from nidan.api.intake import Intake, Scanner, parse_report
from nidan.config.settings import settings
from nidan.data.fixtures import load_fixture_suite
from nidan.data.rcaeval import rcaeval_inventory, load_rcaeval_suite
from nidan.eval.runner import save_run
from nidan.eval.scoring import score_case
from nidan.ingest import upload
from nidan.ingest.service import ReplayManager
from nidan.knowledge import memory
from nidan.models import GroundTruth, Observation, Verdict

_LOG = structlog.get_logger(__name__)


class InvestigationRequest(BaseModel):
    """Accept a case identity only; execution configuration stays in the validated settings."""

    model_config = ConfigDict(extra="forbid")
    case_id: str = Field(min_length=1, max_length=200)
    # 'offline': the free rule-based reasoner for this run; 'configured': the provider set in .env.
    provider: Literal["offline", "configured"] = "configured"


class LiveInvestigationRequest(BaseModel):
    """What a live investigation reads: one completed replay's window (run_id), or one application's last
    live_window_minutes up to now (namespace), as for a real alert. Neither: settings.live_scope, now."""

    model_config = ConfigDict(extra="forbid")
    run_id: str | None = Field(default=None, pattern=r"^INC-\d{3}-\d{8}T\d{4}$")
    namespace: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    provider: Literal["offline", "configured"] = "configured"
    incident_memory: bool = False  # also retrieve confirmed postmortems of earlier live investigations
    minutes: int | None = Field(default=None, ge=10, le=120)  # "now" look-back; default live_window_minutes
    report: str | None = Field(default=None, max_length=500)  # the reporter's words: kept in the record only

    @model_validator(mode="after")
    def _one_target(self) -> LiveInvestigationRequest:
        if self.run_id and self.namespace:
            raise ValueError("give a replay run_id or an application namespace, not both")
        return self


class IntakeRequest(BaseModel):
    """A free-text incident report, e.g. "go and check the cpu issue"."""

    model_config = ConfigDict(extra="forbid")
    text: str = Field(max_length=2000)


def _open_live() -> tuple[dict[str, MCPClient], PrometheusHTTP | None]:
    """Fresh Prometheus and Tempo connections (one set per scanning thread: MCP sessions are stateful)."""
    clients = {
        name: MCPClient(url, headers={key: value.get_secret_value()
                                      for key, value in settings.mcp_headers.get(name, {}).items()},
                        reviewed_tools=settings.mcp_reviewed_tools.get(name, ()), label=name)
        for name, url in settings.mcp_endpoints.items() if name in {"prometheus", "tempo"}
    }
    reader = PrometheusHTTP.from_settings() if "prometheus" not in clients else None
    return clients, reader


def _close_live(clients: Mapping[str, MCPClient], reader: PrometheusHTTP | None) -> None:
    for client in clients.values():
        client.close()
    if reader is not None:
        reader.close()


def _live_scanner() -> Scanner:
    """Scan the live stack the way an investigation reads it (same tools, same read-only queries)."""

    def detect(namespace: str, start: datetime, end: datetime, families: tuple[str, ...] | None) -> list[Any]:
        clients, reader = _open_live()
        try:
            return LiveTool("detect_anomalies", clients, case_id="intake", window=LiveWindow(namespace, start, end),
                            apm="tempo", prometheus_http=reader, metrics=families)()
        finally:
            _close_live(clients, reader)

    def error_spans(namespace: str, start: datetime, end: datetime) -> dict[str, int]:
        clients, reader = _open_live()
        try:
            return LiveTool("query_metric", clients, case_id="intake", window=LiveWindow(namespace, start, end),
                            apm="tempo").error_span_counts()
        finally:
            _close_live(clients, reader)

    def replay_for(namespace: str, start: datetime, end: datetime) -> str | None:
        return _incident_for({"namespace": namespace, "window_start": start.isoformat(),
                              "window_end": end.isoformat()})

    return Scanner(detect=detect, error_spans=error_spans if "tempo" in settings.mcp_endpoints else None,
                   replay_for=replay_for)


class MemoryRequest(BaseModel):
    """Confirm a finished live investigation's root cause, so it is remembered for similar incidents."""

    model_config = ConfigDict(extra="forbid")
    investigation_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    service: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$")
    fault_type: Literal["cpu_saturation", "memory_leak", "disk_pressure", "network_delay", "packet_loss",
                        "code_exception", "connection_pool", "socket_failure", "unknown"]
    note: str = Field(default="", max_length=300)


class ReplayRequest(BaseModel):
    """Start replaying one incident into Prometheus, Tempo and Splunk."""

    model_config = ConfigDict(extra="forbid")
    incident: str = Field(pattern=r"^INC-\d{3}$")
    lead_seconds: int = Field(default=60, ge=30, le=600)


_RUN_ID = r"^INC-\d{3}-\d{8}T\d{4}$"
_LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


def _local_only(request: Request) -> None:
    """Ingestion writes to external tools, so it is accepted only from this computer (the server also listens
    only on 127.0.0.1). Production would put a login in front instead. No client address at all means an
    in-process or Unix-socket caller, which is local too; over TCP the server always reports one."""
    if request.client is not None and request.client.host not in _LOCAL_HOSTS:
        raise HTTPException(403, "Ingestion actions are allowed only from this computer")


def _incident_for(window: Mapping[str, object]) -> str | None:
    """The incident a live investigation read: its replay's, or the replay of that application whose window
    overlaps the investigated minutes ("now" mode). None when no replay matches."""
    run_id = window.get("run_id")
    if isinstance(run_id, str) and run_id.startswith("INC-"):
        return run_id[:7]
    start, end = str(window.get("window_start", "")), str(window.get("window_end", ""))
    for entry in upload._read(upload.REPLAYS_FILE, []):
        if (entry.get("namespace") == window.get("namespace")
                and datetime.fromisoformat(entry["window_start"]) < datetime.fromisoformat(end)
                and datetime.fromisoformat(entry["window_end"]) > datetime.fromisoformat(start)):
            return str(entry["incident"])
    return None


def _ingest_errors(action: Callable[[], object]) -> object:
    """Map ingestion failures to HTTP errors whose messages the page can show as they are."""
    try:
        return action()
    except FileNotFoundError as exc:
        raise HTTPException(409, str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(404, f"unknown incident or replay: {exc.args[0] if exc.args else ''}") from exc
    except (upload.UploadError, ValueError) as exc:
        raise HTTPException(409, str(exc)) from exc


def _jsonable(value: object) -> Any:
    return json.loads(
        json.dumps(
            value, default=lambda item: item.model_dump(mode="json") if hasattr(item, "model_dump") else str(item)
        )
    )


class Investigations:
    """Bound both queued work and retained traces because a demo server has no database."""

    def __init__(self) -> None:
        self.executor = ThreadPoolExecutor(max_workers=settings.api_workers, thread_name_prefix="nidan")
        self.lock = threading.RLock()
        self.jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.dedup = AlertDeduplicator(settings.alert_dedup_seconds)
        self.fixture_scores: list[float] = []

    def start(self, case: Mapping[str, object], *, investigation_id: str | None = None) -> dict[str, str]:
        with self.lock:
            while len(self.jobs) >= settings.api_max_investigations:
                completed = next((key for key, job in self.jobs.items() if job["done"]), None)
                if completed is None:
                    raise HTTPException(429, "Investigation capacity reached")
                del self.jobs[completed]
            identity = investigation_id or uuid.uuid4().hex
            job = {"events": [], "done": False, "case_id": str(case["case_id"])}
            self.jobs[identity] = job
            self.executor.submit(self._run, identity, dict(case), job)
        return {"investigation_id": identity, "stream_url": f"/investigate?investigation_id={identity}"}

    def _run(self, identity: str, case: dict[str, object], job: dict[str, Any]) -> None:
        clients: dict[str, MCPClient] = {}
        observations: list[Observation] = []
        events: list[dict[str, object]] = []
        verdict: Verdict | None = None
        try:
            if case.get("data_source") == "live":
                for name, url in settings.mcp_endpoints.items():
                    headers = {
                        key: value.get_secret_value() for key, value in settings.mcp_headers.get(name, {}).items()
                    }
                    clients[name] = MCPClient(
                        url, headers=headers, reviewed_tools=settings.mcp_reviewed_tools.get(name, ()), label=name
                    )
                case["mcp_clients"] = clients
                if "prometheus" not in clients:
                    prometheus_http = PrometheusHTTP.from_settings()
                    if prometheus_http is not None:
                        case["prometheus_http"] = prometheus_http
            case["trace_id"] = identity
            provider = OfflineProvider() if case.get("provider_choice") == "offline" else build_provider()
            window = case.get("live_window")
            # The Langfuse trace is named after the incident (else the application) rather than the random case id.
            incident = ""
            if isinstance(window, Mapping):
                incident = _incident_for(window) or str(window.get("namespace") or "")
            self._emit(
                job,
                "started",
                {
                    "case_id": case["case_id"],
                    "provider": provider.name,
                    "data_source": case.get("data_source", settings.data_source),
                },
            )
            graph = build_investigation_graph(
                case,
                provider=provider,
                trace_context={
                    "session_id": "api",
                    "tags": ["api", str(case.get("data_source", settings.data_source))],
                    "incident": incident,
                },
            )
            initial = {
                "case_id": str(case["case_id"]),
                "observations": [],
                "tool_errors": [],
                "cost_inr": 0.0,
                "started_at": time.perf_counter(),
                "retry_fired": False,
                "repair_fired": False,
            }
            for update in graph.stream(initial, stream_mode="updates"):
                for stage, values in update.items():
                    observations.extend(values.get("observations", []))
                    data = {"stage": stage, "update": _jsonable(values)}
                    events.append(data)
                    self._emit(job, "stage", data)
                    if "verdict" in values:
                        verdict = Verdict.model_validate(values["verdict"])
            if verdict is None:
                raise RuntimeError("Graph ended without a verdict")
            metrics = {}
            if "ground_truth" in case:
                metrics = score_case(verdict, GroundTruth.model_validate(case["ground_truth"]), observations)
                with self.lock:
                    self.fixture_scores = (self.fixture_scores + [metrics["reconciliation_recall"]])[-1000:]
            record = {
                "run_id": f"api-{identity}",
                "case_id": case["case_id"],
                "fingerprint": settings.ablation_fingerprint(),
                "provider": provider.name,
                "events": events,
                "verdict": verdict.model_dump(mode="json"),
                "metrics": metrics,
            }
            for key in ("live_window", "live_backends", "report"):  # what a live investigation read, from where, why
                if case.get(key):
                    record[key] = case[key]
            path = save_run(record)
            self._emit(
                job, "complete", {"verdict": verdict.model_dump(mode="json"), "metrics": metrics, "record": str(path)}
            )
        except Exception as exc:  # noqa: BLE001 -- isolate background jobs and always emit a terminal event
            cause = describe_error(exc)
            _LOG.error("investigation_failed", investigation_id=identity, error=cause)
            self._emit(job, "failed", {"error": type(exc).__name__, "message": "Investigation failed: " + cause})
        finally:
            for client in clients.values():
                client.close()
            if isinstance(case.get("prometheus_http"), PrometheusHTTP):
                case["prometheus_http"].close()
            with self.lock:
                job["done"] = True

    def _emit(self, job: dict[str, Any], event: str, data: Mapping[str, object]) -> None:
        with self.lock:
            job["events"].append(
                {"id": str(len(job["events"]) + 1), "event": event, "data": json.dumps(data, sort_keys=True)}
            )


def create_app() -> FastAPI:
    """Create worker resources per application lifecycle so tests never share in-flight jobs."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.investigations = Investigations()
        app.state.replays = ReplayManager()
        try:
            yield
        finally:
            app.state.replays.shutdown()  # replays stop where they are; Resume continues them later
            app.state.investigations.executor.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(title="Nidan", lifespan=lifespan)

    def cases() -> list[dict[str, object]]:
        if settings.data_source == "rcaeval":
            return [{"case_id": identity, "directory": directory, "signal_strength": "unclassified"}
                    for identity, directory in rcaeval_inventory()]
        return load_fixture_suite()

    def select_case(case_id: str) -> dict[str, object]:
        for case in cases():
            if case["case_id"] == case_id:
                if settings.data_source == "rcaeval":
                    return load_rcaeval_suite(case["directory"])[0]
                return case
        raise HTTPException(404, "Unknown case")

    def live_case(run_id: str | None = None, namespace: str | None = None,
                  minutes: int | None = None) -> dict[str, object]:
        """A live case: one completed replay's window (run_id); one application's last live_window_minutes up to
        now (namespace), as a real alert would; or, with neither, settings.live_scope over the same minutes.

        Two stacks: the four-vendor one (a Dynatrace endpoint is configured), or Prometheus + Splunk + Tempo,
        where Tempo plays Dynatrace's role and there is no experience tool.
        """
        if "dynatrace" in settings.mcp_endpoints:
            required = {"splunk", "dynatrace", "prometheus", "tempo"}
            if settings.enable_experience:
                required.add("experience")
        else:
            required = {"prometheus", "splunk", "tempo"}
        missing = required - settings.mcp_endpoints.keys()
        if "dynatrace" not in required and "prometheus" in missing and PrometheusHTTP.configured():
            missing.discard("prometheus")  # read over HTTPS with NIDAN_PROMETHEUS_READ_TOKEN instead of MCP
        if missing:
            raise HTTPException(503, "Configure MCP endpoints for: " + ", ".join(sorted(missing))
                                + (" (Prometheus: an MCP endpoint, or NIDAN_PROMETHEUS_READ_TOKEN for HTTPS)"
                                   if "prometheus" in missing else ""))
        case: dict[str, object] = {"case_id": "live-" + uuid.uuid4().hex, "data_source": "live"}
        if "dynatrace" not in required:  # the four-vendor live path stays exactly as it was
            case["live_backends"] = ["prometheus", "splunk", "tempo"]
        if run_id is not None:
            try:
                entry = upload.completed_replay(run_id)
            except FileNotFoundError as exc:
                raise HTTPException(404, "Unknown or incomplete replay") from exc
            case["live_window"] = {key: entry[key] for key in ("run_id", "namespace", "window_start", "window_end")}
        elif namespace is not None:
            # "Now" for one application, fixed when the investigation starts: every tool reads the same minutes.
            end = datetime.now(UTC)
            start = end - timedelta(minutes=minutes or settings.live_window_minutes)
            case["live_window"] = {"run_id": None, "namespace": namespace,
                                   "window_start": start.isoformat(), "window_end": end.isoformat()}
        return case

    @app.get("/")
    def viewer() -> FileResponse:
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "data_source": settings.data_source,
            "provider": settings.llm_provider,
            "prompt_version": settings.prompt_version,
            "live_configured": bool(settings.mcp_endpoints),
            "live_window_minutes": settings.live_window_minutes,
            "abstention_threshold": settings.abstention_threshold,
            "storage": "json_files",
            "limitations": [
                "Live vendors require verified MCP schemas and credentials.",
                "Offline fixture scores are not benchmark or hosted-model results.",
            ],
        }

    @app.get("/cases")
    def list_cases() -> list[dict[str, object]]:
        return [
            {"case_id": case["case_id"], "signal_strength": case.get("signal_strength", "fixture")} for case in cases()
        ]

    @app.post("/investigate", status_code=202)
    def start_investigation(body: InvestigationRequest, request: Request) -> dict[str, str]:
        return request.app.state.investigations.start({**select_case(body.case_id), "provider_choice": body.provider})

    @app.get("/replays")
    def list_replays() -> list[dict[str, object]]:
        """Completed replays a live investigation can be pinned to (agent-safe fields only)."""
        return upload.completed_replays()

    @app.post("/investigate/live", status_code=202)
    def start_live(request: Request, body: LiveInvestigationRequest | None = None) -> dict[str, str]:
        case = live_case(body.run_id if body else None, body.namespace if body else None,
                         body.minutes if body else None)
        case["provider_choice"] = body.provider if body else "configured"
        case["incident_memory"] = bool(body and body.incident_memory)
        if body and body.report:
            case["report"] = body.report  # saved in the run record; never sent to the reasoning model
        return request.app.state.investigations.start(case)

    # ------------------------------------------------------------ incident reports and recent incidents

    def _require_live_stack() -> None:
        live_case()  # raises 503 naming what is missing when the live tools are not configured

    @app.post("/intake")
    def intake(body: IntakeRequest) -> dict[str, object]:
        """Read a free-text report; refuse it kindly if it is not an incident, else find matching live signals.

        Matching means anomalies in each application's recent telemetry (and failed spans for errors), never
        the replays' private answers. The page then investigates the strongest candidate."""
        parsed = parse_report(body.text, default_minutes=settings.live_window_minutes)
        if not parsed.accepted:
            return {**parsed.view(), "candidates": []}
        _require_live_stack()
        candidates = _live_scanner().scan(parsed)
        symptoms = " and ".join(parsed.view()["symptom_labels"]) or "any"
        message = (f"Found {len(candidates)} application(s) with {symptoms} signals in the last {parsed.minutes} "
                   "minutes." if candidates else
                   f"No {symptoms} signals in the last {parsed.minutes} minutes in "
                   f"{', '.join(parsed.applications)}: nothing to investigate right now.")
        return {**parsed.view(), "message": message, "candidates": candidates}

    @app.get("/live/recent")
    def live_recent(minutes: int | None = Query(default=None, ge=10, le=120)) -> dict[str, object]:
        """Applications with anomalies (or failed spans) in the last N minutes: 'incidents happening now'."""
        _require_live_stack()
        span = minutes or settings.live_window_minutes
        candidates = _live_scanner().scan(Intake(True, applications=list(_APPLICATIONS), minutes=span))
        return {"minutes": span, "candidates": candidates}

    # ------------------------------------------------------------ incident memory (confirmed postmortems)

    @app.get("/memory")
    def memory_list() -> object:
        return memory.load()

    @app.post("/memory", status_code=201, dependencies=[Depends(_local_only)])
    def memory_confirm(body: MemoryRequest) -> object:
        path = Path("data/runs") / f"api-{body.investigation_id}.json"
        if not path.is_file():
            raise HTTPException(404, "No saved record for that investigation (it may still be running)")
        record = json.loads(path.read_text(encoding="utf-8"))
        if not record.get("live_window"):
            raise HTTPException(409, "Only live investigations of a replay window or an application can be remembered")
        entry = memory.entry_from_run(record, service=body.service, fault_type=body.fault_type, note=body.note,
                                      incident=_incident_for(record["live_window"]))
        return memory.add(entry)

    @app.delete("/memory/{memory_id}", dependencies=[Depends(_local_only)])
    def memory_delete(memory_id: str = FastAPIPath(pattern=r"^mem-[0-9a-f]{12}$")) -> object:
        if not memory.delete(memory_id):
            raise HTTPException(404, "No such memory entry")
        return {"deleted": memory_id}

    # ------------------------------------------------------------ ingestion (Ingestion tab of the page)

    @app.get("/ingest/incidents")
    def ingest_incidents(request: Request) -> object:
        return request.app.state.replays.incidents()

    @app.get("/ingest/answers", dependencies=[Depends(_local_only)])
    def ingest_answers(request: Request) -> object:
        """The answer key (category, description) for the Ingestion tab's "Show answer key" switch only."""
        return _ingest_errors(request.app.state.replays.answer_key)

    @app.post("/ingest/catalog", dependencies=[Depends(_local_only)])
    def ingest_catalog(request: Request) -> object:
        return _ingest_errors(request.app.state.replays.build_catalog)

    @app.get("/ingest/preview/{incident}")
    def ingest_preview(request: Request, incident: str = FastAPIPath(pattern=r"^INC-\d{3}$")) -> object:
        return _ingest_errors(lambda: request.app.state.replays.preview(incident))

    @app.get("/ingest/replays")
    def ingest_replays(request: Request) -> object:
        return _ingest_errors(request.app.state.replays.replays)

    @app.post("/ingest/replays", status_code=202, dependencies=[Depends(_local_only)])
    def ingest_start(body: ReplayRequest, request: Request) -> object:
        return _ingest_errors(lambda: request.app.state.replays.start(body.incident, body.lead_seconds))

    @app.post("/ingest/replays/{run_id}/stop", dependencies=[Depends(_local_only)])
    def ingest_stop(request: Request, run_id: str = FastAPIPath(pattern=_RUN_ID)) -> object:
        return _ingest_errors(lambda: request.app.state.replays.stop(run_id))

    @app.post("/ingest/replays/{run_id}/resume", status_code=202, dependencies=[Depends(_local_only)])
    def ingest_resume(request: Request, run_id: str = FastAPIPath(pattern=_RUN_ID)) -> object:
        return _ingest_errors(lambda: request.app.state.replays.resume(run_id))

    @app.post("/ingest/replays/{run_id}/verify", dependencies=[Depends(_local_only)])
    def ingest_verify(request: Request, run_id: str = FastAPIPath(pattern=_RUN_ID)) -> object:
        return _ingest_errors(lambda: request.app.state.replays.verify(run_id))

    @app.get("/investigate")
    async def stream(
        request: Request,
        investigation_id: str = Query(min_length=32, max_length=32),
    ) -> EventSourceResponse:
        manager = request.app.state.investigations
        with manager.lock:
            job = manager.jobs.get(investigation_id)
        if job is None:
            raise HTTPException(404, "Unknown or expired investigation")
        try:
            cursor = int(request.headers.get("last-event-id", "0"))
        except ValueError as exc:
            raise HTTPException(400, "Invalid Last-Event-ID") from exc
        with manager.lock:
            if cursor < 0 or cursor > len(job["events"]):
                raise HTTPException(400, "Last-Event-ID is outside this trace")

        async def events() -> AsyncIterator[dict[str, str]]:
            nonlocal cursor
            while not await request.is_disconnected():
                with manager.lock:
                    pending = list(job["events"][cursor:])
                    done = job["done"]
                for event in pending:
                    cursor += 1
                    yield event
                if done:
                    return
                await asyncio.sleep(0.03)

        return EventSourceResponse(events(), ping=15, headers={"Cache-Control": "no-cache"})

    @app.post("/alert", status_code=202)
    def alert(payload: dict[str, Any], request: Request) -> dict[str, object]:
        manager = request.app.state.investigations
        try:
            incoming = normalize_alerts(payload)
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from exc
        responses = []
        for item in incoming:
            case = select_case(item["case_id"]) if item["case_id"] else live_case()
            identity = uuid.uuid4().hex
            try:
                accepted, identity = manager.dedup.reserve(item["dedup_key"], identity)
            except ValueError as exc:
                raise HTTPException(429, str(exc)) from exc
            if accepted:
                try:
                    started = manager.start(case, investigation_id=identity)
                except Exception:
                    manager.dedup.release(item["dedup_key"])
                    raise
            else:
                started = {"investigation_id": identity, "stream_url": f"/investigate?investigation_id={identity}"}
            responses.append({**started, "duplicate": not accepted, "source": item["source"]})
        return {"investigations": responses}

    @app.get("/metrics")
    def metrics(request: Request) -> Response:
        with telemetry.lock:
            lines = [f"nidan_cost_inr_total {telemetry.cost_inr}", f"nidan_tokens_total {telemetry.tokens}"]
            for (kind, label), count in sorted(telemetry.counts.items()):
                lines.append(f'nidan_{kind}_total{{label="{label}"}} {count}')
            for (stage, bound), count in sorted(telemetry.duration_buckets.items()):
                le = "+Inf" if math.isinf(bound) else str(bound)
                lines.append(f'nidan_stage_duration_seconds_bucket{{stage="{stage}",le="{le}"}} {count}')
            for stage, seconds in sorted(telemetry.duration_sums.items()):
                lines.append(f'nidan_stage_duration_seconds_sum{{stage="{stage}"}} {seconds}')
                lines.append(
                    f'nidan_stage_duration_seconds_count{{stage="{stage}"}} {telemetry.counts[("stage", stage)]}'
                )
        manager = request.app.state.investigations
        with manager.lock:
            scores = manager.fixture_scores
            if scores:
                lines.append(f"nidan_fixture_reconciliation_recall {sum(scores) / len(scores)}")
            lines.append(f"nidan_active_investigations {sum(not job['done'] for job in manager.jobs.values())}")
        return Response("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    return app


app = create_app()
