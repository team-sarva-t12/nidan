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

from nidan.access.live_tools import PrometheusHTTP
from nidan.access.mcp import MCPClient
from nidan.agent.graph import build_investigation_graph, telemetry
from nidan.agent.llm import OfflineProvider, build_provider
from nidan.api.alerts import AlertDeduplicator, normalize_alerts
from nidan.config.settings import settings
from nidan.data.fixtures import load_fixture_suite
from nidan.data.rcaeval import rcaeval_inventory, load_rcaeval_suite
from nidan.eval.runner import save_run
from nidan.eval.scoring import score_case
from nidan.ingest import upload
from nidan.ingest.service import ReplayManager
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

    @model_validator(mode="after")
    def _one_target(self) -> LiveInvestigationRequest:
        if self.run_id and self.namespace:
            raise ValueError("give a replay run_id or an application namespace, not both")
        return self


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
                        url, headers=headers, reviewed_tools=settings.mcp_reviewed_tools.get(name, ())
                    )
                case["mcp_clients"] = clients
                if "prometheus" not in clients:
                    prometheus_http = PrometheusHTTP.from_settings()
                    if prometheus_http is not None:
                        case["prometheus_http"] = prometheus_http
            case["trace_id"] = identity
            provider = OfflineProvider() if case.get("provider_choice") == "offline" else build_provider()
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
            for key in ("live_window", "live_backends"):  # what a live investigation read, and from where
                if case.get(key):
                    record[key] = case[key]
            path = save_run(record)
            self._emit(
                job, "complete", {"verdict": verdict.model_dump(mode="json"), "metrics": metrics, "record": str(path)}
            )
        except Exception as exc:  # noqa: BLE001 -- isolate background jobs and always emit a terminal event
            _LOG.error("investigation_failed", investigation_id=identity, error_type=type(exc).__name__)
            self._emit(
                job, "failed", {"error": type(exc).__name__, "message": "Investigation failed; inspect server logs."}
            )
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

    def live_case(run_id: str | None = None, namespace: str | None = None) -> dict[str, object]:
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
            start = end - timedelta(minutes=settings.live_window_minutes)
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
        case = live_case(body.run_id if body else None, body.namespace if body else None)
        case["provider_choice"] = body.provider if body else "configured"
        return request.app.state.investigations.start(case)

    # ------------------------------------------------------------ ingestion (Ingestion tab of the page)

    @app.get("/ingest/incidents")
    def ingest_incidents(request: Request) -> object:
        return request.app.state.replays.incidents()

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
