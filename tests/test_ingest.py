"""On-demand replay into Prometheus, Tempo and Splunk: one shift per incident keeps the tools in sync, each
slice is sent only once its time has passed, nothing leaks the answer, and interrupted replays resume.

Every test builds a tiny RCAEval-shaped tree in a temporary folder and talks to fake HTTP servers
(httpx.MockTransport) on a fake clock: no keys, no network, no waiting.
"""

from __future__ import annotations

import base64
import gzip
import json
import ssl
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from nidan.config.settings import Settings, load_settings
from nidan.data.rcaeval import rcaeval_inventory
from nidan.ingest import records, upload
from nidan.ingest import schedule as timeline

T0 = 1705353846  # 2024-01-15 21:24:06 UTC, the start of the real RE2-OB checkoutservice_cpu case
T1 = T0 - 30 * 86400  # an earlier metrics-only case
NOW_NS = 1_764_150_017 * 10**9  # 2025-11-26 09:40:17 UTC
PARENT, CHILD = "3b2b69b0572d7428", "1e6442529bdee96e"
TRACE = "16f46b37c99b7d8c962cb8d5d65befde"
MULTI = "RE2-OB_checkoutservice_cpu_1"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture()
def rcaeval(tmp_path: Path) -> Path:
    root = tmp_path / "rcaeval"
    multi = root / "RE2-OB" / "checkoutservice_cpu" / "1"
    columns = [
        "checkoutservice_container-cpu-usage-seconds-total",
        "checkoutservice-5f8d7c9b6-x2x4k_container-cpu-usage-seconds-total",  # same series via a pod name
        "frontend_istio-latency-99",
        "gke-node-a_node-cpu-seconds-total",  # not in the allowlist
    ]
    rows = [f"{T0 + i},{i},{1000 + i},{0.02 + i / 1000},{i}" for i in range(60)]
    _write(multi / "metrics.csv", "time," + ",".join(columns) + "\n" + "\n".join(rows) + "\n")
    _write(
        multi / "logs.csv",
        "time,timestamp,container_name,message,level,req_path,error,cluster_id,log_template\n"
        f"21:24,{(T0 + 30) * 10**9 + 123456789},frontend,request started,info,/cart,,2,frontend request started\n"
        f'21:24,{(T0 + 31) * 10**9},checkoutservice-5f8d7c9b6-x2x4k,"2024-01-15 21:24:37.123 ERROR charge failed '
        'travelDate=2023-01-01 00:00:00",error,,timeout,3,checkoutservice charge failed\n',
    )
    _write(
        multi / "traces.csv",
        "time,traceID,spanID,serviceName,methodName,operationName,startTimeMillis,startTime,duration,statusCode,"
        "parentSpanID\n"
        f"21:24,{TRACE},{PARENT},checkoutservice,Charge,hipstershop.PaymentService/Charge,{(T0 + 30) * 1000 + 123},"
        f"{(T0 + 30) * 10**6 + 123456},5000,0.0,\n"
        f"21:24,{TRACE},{CHILD},paymentservice,Charge,grpc.hipstershop.PaymentService/Charge,"
        f"{(T0 + 30) * 1000 + 124},{(T0 + 30) * 10**6 + 124000},3000,14.0,{PARENT}\n",
    )
    _write(multi / "inject_time.txt", str(T0 + 20))
    single = root / "RE1-OB" / "adservice_mem" / "1"
    _write(single / "data.csv", "time,adservice_cpu,adservice_mem\n"
           + "\n".join(f"{T1 + i},{0.1 + i},{200 + i}" for i in range(30)) + "\n")
    _write(single / "inject_time.txt", str(T1 + 10))
    return root


def _catalog(root: Path) -> timeline.Catalog:
    return timeline.build_catalog(root, inventory=rcaeval_inventory(root))


def _slot(root: Path, case: str = MULTI, now_ns: int = NOW_NS) -> timeline.CaseSlot:
    return timeline.replay_slot(_catalog(root).case(case), now_ns)


def test_catalog_numbers_incidents_in_original_order_with_fixed_splunk_ids(rcaeval: Path) -> None:
    catalog = _catalog(rcaeval)

    assert [(slot.incident, slot.case_id) for slot in catalog.cases] == [
        ("INC-001", "RE1-OB_adservice_mem_1"), ("INC-002", MULTI)]
    assert catalog.case("INC-002").signals == ["metrics", "logs", "traces"]
    assert set(catalog.splunk_ids["online-boutique"]) == {"frontend", "checkoutservice"}
    assert catalog.splunk_ids == _catalog(rcaeval).splunk_ids, "the same ids every time"
    safe = json.dumps(timeline.incidents(catalog))
    assert "checkoutservice" not in safe and "RE2-OB" not in safe and "cpu" not in safe


def test_replay_starts_on_the_next_whole_minute_and_moves_the_fault_with_it(rcaeval: Path) -> None:
    slot = _slot(rcaeval)

    assert slot.slot_start_ns == 1_764_150_060 * 10**9, "09:41:00, the first whole minute at least 30 s away"
    assert slot.shift_ns % 10**9 == 0, "a whole-second shift keeps samples on whole seconds"
    assert slot.fault_start_ns == slot.slot_start_ns + 20 * 10**9
    assert slot.slot_end_ns == slot.slot_start_ns + 59 * 10**9


def test_one_shift_keeps_metrics_logs_and_traces_in_sync(rcaeval: Path) -> None:
    """The same original second in all three files lands on the same replayed second."""
    slot = _slot(rcaeval)
    target = slot.slot_start_ns + 30 * 10**9

    points = records.metric_points(slot, 15)
    events = records.log_events(slot, {"frontend": "app:frontend:prod", "checkoutservice": "app:gl-abc123:prod"})
    table = records.spans(slot)

    assert target in set(points["ts_ns"])
    assert events[0]["time_ns"] == target + 123456789
    assert int(table.loc[table["span_id"] == PARENT, "start_ns"].iloc[0]) == target + 123456000
    moved = datetime.fromtimestamp((target + 10**9) / 10**9, UTC).strftime("%Y-%m-%d %H:%M:%S") + ".123"
    assert events[1]["message"].startswith(moved), "timestamps written inside log text move too"
    assert "travelDate=2023-01-01 00:00:00" in events[1]["message"], "business dates are left alone"


def test_every_timestamp_format_in_log_text_moves_and_business_dates_stay(rcaeval: Path) -> None:
    """Formats found in RCAEval logs: ISO (Java/Go/Mongo), Redis, HTTP Date, nginx local time, Unix epoch."""
    slot = _slot(rcaeval)
    shift = slot.shift_ns // 10**9
    at = datetime.fromtimestamp(T0 + 34 + shift, UTC)  # the replayed instant of 21:24:40 UTC
    local8 = datetime.fromtimestamp(T0 + 34 + shift + 8 * 3600, UTC)  # the same instant at +08:00
    cases = {
        "1:M 15 Jan 2024 21:24:40.139 * DB saved on disk": f"1:M {at:%d %b %Y %H:%M:%S}.139 * DB saved on disk",
        "Date: Mon, 15 Jan 2024 21:24:40 GMT": f"Date: {at:%a, %d %b %Y %H:%M:%S} GMT",
        '127.0.0.6 - - [16/Jan/2024:05:24:40 +0800] "GET /" 200': f'127.0.0.6 - - [{local8:%d/%b/%Y:%H:%M:%S} +0800] '
                                                                  '"GET /" 200',
        "ts=2024-01-15T21:24:40.299983714Z caller=x": f"ts={at:%Y-%m-%dT%H:%M:%S}.299983714Z caller=x",
        '{"$date":"2024-01-16T05:24:40.157+08:00"}': f'{{"$date":"{local8:%Y-%m-%dT%H:%M:%S}.157+08:00"}}',
        '{"t":1705353880,"i":1} at 1705353880123': f'{{"t":{T0 + 34 + shift},"i":1}} at {T0 + 34 + shift}123',
    }
    today = datetime.fromtimestamp(slot.slot_start_ns / 10**9, UTC)  # the replay's own day
    cases |= {  # business dates on the incident's day (2024-01-15) move by whole days: "today" stays "today"
        "trip on Mon Jan 15 00:00:00 GMT 2024": f"trip on {today:%a %b %d} 00:00:00 GMT {today:%Y}",
        "The handle date is 2024-01-15": f"The handle date is {today:%Y-%m-%d}",
        "startup at 2024-01-15 02:00:00": f"startup at {today:%Y-%m-%d} 02:00:00",
    }
    for original, expected in cases.items():
        assert records.shift_embedded_timestamps(original, slot) == expected, original
    for business in ("travelDate=2023-01-01 00:00:00", "foods/2021-07-14/Shang", "Left ticket 1601124384",
                     "transaction_id: 17e9fe99-d358", "redis 1:M 1 Jan 2020 10:00:00", "Mon Jan 01 00:00:00 GMT 2024"):
        assert records.shift_embedded_timestamps(business, slot) == business, business


def test_metrics_are_scraped_every_15_seconds_with_prometheus_names(rcaeval: Path) -> None:
    points = records.metric_points(_slot(rcaeval), 15)

    assert set(points["name"]) == {"container_cpu_usage_seconds_total", "istio_latency_99"}
    assert len(points) == 8, "2 series x 4 samples (0, 15, 30, 45 s); pod duplicate and node metric dropped"
    cpu = points[points["name"] == "container_cpu_usage_seconds_total"]
    assert list(cpu["value"]) == [0.0, 15.0, 30.0, 45.0], "first sample of each step, not an average"


def test_every_slice_is_due_only_after_its_newest_record(rcaeval: Path) -> None:
    slot = _slot(rcaeval)
    metric = upload.metric_slices(slot)
    spans = upload.span_slices(slot)
    logs = upload.log_slices(slot, {"frontend": "a", "checkoutservice": "b"}, "main")

    assert [item.count for item in metric] == [2, 2, 2, 2], "one slice per 15-second scrape"
    assert [item.due_ns - slot.slot_start_ns for item in metric] == [15e9, 30e9, 45e9, 60e9]
    for item in metric:
        newest = max(int(point["timeUnixNano"]) for metric_ in json.loads(item.body)["resourceMetrics"][0]
                     ["scopeMetrics"][0]["metrics"] for point in metric_["gauge"]["dataPoints"])
        assert newest < item.due_ns
    assert len(spans) == 1 and spans[0].due_ns == slot.slot_start_ns + 35 * 10**9, "spans are sent once finished"
    assert [item.count for item in logs] == [2], "both log lines fall in the 30-35 s step"
    assert logs[0].due_ns == slot.slot_start_ns + 35 * 10**9


def test_no_record_sent_to_any_tool_reveals_the_case(rcaeval: Path) -> None:
    catalog = _catalog(rcaeval)
    slot = timeline.replay_slot(catalog.case(MULTI), NOW_NS)
    text = b"".join(item.body for tool in upload.TOOLS
                    for item in upload.slices(tool, slot, catalog.splunk_ids["online-boutique"])).decode()

    for leak in ("RE2-OB", "checkoutservice_cpu", "container_name", "pod_name", "log_template",
                 "frontend request started", "2024-01-15", "21:24"):
        assert leak not in text, leak


def test_splunk_events_carry_vendor_ids_not_service_names(rcaeval: Path) -> None:
    catalog = _catalog(rcaeval)
    slot = timeline.replay_slot(catalog.case(MULTI), NOW_NS)
    ids = catalog.splunk_ids["online-boutique"]
    lines = [json.loads(line) for item in upload.log_slices(slot, ids, "main") for line in item.body.split(b"\n")]

    assert {line["fields"]["service_id"] for line in lines} == set(ids.values())
    assert all(line["index"] == "main" and line["sourcetype"] == "rcaeval:log" for line in lines)
    assert lines[0]["time"] == round((slot.slot_start_ns + 30 * 10**9 + 123456789) / 10**9, 3)
    assert lines[1]["fields"]["level"] == "error" and lines[1]["fields"]["error"] == "timeout"


def test_tempo_spans_keep_ids_and_parent_links_and_mark_errors(rcaeval: Path) -> None:
    payload = json.loads(upload.span_slices(_slot(rcaeval))[0].body)
    spans = {span["spanId"]: (resource, span) for resource in payload["resourceSpans"]
             for span in resource["scopeSpans"][0]["spans"]}

    resource, child = spans[CHILD]
    assert child["traceId"] == TRACE and child["parentSpanId"] == PARENT
    assert child["status"] == {"code": 2}, "gRPC 14 (unavailable) is an error span"
    assert int(child["endTimeUnixNano"]) - int(child["startTimeUnixNano"]) == 3000 * 1000, "duration unchanged"
    assert {"key": "service.name", "value": {"stringValue": "paymentservice"}} in resource["resource"]["attributes"]
    assert "status" not in spans[PARENT][1] and "parentSpanId" not in spans[PARENT][1]


def _settings(**extra: object) -> Settings:
    return Settings(
        _env_file=None,
        **{"OTEL_EXPORTER_OTLP_ENDPOINT": "https://otlp.example/otlp",
           "OTEL_EXPORTER_OTLP_HEADERS": "Authorization=Basic%20abc"},
        splunk_hec_url="https://hec.example/services/collector/event",
        splunk_hec_token="hec-token",
        **extra,
    )


class FakeStack:
    """Fake Grafana Cloud + Splunk on a clock running 100x faster than real time, shared by all replay
    threads, so a one-minute incident replays in about 0.6 s with its timing intact."""

    def __init__(self, start_s: float, fail: dict[str, int] | None = None, speed: float = 100.0) -> None:
        self.start, self.speed, self.began = start_s, speed, time.monotonic()
        self.lock = threading.Lock()
        self.received: list[tuple[str, float, bytes]] = []
        self.fail = dict(fail or {})

    def clock(self) -> float:
        return self.start + (time.monotonic() - self.began) * self.speed

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds / self.speed)

    def handler(self, request: httpx.Request) -> httpx.Response:
        tool = {"/otlp/v1/metrics": "prometheus", "/otlp/v1/traces": "tempo"}.get(request.url.path, "splunk")
        body = request.content
        if request.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
        with self.lock:
            self.received.append((tool, self.clock(), body))
            count = sum(1 for item in self.received if item[0] == tool)
        if self.fail.get(tool) == count:
            return httpx.Response(400, text=f"{tool} refused")
        return httpx.Response(200, json={"text": "Success", "code": 0} if tool == "splunk" else {})

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))


def _run(root: Path, live: Path) -> upload.Run:
    catalog = _catalog(root)
    slot = timeline.replay_slot(catalog.case(MULTI), NOW_NS)
    return upload.new_run(slot, catalog.splunk_ids["online-boutique"], live)


def test_replay_feeds_all_three_tools_side_by_side_never_ahead_of_time(rcaeval: Path, tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(upload, "settings", _settings())
    run = _run(rcaeval, tmp_path / "live")
    run.save()
    stack = FakeStack(NOW_NS / 10**9)

    results = upload.replay(run, client=stack.client(), clock=stack.clock, sleep=stack.sleep, report=lambda _: None)

    assert results == {"prometheus": {"records": 8, "requests": 4}, "tempo": {"records": 2, "requests": 1},
                       "splunk": {"records": 2, "requests": 1}}
    assert {tool for tool, _, _ in stack.received} == {"prometheus", "tempo", "splunk"}
    first_metric = min(sent for tool, sent, _ in stack.received if tool == "prometheus")
    assert first_metric * 10**9 >= run.slot.slot_start_ns + 15 * 10**9, "the first scrape is sent after it happened"
    for tool, sent_at, body in stack.received:
        if tool == "splunk":
            newest = max(json.loads(line)["time"] for line in body.split(b"\n"))
            assert sent_at >= newest, "no log line is sent before its own timestamp"
    replays = json.loads((tmp_path / "live" / "replays.json").read_text(encoding="utf-8"))
    assert replays[0]["incident"] == "INC-002" and "case_id" not in replays[0], "agent-safe replay list"
    assert replays[0]["complete"] is True


def test_a_failing_tool_stops_all_and_resume_sends_nothing_twice(rcaeval: Path, tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(upload, "settings", _settings())
    run = _run(rcaeval, tmp_path / "live")
    run.save()
    stack = FakeStack(NOW_NS / 10**9, fail={"prometheus": 1})

    with pytest.raises(upload.UploadError, match="prometheus refused"):
        upload.replay(run, client=stack.client(), clock=stack.clock, sleep=stack.sleep, report=lambda _: None)
    # The first scrape (due at 15 s) was refused; spans and logs (due at 35 s) were never sent.
    assert run.progress("prometheus")["slices_done"] == 0
    assert [tool for tool, _, _ in stack.received] == ["prometheus"], "the other tools stopped too"
    replays = json.loads((tmp_path / "live" / "replays.json").read_text(encoding="utf-8"))
    assert replays[0]["complete"] is False, "a stopped replay is never listed as whole"

    stack.fail.clear()
    resumed = upload.Run.load(run.run_id, tmp_path / "live")
    upload.replay(resumed, client=stack.client(), clock=stack.clock, sleep=stack.sleep, report=lambda _: None)

    accepted = [(tool, body) for tool, _, body in stack.received]
    metric_bodies = [body for tool, body in accepted if tool == "prometheus"]
    assert len(metric_bodies) == 5 and len(set(metric_bodies)) == 4, "only the refused scrape is sent again"
    splunk_bodies = [body for tool, body in accepted if tool == "splunk"]
    assert len(splunk_bodies) == len(set(splunk_bodies)) == 1, "no log line is ever sent twice"
    assert all(resumed.progress(tool)["done"] for tool in upload.TOOLS)


def test_resuming_after_the_two_hour_limit_is_refused(rcaeval: Path, tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(upload, "settings", _settings())
    run = _run(rcaeval, tmp_path / "live")
    stack = FakeStack(NOW_NS / 10**9 + 3 * 3600)

    with pytest.raises(upload.UploadError, match="2-hour limit"):
        upload.replay(run, ("prometheus",), client=stack.client(), clock=stack.clock, sleep=stack.sleep,
                      report=lambda _: None)
    assert not stack.received


def test_two_replays_of_one_application_never_overlap(rcaeval: Path, tmp_path: Path) -> None:
    live = tmp_path / "live"
    _run(rcaeval, live).save()
    catalog = _catalog(rcaeval)

    clash = timeline.replay_slot(catalog.case(MULTI), NOW_NS + 2 * 60 * 10**9)
    with pytest.raises(upload.UploadError, match="occupies online-boutique"):
        upload.new_run(clash, {}, live)
    later = timeline.replay_slot(catalog.case(MULTI), NOW_NS + 8 * 60 * 10**9)
    assert upload.new_run(later, {}, live).run_id.startswith("INC-002-")


def test_splunk_respects_the_daily_cap(rcaeval: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(upload, "settings", _settings())
    run = _run(rcaeval, tmp_path / "live")
    stack = FakeStack(NOW_NS / 10**9)

    with pytest.raises(upload.UploadError, match="cap reached"):
        upload.replay(run, ("splunk",), client=stack.client(), clock=stack.clock, sleep=stack.sleep,
                      report=lambda _: None, splunk_daily_mb=0)
    assert not stack.received


def test_rejected_records_stop_the_replay_with_the_reason(rcaeval: Path, tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(upload, "settings", _settings())
    run = _run(rcaeval, tmp_path / "live")
    stack = FakeStack(NOW_NS / 10**9)
    reply = {"partialSuccess": {"rejectedSpans": 2, "errorMessage": "trace too old"}}
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=reply)))

    with pytest.raises(upload.UploadError, match="2 records rejected: trace too old"):
        upload.replay(run, ("tempo",), client=client, clock=stack.clock, sleep=stack.sleep, report=lambda _: None)


def test_prometheus_read_back_counts_samples_or_reports_no_access(rcaeval: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(upload, "settings", _settings(
        prometheus_remote_write_url="https://prom.example/api/prom/push",
        prometheus_remote_write_username="123", prometheus_remote_write_token="read-token"))
    slot = _slot(rcaeval)
    queries: list[httpx.Request] = []

    def ok(request: httpx.Request) -> httpx.Response:
        queries.append(request)
        found = "container_cpu_usage_seconds_total{" in request.url.params["query"]
        return httpx.Response(200, json={"status": "success",
                                         "data": {"result": [{"value": [0, "8"]}] if found else []}})

    assert upload.prometheus_samples(slot, httpx.Client(transport=httpx.MockTransport(ok))) == 8
    assert queries[0].url.path == "/api/prom/api/v1/query"
    assert len(queries) == len(records.METRIC_FAMILIES), "one query per metric family (names never collide)"
    assert all('{namespace="online-boutique"}' in request.url.params["query"] for request in queries)
    denied = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(401)))
    assert upload.prometheus_samples(slot, denied) is None


def test_settings_errors_name_the_bad_key_but_never_print_its_value(tmp_path: Path) -> None:
    env = tmp_path / "typo.env"
    env.write_text("NIDAN_SPLUNK_HEC_TOKKEN=super-secret-value\n", encoding="utf-8")

    with pytest.raises(ValueError) as caught:
        load_settings(_env_file=env)

    assert "nidan_splunk_hec_tokken" in str(caught.value)
    assert "super-secret-value" not in str(caught.value)
    assert caught.value.__cause__ is None and caught.value.__suppress_context__


TEST_CERT = Path(__file__).parent / "data" / "test_splunk_hec_cert.pem"
OTHER_CERT = Path(__file__).parent / "data" / "test_other_cert.pem"


def test_pinned_context_trusts_exactly_one_certificate_and_no_public_ca() -> None:
    """Splunk trials present a stock certificate naming no host; the pin replaces the host-name check."""
    context = upload.pinned_context(TEST_CERT)

    assert context.verify_mode == ssl.CERT_REQUIRED, "verification stays on"
    assert context.check_hostname is False
    assert context.verify_flags & ssl.VERIFY_X509_PARTIAL_CHAIN, "the pinned certificate is the trust anchor"
    anchors = context.get_ca_certs()
    assert len(anchors) == 1, "no public or Splunk CA is trusted, only the pinned certificate"
    assert ((("commonName", "SplunkServerDefaultCert"),) in anchors[0]["subject"])


def test_trust_splunk_pins_once_and_refuses_a_changed_certificate(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.ingest import __main__ as cli

    pinned = tmp_path / "pin.pem"
    monkeypatch.setattr(upload, "settings", _settings(splunk_hec_certificate=str(pinned)))
    monkeypatch.setattr("nidan.config.settings.settings", upload.settings)
    served = {"pem": TEST_CERT.read_text(encoding="utf-8")}
    monkeypatch.setattr(upload, "fetch_server_certificate",
                        lambda url: (served["pem"], upload.fingerprint(served["pem"])))

    assert cli.main(["trust-splunk"]) == 0
    assert upload.fingerprint(pinned.read_text(encoding="utf-8")) == upload.fingerprint(served["pem"])
    served["pem"] = OTHER_CERT.read_text(encoding="utf-8")
    assert cli.main(["trust-splunk"]) == 1, "a different certificate is never pinned silently"
    assert upload.fingerprint(pinned.read_text(encoding="utf-8")) == upload.fingerprint(TEST_CERT.read_text())
    assert cli.main(["trust-splunk", "--replace"]) == 0


def test_splunk_client_uses_the_pin_only_when_one_is_saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    used: list[Path] = []
    monkeypatch.setattr(upload, "pinned_context", lambda path: used.append(path) or ssl.create_default_context())
    monkeypatch.setattr(upload, "settings", _settings(splunk_hec_certificate=str(tmp_path / "missing.pem")))
    upload.client_for("splunk").close()
    assert not used, "no pin saved: normal public-CA verification (paid Splunk Cloud)"

    monkeypatch.setattr(upload, "settings", _settings(splunk_hec_certificate=str(TEST_CERT)))
    upload.client_for("splunk").close()
    upload.client_for("tempo").close()
    assert used == [TEST_CERT], "only Splunk is pinned; Grafana keeps public-CA verification"


def test_fingerprint_matches_openssl_format() -> None:
    assert upload.fingerprint(TEST_CERT.read_text(encoding="utf-8")) == (
        "D5:BB:A3:4B:95:9E:FF:C4:1A:DD:DF:5D:1C:C6:5F:42:E8:1C:40:A0:A5:10:7C:3C:C6:09:FD:D4:78:B6:1C:93"
    ), "same value openssl prints"


# ---------------------------------------------------------------- web UI ingestion (Ingestion tab)

def _wait(condition, seconds: float = 30.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def _manager(rcaeval: Path, live: Path, stack: FakeStack):
    from nidan.ingest.service import ReplayManager

    return ReplayManager(live, client=stack.client(), clock=stack.clock, sleep=stack.sleep, rcaeval_root=rcaeval)


def test_ui_replays_prepare_preview_play_and_report_per_tool_progress(rcaeval: Path, tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(upload, "settings", _settings())
    stack = FakeStack(NOW_NS / 10**9)
    manager = _manager(rcaeval, tmp_path / "live", stack)
    assert manager.incidents() == {"catalog_ready": False, "incidents": []}
    with pytest.raises(FileNotFoundError):
        manager.preview("INC-002")
    ready = manager.build_catalog()
    assert ready["catalog_ready"] and [row["incident"] for row in ready["incidents"]] == ["INC-001", "INC-002"]
    preview = manager.preview("INC-002")
    assert preview["tools"] == {"prometheus": {"records": 8, "requests": 4}, "tempo": {"records": 2, "requests": 1},
                                "splunk": {"records": 2, "requests": 1}}
    assert preview["fault_after_minutes"] == 0.3

    started = manager.start("INC-002", lead_seconds=30)
    assert started["state"] in {"preparing", "running"} and started["starts_in_s"] > 0
    _wait(lambda: manager.describe(started["run_id"])["state"] == "complete")
    final = manager.describe(started["run_id"])
    assert {tool: (t["sent"], t["total"], t["percent"]) for tool, t in final["tools"].items()} == {
        "prometheus": (8, 8, 100.0), "tempo": (2, 2, 100.0), "splunk": (2, 2, 100.0)}
    assert final["complete"] and not final["resumable"] and final["fault_at"]
    screen = json.dumps([ready, preview, manager.replays()])
    for leak in ("checkoutservice", "RE2-OB", "_cpu", "frontend"):
        assert leak not in screen, leak
    with pytest.raises(upload.UploadError, match="already complete"):
        manager.resume(started["run_id"])
    with pytest.raises(upload.UploadError, match="occupies"):
        manager.start("INC-002")


def test_ui_replay_stops_and_resumes_after_a_server_restart(rcaeval: Path, tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(upload, "settings", _settings())
    live = tmp_path / "live"
    slow = FakeStack(NOW_NS / 10**9, speed=1.0)  # real time: the replay is still waiting to start
    first = _manager(rcaeval, live, slow)
    first.build_catalog()
    run_id = first.start("INC-002", lead_seconds=30)["run_id"]
    _wait(lambda: first.describe(run_id)["state"] == "running")
    first.stop(run_id)
    _wait(lambda: first.describe(run_id)["state"] == "stopped")
    assert first.describe(run_id)["resumable"]
    first.shutdown()

    fast = FakeStack(NOW_NS / 10**9)  # a new server process: same files, fresh manager
    second = _manager(rcaeval, live, fast)
    assert second.describe(run_id)["state"] == "stopped"
    second.resume(run_id)
    _wait(lambda: second.describe(run_id)["state"] == "complete")
    assert sum(1 for tool, _at, _body in fast.received if tool == "prometheus") == 4, "every scrape sent once"


def test_ui_ingestion_and_investigation_endpoints(rcaeval: Path, tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from fastapi import HTTPException
    from fastapi.testclient import TestClient

    from nidan.api import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(upload, "settings", _settings())
    stack = FakeStack(NOW_NS / 10**9)
    monkeypatch.setattr(main, "ReplayManager", lambda: _manager(rcaeval, tmp_path / "live", stack))
    endpoints = {name: f"https://{name}.test/mcp" for name in ("prometheus", "splunk", "tempo")}
    monkeypatch.setattr(main, "settings", Settings(_env_file=None, mcp_endpoints=endpoints))
    started = []
    monkeypatch.setattr(main.Investigations, "start", lambda self, case: started.append(case) or {"ok": "yes"})
    with TestClient(main.create_app()) as client:
        assert client.get("/ingest/incidents").json() == {"catalog_ready": False, "incidents": []}
        assert client.get("/ingest/preview/INC-002").status_code == 409, "catalog not prepared"
        prepared = client.post("/ingest/catalog")
        assert prepared.status_code == 200 and prepared.json()["catalog_ready"], prepared.text
        assert client.get("/ingest/preview/INC-002").json()["tools"]["prometheus"]["records"] == 8
        answers = {row["incident"]: row for row in client.get("/ingest/answers").json()}
        assert answers["INC-002"] == {"incident": "INC-002", "category": "Infrastructure · CPU",
                                      "description": "CPU exhaustion injected into checkoutservice"}
        assert answers["INC-001"]["category"] == "Infrastructure · Memory"
        assert "checkoutservice" not in json.dumps(client.get("/ingest/incidents").json()), "only behind the switch"
        assert client.get("/ingest/preview/INC-9").status_code == 422
        assert client.post("/ingest/replays", json={"incident": "INC-099"}).status_code == 404
        run = client.post("/ingest/replays", json={"incident": "INC-002", "lead_seconds": 30}).json()
        _wait(lambda: client.get("/ingest/replays").json()[0]["state"] == "complete")
        assert client.post("/ingest/replays", json={"incident": "INC-002"}).status_code == 409, "overlap"
        assert client.post(f"/ingest/replays/{run['run_id']}/stop").status_code == 409, "not playing"

        assert client.post("/investigate/live", json={"namespace": "online-boutique",
                                                      "provider": "offline"}).status_code == 202
        case = started[-1]
        window = case["live_window"]
        assert window["namespace"] == "online-boutique" and window["run_id"] is None
        span = datetime.fromisoformat(window["window_end"]) - datetime.fromisoformat(window["window_start"])
        assert span.total_seconds() == 30 * 60 and case["provider_choice"] == "offline"
        assert client.post("/investigate/live", json={"namespace": "online-boutique",
                                                      "run_id": run["run_id"]}).status_code == 422
        assert client.post("/investigate", json={"case_id": "fixture-01", "provider": "offline"}).status_code == 202
        assert started[-1]["provider_choice"] == "offline"
    with pytest.raises(HTTPException) as error:
        main._operator_only(SimpleNamespace(client=SimpleNamespace(host="10.0.0.5")))
    assert error.value.status_code == 403


def _signed_in(*roles: str, page: bool = True) -> dict[str, str]:
    """Headers App Service Authentication would pass for a user holding these app roles (plus the page's own)."""
    claims = [{"typ": "name", "val": "tester"}, *({"typ": "roles", "val": role} for role in roles)]
    principal = base64.b64encode(json.dumps({"auth_typ": "aad", "claims": claims}).encode()).decode()
    return {"x-ms-client-principal": principal, "x-ms-client-principal-id": "oid-1",
            **({"x-nidan-request": "1"} if page else {})}


def test_hosted_access_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """auth_mode=appservice: sign-in required except /health and /alert; operator actions and paid runs need the
    operator role (the local-address exception no longer applies); state changes need the page's header."""
    from fastapi.testclient import TestClient

    from nidan.api import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WEBSITE_AUTH_ENABLED", "True")  # what App Service sets when its sign-in is on
    monkeypatch.setattr(main, "settings", Settings(_env_file=None, auth_mode="appservice", llm_provider="anthropic",
                                                   build_sha="abc1234"))
    started = []
    monkeypatch.setattr(main.Investigations, "start", lambda self, case: started.append(case) or {"ok": "yes"})
    viewer, operator = _signed_in("Nidan.Viewer"), _signed_in("Nidan.Operator")
    offline = {"case_id": "fixture-01", "provider": "offline"}
    with TestClient(main.create_app()) as client:
        health = client.get("/health").json()  # public, for platform health checks and the deploy pipeline
        assert health["build_sha"] == "abc1234" and health["rcaeval_cases"] == 0 and not health["catalog_ready"]
        assert health["busy"] == {"replays_playing": 0, "investigations_running": 0}

        assert client.get("/cases").status_code == 401, "not signed in"
        assert client.get("/cases", headers={"x-ms-client-principal": "not base64 json"}).status_code == 401
        assert client.get("/cases", headers=viewer).status_code == 200
        refused = client.post("/investigate", json=offline, headers=_signed_in("Nidan.Operator", page=False))
        assert refused.status_code == 403 and "Nidan page" in refused.json()["detail"], "no X-Nidan-Request"

        assert client.post("/investigate", json=offline, headers=viewer).status_code == 202, "free runs are open"
        paid = client.post("/investigate", json={"case_id": "fixture-01"}, headers=viewer)
        assert paid.status_code == 403 and "Nidan.Operator" in paid.json()["detail"]
        assert client.post("/investigate/live", json={"namespace": "online-boutique"}, headers=viewer).status_code \
            == 403
        assert client.post("/investigate", json={"case_id": "fixture-01"}, headers=operator).status_code == 202
        assert [case["provider_choice"] for case in started] == ["offline", "configured"]

        # The test client's address counts as local, which must not matter on App Service.
        assert client.get("/ingest/answers", headers=viewer).status_code == 403
        assert client.post("/ingest/catalog", headers=viewer).status_code == 403
        assert client.delete("/memory/mem-0123456789ab", headers=viewer).status_code == 403
        assert client.delete("/memory/mem-0123456789ab", headers=operator).status_code == 404, "allowed, unknown id"

        assert client.post("/alert", json={}).status_code == 404, "no alert token: webhooks disabled when hosted"

        # Deployed before App Service sign-in was switched on: a client could forge the header, so it is ignored.
        monkeypatch.delenv("WEBSITE_AUTH_ENABLED")
        assert client.get("/cases", headers=operator).status_code == 401
        assert client.get("/health").status_code == 200

    monkeypatch.setattr(main, "settings", Settings(_env_file=None, auth_mode="appservice", alert_token="s3cret"))
    with TestClient(main.create_app()) as client:
        assert client.post("/alert", json={}).status_code == 401
        assert client.post("/alert", json={}, headers={"x-nidan-alert-token": "wrong"}).status_code == 401
        accepted = client.post("/alert", json={}, headers={"x-nidan-alert-token": "s3cret"})
        assert accepted.status_code == 422, "past the token check, the empty payload itself is rejected"


def test_operator_roles_from_principal(monkeypatch: pytest.MonkeyPatch) -> None:
    from nidan.api import main

    monkeypatch.setenv("WEBSITE_AUTH_ENABLED", "True")
    assert main._principal({}) is None
    assert main._principal({"x-ms-client-principal": base64.b64encode(b"[1, 2]").decode()}) is None
    principal = main._principal(_signed_in("Nidan.Operator", "Other"))
    assert principal is not None and main._roles(principal) == {"Nidan.Operator", "Other"}
    custom = {"role_typ": "http://example/role", "claims": [{"typ": "http://example/role", "val": "Nidan.Operator"},
                                                            {"typ": "groups", "val": "Nidan.Operator.Group"}]}
    assert main._roles(custom) == {"Nidan.Operator"}


def _seeder():
    import importlib.util

    script = Path(__file__).parents[1] / "scripts" / "seed_rcaeval.py"
    spec = importlib.util.spec_from_file_location("seed_rcaeval", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_seed_rcaeval_fetches_only_manifest_files_and_verifies_them(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """The Zenodo seeder reads the archive directory and the listed members with range requests (served here
    from an in-memory zip, no network), checks CRC-32 and SHA-256, skips files already correct, and refuses a
    file whose hash differs from the frozen manifest."""
    import hashlib
    import io
    import zipfile

    seeder = _seeder()
    monkeypatch.setattr(seeder, "_MIN_INTERVAL_S", 0.0)
    metrics, inject = b"time,svc_cpu\n" + b"1,0.5\n" * 5000, b"1700000000"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("TEST-OB/svc_cpu/1/data.csv", metrics, compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("TEST-OB/svc_cpu/1/inject_time.txt", inject, compress_type=zipfile.ZIP_STORED)
        archive.writestr("TEST-OB/svc_cpu/1/extra_not_in_manifest.csv", b"x" * 100)
    blob = buffer.getvalue()
    requests = []

    def serve(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/records/14590730/files/TEST-OB.zip/content"
        first, last = (int(part) for part in request.headers["range"].removeprefix("bytes=").split("-"))
        requests.append((first, last))
        return httpx.Response(206, content=blob[first:last + 1],
                              headers={"content-range": f"bytes {first}-{min(last, len(blob) - 1)}/{len(blob)}"})

    files = [{"name": "data.csv", "bytes": len(metrics), "sha256": hashlib.sha256(metrics).hexdigest()},
             {"name": "inject_time.txt", "bytes": len(inject), "sha256": hashlib.sha256(inject).hexdigest()}]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"cases": [{"directory": "TEST-OB/svc_cpu/1", "files": files}]}))
    zenodo = seeder.Zenodo(httpx.Client(transport=httpx.MockTransport(serve)))
    out = tmp_path / "rcaeval"

    counts = seeder.seed(manifest, out, zenodo)
    assert counts["fetched"] == 2 and counts["already_present"] == 0 and counts["cases"] == 1
    assert (out / "TEST-OB/svc_cpu/1/data.csv").read_bytes() == metrics
    assert (out / "TEST-OB/svc_cpu/1/inject_time.txt").read_bytes() == inject
    assert not (out / "TEST-OB/svc_cpu/1/extra_not_in_manifest.csv").exists(), "only manifest files"
    assert sum(last - first + 1 for first, last in requests) < len(blob) * 3, "no whole-archive downloads"

    assert seeder.seed(manifest, out, zenodo)["already_present"] == 2, "correct files are not fetched again"

    (out / "TEST-OB/svc_cpu/1/data.csv").unlink()
    files[0]["sha256"] = "0" * 64
    manifest.write_text(json.dumps({"cases": [{"directory": "TEST-OB/svc_cpu/1", "files": files}]}))
    with pytest.raises(seeder.SeedError, match="SHA-256"):
        seeder.seed(manifest, out, zenodo)
    assert not (out / "TEST-OB/svc_cpu/1/data.csv").exists(), "a mismatching file is not left behind"
