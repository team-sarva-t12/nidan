# Nidan

Agentic root cause analysis across siloed enterprise observability tools. Capstone project, Team SARVA (T-12),
AI/ML in Practice, ePGD, IIT Bombay.

| Team member | Area |
|---|---|
| Vaibhav Jain (Team Representative) | Agent and verification |
| Ritu Johri | Access layer and live tools |
| Soumyadeep Barman | Signal, data and live ingestion |
| Sachin Mittal | Knowledge and retrieval |
| Santhosha Nayak | Evaluation and platform |

Incidents get investigated across vendor tools that share no schema and no entity identifiers. Live, Nidan reads
Prometheus metrics, Tempo traces and Splunk logs (Grafana Cloud and Splunk Cloud), where the same service carries a
different name in each tool. Nidan's agent reasons over observations it gathers through read-only tools, one vendor
namespace per tool. It reconciles identifiers across vendors from evidence. Deterministic code checks detection,
citations, identity links and proposed remediations. Offline evaluation (fixtures and the RCAEval benchmark) simulates
the same fragmentation with generated identifiers for a log, an APM-style and a user-experience namespace.

> **Design thesis:** the model reads and reasons; deterministic code verifies anything where being wrong is expensive.

Development follows the team's Implementation Baseline (v1.0): fixed module layout, frozen domain contracts, an
approved dependency stack, and deterministic verification.

## Status

- The system runs end to end **offline**: on generated fixtures and on the RCAEval benchmark, using the deterministic
  rule-based provider. No API key or network is needed.
- With a **hosted model** (Claude Sonnet 5.5 through the Anthropic API) it investigates fixtures, benchmark cases and
  **live** incidents replayed into Grafana Cloud Prometheus and Tempo and Splunk Cloud, read through the vendors' MCP
  servers and query APIs.
- It is **deployed** as a container on Azure App Service behind Microsoft Entra ID sign-in, with infrastructure in
  Bicep and CI/CD in GitHub Actions (see "Deploying to Azure").

## For evaluators: start here

**1. The deployed application** — https://app-nidan-prod-6hiux.azurewebsites.net/ (sign in with the evaluator account
shared with the submission; `/health` is public).

1. *Investigation* tab: describe a problem in plain words (e.g. "something is wrong in online-boutique"), or pick a
   completed replay window under *Live target*, choose the model (*Offline*, free, or *Hosted*, Claude Sonnet 5.5) and
   click *Investigate*.
2. Watch the 16 stages stream in, then read the diagnosis, verified and unverified claims, identity map and the
   proposed remediation with its validation checks.
3. *Ingestion* tab (Operator role): replay a benchmark incident into Prometheus, Tempo and Splunk as if it were
   happening now; *Verify* reads Prometheus back.
4. *Test RAG (retrieval-augmented generation).*
   - **Runbook retrieval:** after any investigation, open *Inspect stage data* on the **retrieve** stage: the query built
     from the evidence (log signatures and anomalous metrics) and the application's runbooks it retrieved, each with an
     opaque id and a score.
   - **Grounded remediation:** in the result, the remediation's validation shows *"proposal follows a retrieved
     procedure for this service and action"*: a fix is accepted only if it follows a retrieved runbook.
   - **Incident memory** (Hosted model, Operator role): after a hosted investigation of a completed replay window, click
     *Confirm root cause* (service and fault) → investigate the same window again with **Use confirmed past incidents**
     ticked → the result shows **"Similar past incident retrieved (1): Confirmed past incident …"**, and the memory
     document appears in the retrieve stage data.

> **RAG in Nidan, in one line:** retrieval grounds every proposed fix in a retrieved procedure, and a person-confirmed
> diagnosis becomes a postmortem that a recurring incident retrieves. Only hosted-model diagnoses confirmed by a person
> are remembered, so a wrong answer can never anchor later investigations.

**2. Run it locally in five minutes, without any key or network access**

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest -q tests              # 397 tests, about one minute
python -m uvicorn nidan.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open http://127.0.0.1:8000, choose source *Fixtures*, a case (e.g. `fixture-01`), model *Offline*, and click
*Investigate*. With no `.env` file the server uses the free offline reasoner.

**3. Where to read more** — the final report and slides submitted with this code; "Repository layout" and "Key files"
below; each feature's section in this README.

## Dependencies and environment setup

- **Python 3.11** (tested with 3.11; the container uses `python:3.11.18-slim-bookworm`).
- `requirements.txt`: the pinned core stack — LangGraph (agent state machine), pydantic and pydantic-settings (models
  and configuration), pandas and numpy (telemetry), rank-bm25 (retrieval), httpx (MCP and HTTPS clients), FastAPI,
  uvicorn and sse-starlette (API and live streaming), structlog (logs), pytest and ruff (tests and lint).
- `requirements-hosted.txt`: the core stack plus the model SDKs (`anthropic`, `openai`), needed only for hosted-model
  runs.
- **Configuration**: every setting is a `NIDAN_*` environment variable, documented in `.env.example`. Copy it to `.env`
  and fill in only what a feature needs. **Never commit `.env`.**

| Feature | What it needs |
|---|---|
| Tests, offline investigations, fixture and benchmark evaluation | Nothing beyond `requirements.txt` (benchmark: the RCAEval data, see below) |
| Hosted-model investigations | `requirements-hosted.txt`; `NIDAN_LLM_PROVIDER=anthropic`, `NIDAN_LLM_MODEL`, `NIDAN_LLM_MODEL_VERSION`, `NIDAN_ANTHROPIC_API_KEY`, `NIDAN_TOKEN_PRICING`, `NIDAN_USD_TO_INR` |
| Live investigation | Grafana Cloud (Prometheus read token, Tempo MCP endpoint) and Splunk Cloud (MCP Server app): `NIDAN_MCP_ENDPOINTS`, `NIDAN_MCP_HEADERS`, `NIDAN_MCP_REVIEWED_TOOLS`, `NIDAN_PROMETHEUS_READ_TOKEN`, `NIDAN_PROMETHEUS_REMOTE_WRITE_*` |
| Replaying incidents (ingestion) | `OTEL_EXPORTER_OTLP_*`, `NIDAN_PROMETHEUS_REMOTE_WRITE_*`, `NIDAN_SPLUNK_HEC_*` |
| Agent tracing | Langfuse: `NIDAN_LANGFUSE_ENDPOINT`, `NIDAN_LANGFUSE_PUBLIC_KEY`, `NIDAN_LANGFUSE_SECRET_KEY` |
| Deployment | An Azure subscription and GitHub Actions (see "Deploying to Azure") |

Docker alternative: `docker compose -f docker/docker-compose.yml up` runs the API (port 8000) with a local Prometheus
(9090) and a Grafana dashboard (3001) charting Nidan's own `/metrics`.

## Testing

```bash
python -m pytest -q tests                       # 397 tests: no keys, no network, no downloads
python -m ruff check nidan tests scripts        # lint (line length 120)
```

| File | What it tests |
|---|---|
| `tests/test_core.py` | Settings and fingerprints, anomaly detection, log templating, retrieval and decoys, validators, scoring, cache, runner, gate |
| `tests/test_agent.py` | Tool namespaces and registry, every reasoning stage with fake model replies (valid, invalid, malformed), graph routing, providers, API streaming |
| `tests/test_live_layer.py` | MCP protocol, query builders and validators (including injection), live tools against fake Prometheus, Tempo and Splunk servers, incident reports, memory, access control |
| `tests/test_ingest.py` | Incident catalog, time shifting, no answer leakage, OTLP and Splunk payloads, certificate pinning, replay control, Zenodo seeding |

Testing the running application:

```bash
curl http://127.0.0.1:8000/health                       # status, build, data readiness
curl -X POST http://127.0.0.1:8000/investigate -H 'Content-Type: application/json' \
     -d '{"case_id": "fixture-01", "provider": "offline"}'   # returns an investigation id and a stream URL
curl -N "http://127.0.0.1:8000/investigate?investigation_id=<id>"   # live stage events (server-sent events)
```

The full live test (replay an incident, investigate it through the real tools, check Langfuse) follows the steps in
"Replay RCAEval incidents into the live stack" and "Web page" below. GitHub Actions runs the lint, the tests, an image
build with a `/health` check and a secret scan on every pull request.

## Running evaluations

All configuration comes from `NIDAN_*` environment variables (see `.env.example`). Code never reads `os.environ`
directly.

```bash
# One offline arm over the 12 fixture cases (written to data/runs/)
NIDAN_LLM_PROVIDER=offline NIDAN_JUDGE_SAMPLE_RATE=0 NIDAN_CACHE_ENABLED=false \
  python -m nidan.eval.runner --name local

# The full one-variable-per-arm fixture matrix
NIDAN_LLM_PROVIDER=offline NIDAN_JUDGE_SAMPLE_RATE=0 bash scripts/run_ablations.sh

# Compare two runs (warns when more than one setting differs)
python -m nidan.eval.compare data/runs/<a>.json data/runs/<b>.json

# CI regression gate against the committed reference
python scripts/check_gate.py data/runs/<run>.json --baseline data/baseline.json
```

## Hosted models (real LLM)

The reasoning model is chosen entirely in `.env`; switching provider, endpoint or model needs no code change.

```bash
python -m pip install -r requirements-hosted.txt
cp .env.example .env        # then edit .env (never commit it)
```

| Setting | Meaning |
|---|---|
| `NIDAN_LLM_PROVIDER` | `offline` (free, rule-based), `openai` (OpenAI or any OpenAI-compatible endpoint), `anthropic`, or `auto` |
| `NIDAN_OPENAI_BASE_URL` | Optional OpenAI-compatible endpoint (e.g. a course proxy); empty = api.openai.com |
| `NIDAN_LLM_MODEL` | The model name to **request** (may be an alias such as `gpt-4o-mini`) |
| `NIDAN_LLM_MODEL_VERSION` | The exact model id every reply must **report** (e.g. `gpt-4o-mini-2024-07-18`, `claude-sonnet-5-5`); any other reply fails the case |
| `NIDAN_TOKEN_PRICING`, `NIDAN_USD_TO_INR` | Per-million-token USD prices per snapshot and a fixed FX rate; hosted runs refuse to start without them |
| `NIDAN_LLM_EFFORT`, `NIDAN_LLM_THINKING` | Claude only: effort level and thinking mode (Claude models take no temperature) |
| `NIDAN_PROMPT_COMPACT` | Shorten observations in prompts (logs grouped, metric series sampled); full evidence is still verified |

Smoke test against the configured model (fixtures, then five development benchmark cases):

```bash
NIDAN_CACHE_ENABLED=false python -m nidan.eval.runner --name smoke-fixtures
NIDAN_CACHE_ENABLED=false NIDAN_DATA_SOURCE=rcaeval NIDAN_BENCHMARK_PARTITION=development   python -m nidan.eval.runner --name smoke-dev --limit 5   --manifest data/runs/20261019T153938887769Z-1bdd49a447c2.json --case-directory data/rcaeval
```

Each run record lists `models_used`, per-case `reasoning_errors` (malformed replies) and per-stage tokens and
cost. Tests never read `.env` and never call a model.

## Tracing (Langfuse)

Set `NIDAN_LANGFUSE_ENDPOINT`, `NIDAN_LANGFUSE_PUBLIC_KEY` and `NIDAN_LANGFUSE_SECRET_KEY` in `.env` and every
investigation is sent to Langfuse as one trace: the case at the root, one span per graph stage, and under each stage
its LLM calls (model, tokens, cost in USD) and tool calls. Each evaluation run is one Langfuse session named after
`--name`, tagged with the run name, data source and provider, and carrying the arm's settings as metadata. A trace is
named `<incident> | <HH:MM> IST | <DD-MM-YYYY>` (the application when no replay matches, the case id for local cases);
the case id stays in the trace metadata.

On a live investigation every request Nidan actually sends to a vendor appears as a child span of the agent tool that
made it, named `<backend> · <operation>`: for example `splunk · splunk_run_query`, `tempo · traceql-search` or
`prometheus · GET /api/v1/query_range`. Each carries its transport (MCP or HTTPS), duration, response size and success
or error; the query sent and a response excerpt are added when live tool data capture is on (below). The server console
logs the same as `vendor_call` lines, next to one `tool_call` line per agent tool call.

By default no prompt, reply, or tool input/output content is sent. `NIDAN_LANGFUSE_CAPTURE_CONTENT=truncated` or `full`
controls LLM prompt/reply capture. Separately, `NIDAN_LANGFUSE_CAPTURE_LIVE_TOOL_DATA=true` opts live investigations
into exporting serialized tool arguments and returned observations on their respective tool spans; fixture and
benchmark tool payloads are never captured. Live tool input/output is truncated to `NIDAN_LANGFUSE_CONTENT_CHARS`
unless the content mode is `full`. Live telemetry can contain sensitive data, so enable this only when the Langfuse
project's access and retention controls are appropriate. Traces are sent once per case over OpenTelemetry (OTLP/HTTP),
and an export failure is logged but never changes a result. Tests never send traces.

## Benchmark data (RCAEval)

The RCAEval telemetry (about 1.8 GB) is **not stored in git**: several files exceed GitHub's 100 MB limit.

1. Fetch exactly the 87 frozen cases from the RCAEval record on Zenodo (14590730, CC-BY-4.0):
   `python scripts/seed_rcaeval.py --out data/rcaeval`. It reads only the needed files out of the archives (range
   requests, a few hundred MB rather than 4.8 GB) and checks each against the frozen manifest's SHA-256.
   Or download the RE1, RE2 and RE3 datasets from the RCAEval benchmark project (github.com/phamquiluan/RCAEval).
2. Files live under `data/rcaeval/`, keeping the original file names. For example:
   `data/rcaeval/RE1-OB/adservice_cpu/1/data.csv` and `data/rcaeval/RE2-OB/checkoutservice_cpu/1/{metrics,logs,traces}.csv`.
3. Run the frozen 30-case evaluation matrix. The manifest checks every file's SHA-256 before anything runs:

```bash
NIDAN_LLM_PROVIDER=offline NIDAN_DATA_SOURCE=rcaeval NIDAN_JUDGE_SAMPLE_RATE=0 NIDAN_CACHE_ENABLED=false \
NIDAN_BENCHMARK_PARTITION=evaluation \
  python -m nidan.eval.runner --name evaluation --matrix \
  --manifest data/runs/20261019T153938887769Z-1bdd49a447c2.json --case-directory data/rcaeval
```

Use `NIDAN_BENCHMARK_PARTITION=development` for tuning. Never tune on the evaluation partition.

### Replay RCAEval incidents into the live stack (Prometheus, Tempo, Splunk)

`python -m nidan.ingest` replays one RCAEval incident at a time, on demand, into Grafana Cloud Prometheus
(metrics), Grafana Cloud Tempo (traces) and Splunk (logs), as if it were happening now, so the agent can
investigate it through live tools.

- **Why replay, not bulk load.** Grafana Cloud's Prometheus accepts samples at most 2 hours old and Tempo indexes
  traces by arrival time, so RCAEval's 2023-2024 history cannot be loaded into the past.
- **One shift per incident.** Every timestamp of the incident, in every file and inside log text, moves by the same
  amount (replay start minus original start), so the three tools agree exactly.
- **Live timing.** Metrics go out as one 15-second scrape at a time, spans and log lines every 5 seconds, each slice
  only once its time has passed. The three tools run side by side; if one fails, all stop.
- **Nothing reveals the answer.** No label, field or attribute names the case (the folder is the root cause and
  fault). Private files (`data/live/catalog.json`, `data/live/runs/`) are git-ignored; agents use
  `data/live/incidents.json` and `data/live/replays.json`.
- **Within free limits.** 25 metric families (about 1,100 series over all applications, under the 10,000 cap);
  Splunk stops at `--splunk-daily-mb` per day. Two replays of one application are kept at least 6 minutes apart.
- **Splunk Cloud trial TLS.** Trial HEC (port 8088) serves Splunk's stock self-signed certificate. `trust-splunk`
  pins that exact certificate (not Splunk's shared CA, whose key ships with every Splunk download); uploads then
  accept it and nothing else, and stop with a warning if it ever changes.

Settings (in `.env`; all are excluded from run fingerprints):

```dotenv
OTEL_EXPORTER_OTLP_ENDPOINT=https://otlp-gateway-prod-<region>.grafana.net/otlp   # metrics and traces
OTEL_EXPORTER_OTLP_HEADERS=Authorization=Basic%20<base64 of instance-id:token>
NIDAN_PROMETHEUS_REMOTE_WRITE_URL=https://prometheus-prod-<n>-<region>.grafana.net/api/prom/push  # read-back
NIDAN_PROMETHEUS_REMOTE_WRITE_USERNAME=<Prometheus instance id>
NIDAN_PROMETHEUS_REMOTE_WRITE_TOKEN=<token>
NIDAN_SPLUNK_HEC_URL=https://prd-p-<id>.splunkcloud.com:8088/services/collector/event   # Splunk Cloud trial
NIDAN_SPLUNK_HEC_TOKEN=<HEC token>
NIDAN_SPLUNK_INDEX=main
```

```bash
python -m nidan.ingest catalog                     # once: number the incidents INC-001..INC-087
python -m nidan.ingest trust-splunk                # Splunk Cloud trial only: pin its HEC certificate
python -m nidan.ingest replay INC-076 --dry-run    # what would be sent, and when; sends nothing
python -m nidan.ingest replay INC-076              # play it live now (24 minutes); Ctrl+C stops
python -m nidan.ingest replay --resume <run-id>    # continue within ~2 hours of stopping
python -m nidan.ingest status
python -m nidan.ingest verify <run-id> --show-queries
```

### Investigating a replay through live MCP tools

A live investigation can be pinned to one **completed** replay: every live query then reads that replay's
application (`namespace`) over its absolute time window, so a replayed incident can be investigated at any time
while the tools retain it (14 days on the free tiers), not only while it plays.

```bash
curl http://127.0.0.1:8000/replays                                   # completed replays, newest first
curl -X POST http://127.0.0.1:8000/investigate/live \
     -H 'Content-Type: application/json' -d '{"run_id": "INC-076-20261126T1322"}'
```

Without a `run_id`, live tools read the last `NIDAN_LIVE_WINDOW_MINUTES` of `NIDAN_LIVE_SCOPE`, as for a real alert.

**Splunk** is read through Splunk's official MCP Server app (Splunkbase 7931), reached on Splunk Cloud through
Splunk Web (`/en-US/splunkd/__raw/services/mcp`, port 443). Its search tool, `splunk_run_query`, runs any SPL, so
Splunk marks it destructive and Nidan refuses it unless it is listed in `NIDAN_MCP_REVIEWED_TOOLS`. Nidan then sends
it only two read queries that its own code builds and checks (`validate_spl`): a `tstats` count of `service_id`s
(the entity listing) and a capped, newest-first read of one `service_id`, both limited to `NIDAN_SPLUNK_INDEX`, the
replay's namespace and its window. Use a Splunk user whose role can only search that index.

**Tempo** is read through Grafana Cloud Traces' own MCP server, with nothing to run: the stack's Tempo URL plus
`/api/mcp` (e.g. `https://<stack>.grafana.net/tempo/api/mcp`), Basic auth with the Tempo instance id and an
access-policy token scoped `traces:read`. Its tools are all read-only. Its `get-attribute-values` takes no time range,
so Nidan lists services and operations by counting spans over the replay window (`traceql-metrics-instant`).

```dotenv
"tempo":"https://<stack>.grafana.net/tempo/api/mcp"                            # in NIDAN_MCP_ENDPOINTS
"tempo":{"Authorization":"Basic <base64 of tempo-instance-id:token>"}          # in NIDAN_MCP_HEADERS
```

**Prometheus** has no token-based hosted MCP server (Grafana's hosted `mcp.grafana.com` needs a browser sign-in), so by
default Nidan's Prometheus tools read Grafana Cloud's **Prometheus query API over HTTPS**: two fixed GET requests (a
range query over the window, and the `service` label values), Basic auth with the instance id
(`NIDAN_PROMETHEUS_REMOTE_WRITE_USERNAME`) and an access-policy token scoped **`metrics:read`**. The agent still only
calls its tools. This is used whenever no `prometheus` MCP endpoint is configured:

```dotenv
NIDAN_PROMETHEUS_READ_TOKEN=<access-policy token, scope metrics:read>
```

Alternatively, Prometheus can be read through Grafana's official MCP server, `mcp-grafana` (pinned to 2.3.0; it also
serves Tempo), with a **Viewer** service-account token in read-only mode, as a container or the single
`mcp-grafana.exe` from its GitHub release:

```bash
docker run --rm -p 127.0.0.1:8001:8000 \
  -e GRAFANA_URL=https://<stack>.grafana.net -e GRAFANA_SERVICE_ACCOUNT_TOKEN=<viewer token> \
  -e MCP_GRAFANA_SERVER_TOKEN=<a random secret Nidan sends> \
  grafana/mcp-grafana:2.3.0 --transport streamable-http --address 0.0.0.0:8000 \
  --allowed-hosts localhost:8001,127.0.0.1:8001 --disable-write
```

```dotenv
NIDAN_MCP_ENDPOINTS={"prometheus":"http://127.0.0.1:8001/mcp","tempo":"https://<stack>.grafana.net/tempo/api/mcp","splunk":"https://prd-p-<id>.splunkcloud.com/en-US/splunkd/__raw/services/mcp"}
NIDAN_MCP_HEADERS={"prometheus":{"Authorization":"Bearer <the random secret>"},"tempo":{"Authorization":"Basic <base64 of tempo-instance-id:token>"},"splunk":{"Authorization":"Bearer <Splunk MCP token>"}}
NIDAN_MCP_REVIEWED_TOOLS={"splunk":["splunk_run_query"]}
# Grafana Cloud's provisioned datasources; change if yours differ (Connections > Data sources shows the UID)
# NIDAN_LIVE_PROMETHEUS_DATASOURCE_UID=grafanacloud-prom
# NIDAN_LIVE_TEMPO_DATASOURCE_UID=grafanacloud-traces
```

- **Metrics:** `query_prometheus` runs the configured metric (`NIDAN_LIVE_METRIC`) for the replay's namespace as a
  range query over its window at the replay's 15-second scrape step; Nidan's own detector finds the anomalies.
  `list_prometheus_label_values` lists the `service` labels: Prometheus is the **anchor**, whose names are canonical.
- **Tempo takes Dynatrace's role.** With endpoints for Prometheus, Splunk and Tempo only (no Dynatrace), the live
  stack has no Dynatrace and no experience tool. Tempo is then a vendor namespace in its own ids (its
  `service.name`, e.g. `frontendservice` where Prometheus says `frontend`): `list_entities backend=tempo` lists them,
  `get_entity_details` shows a service's span operations, and `query_metric` reads TraceQL metrics (p99 span latency
  and error rate). Reconciliation links Tempo and Splunk ids to the Prometheus names from evidence; no vendor's
  display name is taken as a canonical service.
- **Call graph:** `mcp-grafana` has no service-graph tool, so `get_service_topology` searches the window's traces,
  fetches up to `NIDAN_LIVE_TOPOLOGY_TRACES` (30) of them, and counts caller-to-callee calls between services. The
  sample size is recorded in each topology observation.

## Web page (ingestion and investigation)

**Windows:** double-click **`Start Nidan.bat`**. It starts the server on this computer only (`127.0.0.1:8000`) and
opens the page; close its window to stop. It uses the Python named in a one-line, git-ignored `.nidan-python` file
(the full path to `python.exe`), else `.venv`, else `python`. Elsewhere:

```bash
python -m uvicorn nidan.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Everything else is done from the page:

- **Ingestion tab.** *Prepare catalog* (once), then pick an incident, *Preview & replay* (what each tool will receive
  and when the fault starts), *Start replay* (with a confirmation: it writes to Prometheus, Tempo and Splunk). Each
  replay shows its timeline and **per-tool progress in %** (Prometheus, Tempo, Splunk), *Stop* / *Resume* (within about
  2 hours), *Verify* (reads Prometheus back), and buttons that hand it to the Investigation tab. Replays run inside the
  server; closing the server stops them where they are. Ingestion actions are accepted only from this computer.
  The list shows recent ingestion only: replays whose window ended in the last 6 hours. A completed replay stays
  investigable for 7 days under the Live target's *Earlier replay windows* (its data is still in Prometheus, Tempo
  and Splunk, so no re-ingestion is needed); after that it moves to `data/live/replays-archive.json` (nothing is
  deleted) and is re-run instead.
- **Investigation tab.** *Live backends* (the default source) with a **live target**: an application's last
  `NIDAN_LIVE_WINDOW_MINUTES` up to now (as a real alert; run it after the fault time while the replay plays), or a
  completed replay's whole window (newest first). Whatever was chosen on the Ingestion tab is pre-selected; the last
  target you picked is remembered in this browser across reloads and restarts. With nothing chosen, the default is a
  detected incident, else the newest completed replay window, else "Live now". The **reasoning model** is chosen per
  run: *Offline · rule-based (free)*, the default, or *Hosted · model set in .env (paid)*.
- **Empty windows stop early.** If a live window holds no telemetry at all (Prometheus returns no samples and Tempo no
  traces), the investigation abstains at once with *"No telemetry was found for … between … UTC"* and never calls the
  model, so nothing is spent. Live investigations search only the investigated application's runbooks (plus incident
  memory).
- **Abstentions show their lead.** When the leading candidate's confidence is below `NIDAN_ABSTENTION_THRESHOLD`
  (0.45), the published diagnosis abstains; the page then also shows that candidate and the others with their
  confidence, marked "Not published", and labels any remediation as being for the tentative candidate only.
- **Splunk log reads** return failure-like lines (exception, error, traceback, panic, fatal) before routine ones and
  cut each line to 1,000 characters, so a chatty service's read fits the MCP response limit and keeps its exceptions.
- **Answer key.** *Show answer key* on the catalog adds each incident's category (Infrastructure · CPU / Memory /
  Disk, Network · Delay / Packet loss, Code · Broken method / Exception / Startup failure) and a one-line
  description. Off by default so live tests stay blind; it is read from the private catalog and never reaches a
  tool or the agent.
- **Incident memory.** After a live investigation, *Confirm root cause* stores a short postmortem (confirmed service
  and fault, observed symptoms, log signatures, remediation) in `data/memory/` (git-ignored). Live investigations with
  *Use confirmed past incidents* ticked retrieve these postmortems beside the runbooks, so a recurring incident finds
  its earlier confirmed one ("Similar past incident retrieved" in the diagnosis). Nothing is stored without
  confirmation; fixture and benchmark runs never read memory. Entries can be deleted from the page.
- **Report an incident** (Investigation tab, top). Describe the problem in your own words, e.g. *"go and check the CPU
  issue"*, *"checkout is slow"*, *"errors in sock-shop for the last 20 minutes"*. Nidan reads the symptoms (CPU, memory,
  disk, latency, network, errors, traffic), any application or service named, and a time window (10-120 min), then
  scans each application's live telemetry for matching anomalies (failed Tempo spans for errors) and investigates the
  strongest match; other matches are offered. Text about anything else (other companies' outages, news and world
  events, personal devices, chit-chat, or mostly unfamiliar words such as "Pulwama incident") gets *"This request is
  out of context for Nidan and can't be processed. Please reach out to technical support."* unless it names one of our
  applications or services; a vague report ("there is an issue") is asked what and where; a change request
  ("restart X") is refused, since Nidan never changes a system. The report only routes the investigation: it is saved in
  the run record but never sent to the reasoning model. `POST /intake` does the same from the API.
- **Detected in the last 30 min.** The Live target list starts with applications showing incident signals now
  (`GET /live/recent`); *↻ Scan for incidents now* refreshes it.
- **Live metrics.** Live triage reads every replayed metric family (CPU, memory, disk I/O, network, latency, errors),
  one Prometheus query per family, so non-CPU faults can be found live.

API endpoints: `/health`, `/cases`, `POST /investigate`, `POST /investigate/live` (`run_id` or `namespace`, plus
`provider`), `GET /replays`, `/ingest/incidents`, `POST /ingest/catalog`, `/ingest/preview/{incident}`,
`/ingest/replays` (`GET`; `POST` to start), `POST /ingest/replays/{run_id}/stop|resume|verify`, `POST /alert` and
`/metrics`. `docker/docker-compose.yml` runs the API with Prometheus and Grafana. On Azure (`NIDAN_AUTH_MODE=appservice`)
every endpoint except `/health` and `/alert` needs a signed-in user; see "Deploying to Azure".

## Deploying to Azure

Nidan runs as one container on Azure App Service (Linux B2, Central India) behind App Service Authentication
(Microsoft Entra ID). `/app/data` is an Azure Files share holding the RCAEval cases and all application state.
Secrets come from Key Vault; the image comes from Azure Container Registry; GitHub Actions signs in to Azure with
OIDC, so GitHub stores no secrets. Everything is operated from the GitHub Actions tab and the Azure portal.

The organisation is on **GitHub Free**: a private repository has no required reviewers and no branch protection.
So merging to `main` is the approval for a deployment, infrastructure changes are previewed and applied in two
deliberate runs, and the team rule is to change `main` only through reviewed pull requests whose CI is green.

| Workflow | When | What |
|---|---|---|
| `ci.yml` | Every pull request to `main`; called by `deploy.yml` | Ruff, tests, image build + `/health` check, secret scan (gitleaks) |
| `deploy.yml` | Every merge to `main`; by hand with `image_tag` to roll back | CI, build and push `nidan:<commit>`, switch image, verify `/health`, automatic rollback |
| `seed-data.yml` | By hand | Fetch the 87 RCAEval cases from Zenodo, verify every SHA-256, upload to the share |
| `infra.yml` | Pull requests touching `infra/`; by hand with mode `preview` or `apply` | Compile and lint Bicep; what-if preview; `apply` makes the changes |

### Roles on the hosted app

Users must be assigned to the `nidan-web` enterprise application. `Nidan.Viewer` (or any assigned user) can open
the page, run offline investigations, use live investigations with the Offline model, scan for incidents and
browse. `Nidan.Operator` can also run paid model investigations, use every Ingestion action, see the answer key and
confirm or delete incident memory. State-changing requests must come from the page (header `X-Nidan-Request`).
`POST /alert` is disabled unless `enableAlertWebhook` is turned on with the `alert-webhook-token` secret.

### One-time setup

1. **Azure subscription** (pay-as-you-go): you need Owner on it and permission to create app registrations.
   Register the providers `Microsoft.Web`, `Microsoft.Storage`, `Microsoft.ContainerRegistry`, `Microsoft.KeyVault`,
   `Microsoft.OperationalInsights`, `Microsoft.Insights`, `Microsoft.Consumption`. Create resource group
   `rg-nidan-prod` in Central India.
2. **CI identities** (Entra ID > App registrations > New registration, no redirect URI):
   - `gh-nidan-deploy`, federated credentials (Certificates & secrets > Federated credentials > GitHub Actions) for
     organisation `team-sarva-t12`, repository `nidan`: entity *Branch* `main`, and entity *Environment* `production`.
   - `gh-nidan-infra`, federated credentials: *Environment* `infrastructure-preview` and *Environment* `infrastructure`.
   - On `rg-nidan-prod` (Access control > Add role assignment) give `gh-nidan-infra` **Contributor** and **Role Based
     Access Control Administrator** with the condition "allow only these roles to be assigned": AcrPull, AcrPush,
     Key Vault Secrets User, Key Vault Secrets Officer, Website Contributor, Storage File Data Privileged
     Contributor, Reader. `gh-nidan-deploy` gets its roles from the Bicep, not by hand.
3. **GitHub** (repository Settings):
   - Environments `production`, `infrastructure` and `infrastructure-preview`, each with *Deployment branches and
     tags* set to selected branch `main` (GitHub Free offers no required reviewers on private repositories).
   - Actions variables (Secrets and variables > Actions > Variables, repository level; identifiers, not secrets):
     `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `RESOURCE_GROUP=rg-nidan-prod`, `AZURE_CLIENT_ID` (gh-nidan-deploy's
     client ID), `AZURE_INFRA_CLIENT_ID` (gh-nidan-infra's client ID), `DEPLOY_PRINCIPAL_ID` (object ID of
     gh-nidan-deploy's *enterprise application*), `OWNER_PRINCIPAL_ID` (your user object ID), `BUDGET_EMAIL`,
     `NIDAN_WEB_CLIENT_ID` (empty for now). After step 4 also `APP_URL`, `WEBAPP_NAME`, `ACR_NAME`, `STORAGE_ACCOUNT`.
   - Branch protection is not available on GitHub Free for private repositories: by team rule, merge to `main` only
     through a reviewed pull request whose `lint-test`, `docker-build` and `secret-scan` checks are green.
4. **Infrastructure**: set `budgetStartDate` in `infra/main.parameters.json` to the first day of the current or
   next month, then Actions > Infrastructure > Run workflow with mode `preview`. Read the what-if summary, then run
   it again with mode `apply`. Copy the
   outputs into the repository variables listed in step 3. Billing starts here.
5. **Secrets** (Key Vault `kv-nidan-prod-…` > Secrets > Generate/Import; values from your local `.env`, without
   any trailing `# …` comment): `anthropic-api-key`, `langfuse-endpoint`, `langfuse-public-key`,
   `langfuse-secret-key`, `otlp-endpoint`, `otlp-headers`, `prom-remote-write-url`, `prom-remote-write-username`,
   `prom-remote-write-token`, `prom-read-token`, `splunk-hec-url`, `splunk-hec-token` (a freshly rotated token),
   `mcp-endpoints`, `mcp-headers`. Every one must exist before the first deployment.
6. **Sign-in**: create app registration `nidan-web` (single tenant) with redirect URI
   `<APP_URL>/.auth/login/aad/callback` (Web) and ID tokens enabled. Add app roles `Nidan.Viewer` and
   `Nidan.Operator` (allowed member type: users). Create a client secret and store it in Key Vault as
   `nidan-web-client-secret`. In Enterprise applications > `nidan-web` > Properties set *Assignment required* to Yes,
   then assign users and roles. Put its client ID in `NIDAN_WEB_CLIENT_ID` and run Infrastructure again (`preview`,
   then `apply`): this turns
   on App Service Authentication. Until it is on, Nidan answers every request except `/health` with "sign in
   required" (it trusts the sign-in header only when App Service sets `WEBSITE_AUTH_ENABLED`).
7. **Data**: Actions > Seed RCAEval data > `upload` (about 10 minutes). With Azure Storage Explorer, copy from your
   machine into the share's `live/` folder: `catalog.json`, `incidents.json` and `splunk_hec_cert.pem` (the catalog
   is deterministic, so incident numbers match yours). Optionally copy `data/memory/` to `memory/`.
8. **First deployment**: Actions > Deploy > Run workflow on `main` (later, every merge deploys). `/health`
   then reports the commit, `rcaeval_cases: 87` and `catalog_ready: true`.

If Splunk Cloud restricts source IPs, add the Web App's outbound addresses (Infrastructure output
`appOutboundIps`) to its allow list.

### Day to day

- **Deploy**: merging a reviewed pull request deploys it. The container restarts, so check the Ingestion tab before
  merging: playing replays stop (resume them afterwards) and running investigations are lost.
- **Roll back**: Actions > Deploy > Run workflow with `image_tag` = the earlier commit's full SHA (the last 10 images
  are kept). A deployment whose new version never becomes healthy is rolled back automatically.
- **Rotate a secret**: new version in Key Vault, then restart the Web App.
- **Restarts** (deployments, platform maintenance) stop playing replays where they are: resume them from the
  Ingestion tab within about 2 hours (Prometheus accepts samples up to about 2 hours old).

## Repository layout

```text
nidan/
  config/settings.py   settings and ablation_fingerprint()
  models.py            shared domain types (frozen contract)
  access/              tool registry, vendor identifiers, fixture and MCP-backed tools
  signal/              change-point detection, log templating
  knowledge/store.py   hybrid retrieval, corpus, decoys
  agent/               LangGraph state machine, reasoning nodes, providers (llm.py), offline reasoner
  verify/validators.py grounding, entity consistency, remediation checks
  eval/                scoring, runner, cache, compare, optional judge
  data/                fixture generator, RCAEval loader
  ingest/              replay RCAEval incidents live into Prometheus, Tempo and Splunk
  api/                 FastAPI + SSE, incident reports, web page (static/index.html)
tests/                 pytest suite (no keys, no network)
scripts/               check_gate.py, run_ablations.sh, seed_rcaeval.py (RCAEval from Zenodo, hash-checked)
docker/                Dockerfile, docker-compose.yml, prometheus.yml
infra/                 Azure infrastructure (Bicep) and its parameters
.github/workflows/     ci.yml, deploy.yml, seed-data.yml, infra.yml, eval-gate.yml
data/baseline.json     committed CI reference
data/runs/             committed run records (the evidence behind reported numbers)
```

### Key files

| File | What it does |
|---|---|
| `nidan/agent/graph.py` | The 16-stage LangGraph investigation: deterministic stages, gates (empty window, retry, abstain, repair), Langfuse trace export |
| `nidan/agent/nodes.py` | The five reasoning tasks (reconcile, hypothesise, investigate, propagate, remediate), their JSON output schemas and compact prompts |
| `nidan/agent/llm.py` | Model providers (Claude, offline, optional OpenAI-compatible), exact model-id pinning, pricing and metering |
| `nidan/agent/offline.py` | The free rule-based reasoner answering the same tasks |
| `nidan/verify/validators.py` | Claim verification, identity-link checks, the five remediation checks |
| `nidan/access/registry.py` | Read-only tool registry: budgets, audit trail, error conversion |
| `nidan/access/live_tools.py` | Live tools for Prometheus (HTTPS), Tempo and Splunk (MCP); query builders and validators |
| `nidan/access/mcp.py` | Model Context Protocol client with read-only checks |
| `nidan/access/tools.py`, `entities.py` | Fixture and benchmark tools; simulated vendor identifiers |
| `nidan/signal/detection.py`, `logs.py` | Robust anomaly detection; log templating and fault signatures |
| `nidan/knowledge/store.py`, `memory.py` | Runbook corpus and hybrid retrieval; confirmed-incident memory |
| `nidan/data/fixtures.py`, `rcaeval.py` | Synthetic fixtures; RCAEval loader |
| `nidan/ingest/` | Incident catalog, replay timing, OTLP and Splunk senders, verification (`python -m nidan.ingest`) |
| `nidan/eval/runner.py`, `scoring.py` | Evaluation runs and ablation matrix; metrics |
| `nidan/api/main.py`, `intake.py` | API, live investigations, access control; free-text incident reports |
| `nidan/config/settings.py`, `nidan/models.py` | All settings and the ablation fingerprint; the shared domain types |
| `infra/main.bicep`, `.github/workflows/` | Azure infrastructure; CI, deploy, infrastructure and data workflows |

## Contributing

- Branch per change (e.g. `role1/mcp-splunk-client`). Never committed to `main` directly.
- A PR states what changed, which research question it serves, what you tested, and before/after metrics.
- No new dependency, file, public signature or result-affecting setting without team agreement. If a setting affects
  results, it goes into `ablation_fingerprint()`, `.env.example` and a cache-identity test.


## Licence

All rights reserved. See [LICENSE](LICENSE).
