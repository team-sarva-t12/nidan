# Nidan

Agentic root cause analysis across siloed enterprise observability tools. Capstone project, Team SARVA (T-12).

Incidents get investigated across vendor tools that share no schema and no entity identifiers: Splunk logs, Dynatrace
APM, Prometheus metrics, a user-experience tool. Nidan's agent reasons over observations it gathers through read-only
tools, one vendor namespace per tool. It reconciles identifiers across vendors from evidence. Deterministic code
checks detection, citations, identity links and proposed remediations.

> **Design thesis:** the model reads and reasons; deterministic code verifies anything where being wrong is expensive.

Development follows the team's Implementation Baseline (v1.0): fixed module layout, frozen domain contracts, an
approved dependency stack, and deterministic verification.

## Status

- The system runs end to end **offline**: on generated fixtures and on the RCAEval benchmark, using the deterministic
  rule-based provider. No API key or network is needed.
- Hosted-model runs, live vendor (MCP) integration, Docker deployment and remote CI have **not** been accepted yet.

## Quick start

Requires **Python 3.11**.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

python -m pytest -q tests          # 241 tests, no keys/network/downloads
python -m ruff check nidan tests scripts/check_gate.py
```

For hosted-model runs, install `requirements-hosted.txt` as well. Then copy `.env.example` to `.env` and fill in pinned
model versions, pricing and keys. **Never commit `.env`.**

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
`--name`, tagged with the run name, data source and provider, and carrying the arm's settings as metadata.

By default no prompt, reply, or tool input/output content is sent. `NIDAN_LANGFUSE_CAPTURE_CONTENT=truncated` or `full`
controls LLM prompt/reply capture. Separately, `NIDAN_LANGFUSE_CAPTURE_LIVE_TOOL_DATA=true` opts live investigations
into exporting serialized tool arguments and returned observations on their respective tool spans; fixture and
benchmark tool payloads are never captured. Live tool input/output is truncated to `NIDAN_LANGFUSE_CONTENT_CHARS`
unless the content mode is `full`. Live telemetry can contain sensitive data, so enable this only when the Langfuse
project's access and retention controls are appropriate. Traces are sent once per case over OpenTelemetry (OTLP/HTTP),
and an export failure is logged but never changes a result. Tests never send traces.

## Benchmark data (RCAEval)

The RCAEval telemetry (about 1.8 GB) is **not stored in git**: several files exceed GitHub's 100 MB limit.

1. Download the RE1, RE2 and RE3 datasets from the RCAEval benchmark project (github.com/phamquiluan/RCAEval).
2. Place them under `data/rcaeval/`, keeping the original file names. For example:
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
- **Within free limits.** 23 metric families (about 1,000 series over all applications, under the 10,000 cap);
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

## Trace viewer

```bash
NIDAN_LLM_PROVIDER=offline python -m uvicorn nidan.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open <http://127.0.0.1:8000/>. The endpoints are `/health`, `/cases`, `POST /investigate`, `POST /investigate/live`,
`POST /alert` and `/metrics`. `docker/docker-compose.yml` runs the API with Prometheus and Grafana.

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
  eval/                scoring, runner, cache, judge, compare
  data/                fixture generator, RCAEval loader
  ingest/              replay RCAEval incidents live into Prometheus, Tempo and Splunk
  api/                 FastAPI + SSE, alerts, static trace viewer
tests/                 pytest suite (no keys, no network)
scripts/               check_gate.py, run_ablations.sh
docker/                Dockerfile, docker-compose.yml, prometheus.yml
data/baseline.json     committed CI reference
data/runs/             committed run records (the evidence behind reported numbers)
```

## Contributing

- Branch per change (e.g. `role1/mcp-splunk-client`). Never commit to `main`. Keep PRs small, with one reviewer.
- A PR states what changed, which research question it serves, what you tested, and before/after metrics.
- No new dependency, file, public signature or result-affecting setting without team agreement. If a setting affects
  results, it goes into `ablation_fingerprint()`, `.env.example` and a cache-identity test.
- Never regenerate `data/baseline.json` to make CI green; that needs a stated reason in the PR.

## Licence

All rights reserved. See [LICENSE](LICENSE).
