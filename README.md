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

### Publish RCAEval traces to Grafana Tempo

The importer converts RCAEval `traces.csv` files to OTLP/HTTP JSON and sends batches to Tempo. Pass a CSV file to
import one file, or a directory to recursively import every `traces.csv` beneath it. It uses each row's `serviceName`
as `service.name`, preserves trace/span/parent IDs, and interprets `startTime` and `duration` as microseconds (falling
back to `startTimeMillis` for the start time). By default it applies an independent offset to each trace so its latest
span ends at import time while preserving timing within that trace; pass `--preserve-timestamps` to keep source times.
It requires only the existing `httpx` dependency.

Put the Grafana Cloud OTLP endpoint and freshly rotated authorization header in the local `.env` file. The settings
model recognizes these OTEL keys, excludes them from evaluation fingerprints, and keeps the header secret. `.env` is
git-ignored. Use the OTLP base URL from Grafana Cloud as-is; do not include Markdown brackets or quotes copied from a
formatted link. Keep the authorization value secret.

Add these entries to `.env`:

```dotenv
OTEL_EXPORTER_OTLP_ENDPOINT=https://otlp-gateway-prod-ap-south-1.grafana.net/otlp
OTEL_EXPORTER_OTLP_HEADERS=Authorization=Basic <base64-encoded-instance-id-and-rotated-token>
```

The importer reads these values from `.env`; process environment variables take precedence. Validate every
`traces.csv` under `data\rcaeval` without sending any data:

```powershell
python scripts\import_traces_to_tempo.py "data\rcaeval" --dry-run

# Publish once validation succeeds; `.env` supplies the endpoint and auth.
python scripts\import_traces_to_tempo.py "data\rcaeval"
```

The importer sends OTLP/HTTP JSON to `<OTEL_EXPORTER_OTLP_ENDPOINT>/v1/traces`; it does not use
`OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf`. In Grafana Explore, select the Tempo datasource and set the time range to
the trace timestamps in the CSV. Then configure Nidan's separate Tempo MCP endpoint for read-only access.

## Trace viewer

```bash
NIDAN_LLM_PROVIDER=offline python -m uvicorn nidan.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open <http://127.0.0.1:8000/>. The endpoints are `/health`, `/cases`, `POST /investigate`, `POST /investigate/live`,
`POST /alert` and `/metrics`. `docker/docker-compose.yml` runs the API with Prometheus and Grafana.

### Direct Grafana Cloud Prometheus remote-write

Set these in the uncommitted `nidan/.env` file:

```dotenv
NIDAN_PROMETHEUS_REMOTE_WRITE_URL=https://prometheus-prod-XX-prod-XX.grafana.net/api/prom/push
NIDAN_PROMETHEUS_REMOTE_WRITE_USERNAME=<Grafana Cloud stack or instance ID>
NIDAN_PROMETHEUS_REMOTE_WRITE_TOKEN=<Grafana Cloud metrics publisher token>
```

Upload one wide-format CSV or recursively upload every `metrics.csv` beneath a directory:

```bash
python -m nidan.data.prometheus_remote_write --path data/RE3-OB --namespace RE3-OB --shift-to-now
python -m nidan.data.prometheus_remote_write --path data/RE3-OB/adservice_f3/1/metrics.csv --namespace RE3-OB
```

The legacy `--csv` option remains available as an alias for `--path`. Directory uploads find nested files named
`metrics.csv`, add a `source` label containing each file's relative directory, and batch 5,000 samples. With
`--shift-to-now`, all discovered files share one timeline and the latest sample ends at the current time. Each batch is
Snappy-compressed and sent to Grafana Cloud's `/api/prom/push` endpoint using HTTP Basic authentication. The file
discovery helper is source-agnostic so future log and trace ingestion can reuse traversal without coupling those formats
to the Prometheus transport. In Grafana Cloud, query `rcaeval_*` in the managed Prometheus data source.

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
