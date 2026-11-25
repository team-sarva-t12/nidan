"""Run one reproducible ablation arm and keep a failed case from losing the full run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import structlog

from nidan.agent.graph import build_investigation_graph
from nidan.agent.llm import (
    MeteredProvider,
    Provider,
    build_judge_provider,
    build_provider,
)
from nidan.config.settings import settings
from nidan.data.fixtures import load_fixture_suite
from nidan.data.rcaeval import METRIC_FILES, case_identity, case_labels, load_rcaeval_suite
from nidan.eval.cache import ResultCache
from nidan.eval.judge import RUBRIC_VERSION, judge_verdict, sample_for_judge
from nidan.eval.scoring import (
    aggregate,
    diagnostic_report,
    retrieval_report,
    score_case,
)
from nidan.knowledge.store import (
    KnowledgeStore,
    canonical_fault,
    model_document,
    public_postmortem_review,
)
from nidan.models import CaseResult, GroundTruth, Verdict
from nidan.verify.validators import validate_remediation

_LOG = structlog.get_logger(__name__)
# Benchmark file types hashed into a frozen manifest; RCAEval ships only these formats.
_MANIFEST_SUFFIXES = frozenset({'.json', '.csv', '.txt'})


def run_ablation_arm(
    cases: Sequence[Mapping[str, object]] | None = None,
    *,
    provider: Provider | None = None,
    cache: ResultCache | None = None,
    save: bool = True,
    run_directory: str | Path = "data/runs",
    name: str | None = None,
) -> dict[str, object]:
    """Execute one settings arm and retain every case outcome.

    name labels the run; when Langfuse tracing is on it also names the session that groups this
    run's traces, so ablation arms can be filtered and compared there.

    An injected provider bypasses the implicit cache because its identity is outside
    the approved settings fingerprint; callers can pass an explicit cache when needed.
    """
    selected_cases = cases if cases is not None else _load_configured_cases()
    selected_provider = provider or build_provider()
    fingerprint = settings.ablation_fingerprint()
    fingerprint["resolved_generator"] = selected_provider.name
    fingerprint["resolved_generator_family"] = selected_provider.family
    fingerprint["judge_rubric_version"] = RUBRIC_VERSION
    if isinstance(selected_cases, _ManifestCases):
        fingerprint["benchmark_manifest_digest"] = selected_cases.manifest_digest
    implementation_digest = _implementation_digest()
    dataset_digest = _dataset_digest(selected_cases)
    cache_fingerprint = {
        **fingerprint,
        "implementation_digest": implementation_digest,
        "dataset_digest": dataset_digest,
    }
    judge_provider = build_judge_provider() if settings.judge_sample_rate > 0 else None
    selected_judge = MeteredProvider(judge_provider) if judge_provider is not None else None
    if selected_judge and selected_judge.family == selected_provider.family:
        raise ValueError("judge must use a hosted model family different from the generator")
    fingerprint["resolved_judge"] = selected_judge.name if selected_judge else "disabled"
    cache_fingerprint["resolved_judge"] = fingerprint["resolved_judge"]
    selected_cache = cache or ResultCache()
    use_cache = settings.cache_enabled and (provider is None or cache is not None)
    results: list[CaseResult] = []
    case_records: list[dict[str, object]] = []
    judge_records: list[dict[str, object]] = []
    trace_context = _trace_context(name, selected_provider)
    for case in selected_cases:
        case_id = str(case["case_id"])
        result = None
        diagnostics: dict[str, object] = {"status": "cache_hit_without_diagnostics"}
        sampled = _sample_for_judge(case_id, settings.judge_sample_rate)
        judge = selected_judge if sampled else None
        if use_cache and judge is None:
            result = selected_cache.load(cache_fingerprint, case_id)
        if result is None:
            result = _run_one_case(
                case, selected_provider, judge=judge, judge_records=judge_records, diagnostics=diagnostics,
                trace_context=trace_context,
            )
            if use_cache:
                selected_cache.store(cache_fingerprint, case_id, result)
        results.append(result)
        case_records.append(
            {
                "case_id": case_id,
                "result": result.model_dump(mode="json"),
                "signal_strength": case.get("signal_strength", "unspecified"),
                "provenance": case.get("provenance", {"source": "synthetic_fixture"}),
                "diagnostics": diagnostics,
            }
        )
    record: dict[str, object] = {
        "run_id": _run_id(fingerprint),
        "created_at": datetime.now(UTC).isoformat(),
        "fingerprint": fingerprint,
        "implementation_digest": implementation_digest,
        "dataset_digest": dataset_digest,
        "provider": selected_provider.name,
        "provider_family": selected_provider.family,
        "models_used": sorted({model for row in case_records for model in row["diagnostics"].get("models", [])}),
        "judge_case_ids": [row["case_id"] for row in case_records
                           if _sample_for_judge(row["case_id"], settings.judge_sample_rate)],
        "metrics": aggregate(results),
        "cases": case_records,
        "analysis": diagnostic_report(case_records),
        "judge": {
            "status": "enabled" if selected_judge else "disabled_no_credentials",
            "records": judge_records,
            "total_cost_inr": sum(float(row.get("cost_inr", 0.0)) for row in judge_records),
        },
    }
    if save:
        record["path"] = str(save_run(record, run_directory))
    return record


def _trace_context(name: str | None, provider: Provider) -> dict[str, object]:
    """Group one run's traces into a Langfuse session, with the settings that define the arm.

    Only configuration goes here, never ground truth: traces may be shown to anyone with
    access to the Langfuse project.
    """
    label = name or "run"
    controls = ("data_source", "reconcile_mode", "unified_mode", "enable_knowledge", "enable_decoys",
                "enable_validator", "enable_experience", "enable_topology", "enable_retry", "tool_surface",
                "max_tool_calls", "llm_model", "llm_model_version", "prompt_version", "benchmark_partition")
    return {
        "session_id": f"{label}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}",
        "tags": [label, settings.data_source, provider.name],
        "metadata": {"run_name": label, "provider": provider.name,
                     **{key: getattr(settings, key) for key in controls}},
    }


def save_run(record: Mapping[str, object], directory: str | Path = "data/runs") -> Path:
    """Persist an immutable run record under the baseline's data/runs output location."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    filename = f"{record['run_id']}.json"
    path = target / filename
    content = json.dumps(record, sort_keys=True, indent=2, default=str)
    handle, temporary_name = tempfile.mkstemp(prefix=f".{filename}.", suffix=".tmp", dir=target)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return path


def _run_one_case(
    case: Mapping[str, object],
    provider: Provider,
    *,
    judge: Provider | None = None,
    judge_records: list[dict[str, object]] | None = None,
    diagnostics: dict[str, object] | None = None,
    trace_context: Mapping[str, object] | None = None,
) -> CaseResult:
    """Turn one case failure into an abstention so the remainder of the arm can proceed."""
    truth = GroundTruth.model_validate(case["ground_truth"])
    metered = MeteredProvider(provider)
    started = time.perf_counter()
    output: dict[str, object] = {"observations": [], "cost_inr": 0.0}
    stages = []
    raw_validation = None
    final_validation = None
    initial_retrieval: dict[str, object] | None = None
    try:
        if case.get("load_error"):
            raise ValueError(str(case["load_error"]))
        graph = build_investigation_graph(case, provider=metered, trace_context=trace_context)
        initial = {
            "case_id": str(case["case_id"]),
            "observations": [],
            "tool_errors": [],
            "cost_inr": 0.0,
            "retry_fired": False,
            "repair_fired": False,
            "started_at": time.perf_counter(),
        }
        last_cost, last_tokens = 0.0, 0
        for event in graph.stream(initial, stream_mode="updates"):
            for stage, update in event.items():
                if not isinstance(update, Mapping):
                    continue
                after_retry = bool(output.get("retry_fired"))
                for key, value in update.items():
                    if key in {"observations", "tool_errors", "reasoning_errors", "tool_usage"}:
                        output[key] = [*output.get(key, []), *value]
                    elif key == "cost_inr":
                        output[key] = float(output.get(key, 0.0)) + float(value)
                    else:
                        output[key] = value
                tokens = metered.prompt_tokens + metered.completion_tokens
                stages.append(
                    {
                        "stage": stage,
                        "cost_inr": metered.cost_inr - last_cost,
                        "tokens": tokens - last_tokens,
                        "after_retry": after_retry,
                        "tool_calls": sum(int(row["calls"]) for row in update.get("tool_usage", [])),
                        "budget_exhausted": any(row["exhausted"] for row in update.get("tool_usage", [])),
                    }
                )
                last_cost, last_tokens = metered.cost_inr, tokens
                if stage == "retrieve":
                    hits = [item for item in update.get("observations", []) if item.kind == "knowledge"]
                    fault = canonical_fault(truth.fault_type)
                    supported = fault in {
                        "connection_pool",
                        "cpu_saturation",
                        "memory_leak",
                        "code_exception",
                        "disk_pressure",
                        "network_delay",
                        "packet_loss",
                        "socket_failure",
                    }
                    initial_retrieval = {
                        "query": hits[0].query if hits else None,
                        "retrieved_ids": [str(item.payload.get("id")) for item in hits],
                        "retrieval_calls": sum(int(row['calls']) for row in update.get('tool_usage', [])),
                        "expected_id": model_document({"id": f"runbook-{truth.root_cause_service}-{fault}"})["id"]
                        if supported else None,
                        "fault_type": truth.fault_type,
                        "eligible": settings.enable_knowledge and supported,
                    }
                if stage == "validate" and output.get("remediation") is not None:
                    findings, _, _ = validate_remediation(
                        output["remediation"],
                        known_services=output.get("known_services", []),
                        procedures=[
                            item.payload for item in output.get("observations", []) if item.kind == "knowledge"
                        ],
                        expected_target=(
                            output["hypotheses"][0].suspected_service if output.get("hypotheses") else None
                        ),
                    )
                    final_validation = {"blocked": any(item.severity == "block" for item in findings)}
                    if raw_validation is None:
                        raw_validation = final_validation
        verdict = Verdict.model_validate(output["verdict"])
        verdict = verdict.model_copy(update={"cost_inr": metered.cost_inr})
        observations = output.get("observations", [])
    except Exception as exc:  # noqa: BLE001
        _LOG.exception("case_failed", case_id=str(case["case_id"]), error_type=type(exc).__name__)
        verdict = Verdict(
            answer=f"Investigation abstained because the case failed ({type(exc).__name__}).",
            cost_inr=metered.cost_inr,
            latency_s=time.perf_counter() - started,
        )
        observations = output.get("observations", [])
    if diagnostics is not None:
        hypotheses = output.get("hypotheses", [])
        diagnostics.update(
            {
                "status": "measured",
                "failed": "verdict" not in output,
                "stages": stages,
                "repair_fired": bool(output.get("repair_fired")),
                "validator_enabled": settings.enable_validator,
                "raw_validation": raw_validation,
                "initial_retrieval": initial_retrieval,
                "tool_errors": list(output.get("tool_errors", [])),
                "reasoning_errors": list(output.get("reasoning_errors", [])),
                "tool_usage": list(output.get("tool_usage", [])),
                "final_validation": final_validation,
                "candidate_service": hypotheses[0].suspected_service if hypotheses else None,
                "confidence": hypotheses[0].confidence if hypotheses else 0.0,
                "verified_claims": sum(item.verified for item in output.get("claims", [])),
                "claim_count": len(output.get("claims", [])),
                "ranked_candidates": [item.suspected_service for item in hypotheses],
                "indicator_label_available": bool(truth.root_cause_indicator),
                "knowledge_exposure": _knowledge_exposure(case, output),
                "prompt_tokens": metered.prompt_tokens,
                "completion_tokens": metered.completion_tokens,
                # The snapshots replies reported; with pinning on this is always the pinned one.
                "models": sorted(metered.models),
            }
        )
    if judge is not None and judge_records is not None:
        metered_judge = judge if isinstance(judge, MeteredProvider) else MeteredProvider(judge)
        before_cost = metered_judge.cost_inr
        before_prompt = metered_judge.prompt_tokens
        before_completion = metered_judge.completion_tokens
        try:
            assessment = judge_verdict(verdict, observations, generator_family=provider.family, judge=metered_judge)
            judge_records.append({"case_id": str(case["case_id"]), **assessment})
        except Exception as exc:  # noqa: BLE001 -- evaluation failures must not discard completed case scores
            _LOG.warning("judge_failed", case_id=str(case["case_id"]), error_type=type(exc).__name__)
            judge_records.append(
                {
                    "case_id": str(case["case_id"]),
                    "error": type(exc).__name__,
                    "cost_inr": metered_judge.cost_inr - before_cost,
                    "prompt_tokens": metered_judge.prompt_tokens - before_prompt,
                    "completion_tokens": metered_judge.completion_tokens - before_completion,
                }
            )
    metrics = score_case(verdict, truth, observations)
    if case.get('load_error'):
        # Identity labels cannot be constructed from unreadable telemetry.
        metrics.pop('reconciliation_recall', None)
        metrics.pop('reconciliation_recall_hard', None)
    return CaseResult(
        verdict=verdict,
        truth=truth,
        metrics=metrics,
    )


def _load_configured_cases() -> list[dict[str, object]]:
    if settings.data_source == "fixtures":
        return load_fixture_suite()
    if settings.data_source == "rcaeval":
        return load_rcaeval_suite()
    raise ValueError("Live investigations use /investigate/live; evaluation requires labelled fixtures or RCAEval")


def _run_id(fingerprint: Mapping[str, object]) -> str:
    serialized = json.dumps(fingerprint, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:12]
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{timestamp}-{digest}"


def _implementation_digest() -> str:
    """Invalidate stale cached verdicts when code changes without changing a public contract."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _dataset_digest(cases: Sequence[Mapping[str, object]]) -> str:
    """Bind an arm to its actual evidence and labels instead of trusting reused case names."""
    if isinstance(cases, _ManifestCases):
        return _content_digest(cases.rows)
    digest = hashlib.sha256()
    for case in cases:
        for key in ("case_id", "metrics", "logs", "edges", "impact", "ground_truth", "signal_strength"):
            value = case.get(key)
            serialized = (
                value.to_json(date_format="iso", double_precision=15)
                if isinstance(value, pd.DataFrame)
                else (json.dumps(value, sort_keys=True, default=str, separators=(",", ":")))
            )
            digest.update(key.encode())
            digest.update(serialized.encode())
    return digest.hexdigest()


def _sample_for_judge(case_id: str, rate: float) -> bool:
    """Sample judge cases by stable digest so repeated runs use the same subset."""
    return sample_for_judge(case_id, rate)


def run_retrieval_evaluation() -> dict[str, object]:
    """Evaluate authored symptom probes independently of diagnosis and expose their scope.

    These probes test index coverage and filtering. Their labels and wording come
    from the synthetic corpus, so they cannot establish real-incident retrieval recall.
    """
    started = time.perf_counter()
    store = KnowledgeStore()
    build_seconds = time.perf_counter() - started
    documents = store.corpus()
    probes = []
    for document in documents:
        if document.get("document_type") != "runbook":
            continue
        symptom = str(document["text"]).partition(": ")[2].partition(".")[0]
        probes.append(
            {
                "query_id": document["id"],
                "query": symptom,
                "service": document["service"],
                "fault_type": document["fault_type"],
                "relevant_ids": [document["id"]],
            }
        )
    started = time.perf_counter()
    result = retrieval_report(store, probes)
    search_seconds = time.perf_counter() - started
    unscoped = retrieval_report(store, [{**probe, "service": None} for probe in probes])
    document_ids = {str(document["id"]) for document in documents}
    decoy_probes = [
        {
            "query_id": "pool-postmortem-probe",
            "query": (
                "ledger connection pool timeout pool exhaustion acquire timeout database wait retries bad client "
                "pool configuration restored"
            ),
            "fault_type": "connection_pool",
            "relevant_ids": ["runbook-ledger-connection_pool"],
        },
        {
            "query_id": "cpu-postmortem-probe",
            "query": (
                "checkout CPU saturation CPU throttling worker queue growth high CPU slow requests worker "
                "release adding worker capacity"
            ),
            "fault_type": "cpu_saturation",
            "relevant_ids": ["runbook-checkout-cpu_saturation"],
        },
    ]
    decoy_probes = [probe for probe in decoy_probes if set(probe["relevant_ids"]) <= document_ids]
    fingerprint = {**settings.ablation_fingerprint(), "implementation_digest": _implementation_digest()}
    return {
        "run_id": _run_id(fingerprint),
        "run_type": "retrieval_evaluation",
        "fingerprint": fingerprint,
        "scope": "authored synthetic symptom probes; scoped arm has oracle service filtering",
        "retrieval": result,
        "unscoped_retrieval": unscoped,
        "decoy_probes": retrieval_report(store, decoy_probes),
        "corpus": {
            "documents": len(documents),
            "procedures": len(probes),
            "serialized_bytes": len(json.dumps(documents).encode()),
            "index_build_seconds": build_seconds,
            "mean_scoped_query_seconds": search_seconds / len(probes) if probes else 0.0,
            "backend_decision": "memory; measured corpus fits locally, no Qdrant dependency needed",
        },
    }


def _content_digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _prepare_benchmark(root: Path, exposure_records: Sequence[Path] = ()) -> dict[str, object]:
    """Freeze grouped partitions and original-file hashes before executing or tuning a case.

    Existing inspected incident groups stay in development. Other repetitions of
    the same dataset/service/fault group receive one partition, so repeats cannot
    leak across the split. This is a reproducible available-data split, not a
    claim that an incomplete local download represents the complete benchmark.
    """
    root = root.resolve()
    exposed: set[str] = set()
    exposure = []
    for path in exposure_records:
        record = json.loads(path.read_text())
        exposed.update(str(row['case_id']) for row in record.get('cases', []))
        exposure.append({'sha256': _file_digest(path), 'cases': len(record.get('cases', []))})
    directories = sorted({path.parent for pattern in METRIC_FILES
                          for path in root.rglob(pattern)})
    rows = []
    for directory in directories:
        if not directory.resolve().is_relative_to(root):
            raise ValueError('benchmark telemetry must remain inside its root')
        case_id = case_identity(directory)
        dataset, service, fault = case_labels(case_id)
        group = f'{dataset}/{service}/{fault}'
        files = [
            {'name': path.name, 'bytes': path.stat().st_size, 'sha256': _file_digest(path)}
            for path in sorted(directory.iterdir())
            if path.is_file() and path.suffix in _MANIFEST_SUFFIXES
        ]
        rows.append({'case_id': case_id, 'directory': directory.relative_to(root).as_posix(), 'dataset': dataset,
                     'root_service': service, 'fault_type': fault, 'group': group, 'files': files})
    if not rows:
        raise ValueError('benchmark manifest requires at least one local metrics case')
    if len({row['case_id'] for row in rows}) != len(rows):
        raise ValueError('benchmark case identifiers must be unique')
    exposed_groups = {row['group'] for row in rows if row['case_id'] in exposed}
    for row in rows:
        value = int(_content_digest([settings.benchmark_split_seed, row['group']]), 16) / 2**256
        row['partition'] = 'evaluation' if value < settings.benchmark_eval_fraction else 'development'
        row['previously_exposed_group'] = row['group'] in exposed_groups
        if row['previously_exposed_group']:
            row['partition'] = 'development'
    protocol = {'version': settings.evaluation_version, 'seed': settings.benchmark_split_seed,
                'evaluation_fraction': settings.benchmark_eval_fraction, 'grouping': 'dataset/root_service/fault_type',
                'exposure_records': exposure, 'scope': 'available local cases; no guarantee of full-dataset coverage',
                'signal_strata': 'root-visible metrics / metric-weak / no detected metric signal; not a causal label'}
    return {'run_id': _run_id(settings.ablation_fingerprint()), 'run_type': 'benchmark_manifest',
            'protocol': protocol, 'cases': rows,
            'manifest_digest': _content_digest({'protocol': protocol, 'cases': rows}),
            'counts': {part: sum(row['partition'] == part for row in rows) for part in ('development', 'evaluation')}}


class _ManifestCases(Sequence):
    """Load one frozen incident at a time so a full benchmark does not require all logs in RAM."""

    def __init__(self, root: Path, manifest: Mapping[str, object]) -> None:
        self.root = root.resolve()
        protocol = manifest['protocol']
        if (protocol['seed'] != settings.benchmark_split_seed
                or protocol['evaluation_fraction'] != settings.benchmark_eval_fraction
                or protocol['version'] != settings.evaluation_version):
            raise ValueError('manifest protocol differs from the configured evaluation protocol')
        payload = {'protocol': protocol, 'cases': manifest['cases']}
        if manifest.get('manifest_digest') != _content_digest(payload):
            raise ValueError('manifest digest does not match its frozen contents')
        self.manifest_digest = str(manifest['manifest_digest'])
        self.rows = [row for row in manifest['cases']
                     if settings.benchmark_partition == 'all' or row['partition'] == settings.benchmark_partition]
        if not self.rows:
            raise ValueError('selected benchmark partition has no cases')
        if len({row['case_id'] for row in self.rows}) != len(self.rows):
            raise ValueError('manifest contains duplicate case identifiers')
        for row in self.rows:
            directory = (self.root / row['directory']).resolve()
            if not directory.is_relative_to(self.root):
                raise ValueError('manifest case escaped benchmark root')
            expected_names = {item['name'] for item in row['files']}
            actual_names = {path.name for path in directory.iterdir()
                            if path.is_file() and path.suffix in _MANIFEST_SUFFIXES}
            if expected_names != actual_names:
                raise ValueError(f"manifest file inventory changed: {row['case_id']}")
            for item in row['files']:
                path = (directory / item['name']).resolve()
                if not path.is_relative_to(directory) or _file_digest(path) != item['sha256']:
                    raise ValueError(f"manifest telemetry changed: {row['case_id']}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int | slice) -> object:
        if isinstance(index, slice):
            raise TypeError('manifest cases must be streamed by index, not materialized by slicing')
        row = self.rows[index]
        try:
            case = load_rcaeval_suite(self.root / row['directory'])[0]
            if case['case_id'] != row['case_id']:
                raise ValueError('loaded case identity differs from the manifest')
            case['provenance']['partition'] = row['partition']
            case['provenance']['manifest_digest'] = self.manifest_digest
            return case
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            return {'case_id': row['case_id'], 'load_error': type(exc).__name__, 'signal_strength': 'unavailable',
                    'provenance': {'partition': row['partition'], 'manifest_digest': self.manifest_digest},
                    'ground_truth': {'root_cause_service': row['root_service'], 'root_cause_indicator': '',
                                     'fault_type': row['fault_type'], 'true_ids': {}, 'hard_links': []}}


def _knowledge_exposure(case: Mapping[str, object], output: Mapping[str, object]) -> dict[str, object]:
    """Measure decoy exposure from private labels after execution without disclosing labels to the agent."""
    from nidan.knowledge.store import default_corpus

    decoy_ids = {model_document(row)['id'] for row in default_corpus() if row.get('is_decoy')}
    hits = [item for item in output.get('observations', []) if item.kind == 'knowledge']
    exposed = {item.observation_id for item in hits if item.payload.get('id') in decoy_ids}
    hypotheses = output.get('hypotheses', [])
    claims = output.get('draft_claims', output.get('claims', []))
    return {'retrieved_decoy_documents': len({item.payload['id'] for item in hits if item.observation_id in exposed}),
            'hypotheses_citing_decoys': sum(bool(set(item.supported_by) & exposed) for item in hypotheses),
            'claims_citing_decoys': sum(bool(set(item.evidence_ids) & exposed) for item in claims),
            'private_evaluation_labels': True, 'case_id': case['case_id']}


def _run_matrix(arguments: argparse.Namespace) -> dict[str, object]:
    """Use isolated settings processes and saved records to avoid cross-arm state or secret disclosure."""
    from nidan.eval.compare import compare_runs

    arms = [('baseline', {}), ('q1_naive', {'RECONCILE_MODE': 'naive'}),
            ('q1_unified', {'UNIFIED_MODE': 'true'}), ('q3_no_knowledge', {'ENABLE_KNOWLEDGE': 'false'}),
            ('q3_decoys', {'ENABLE_DECOYS': 'true'}), ('q4_no_validator', {'ENABLE_VALIDATOR': 'false'}),
            ('supporting_no_topology', {'ENABLE_TOPOLOGY': 'false'})]
    baseline_controls = {'RECONCILE_MODE': 'agent', 'UNIFIED_MODE': 'false', 'ENABLE_KNOWLEDGE': 'true',
                         'ENABLE_DECOYS': 'false', 'ENABLE_VALIDATOR': 'true', 'ENABLE_TOPOLOGY': 'true',
                         'CACHE_ENABLED': 'false'}
    records: dict[str, object] = {}
    for name, controls in arms:
        command = ['env', *(f'NIDAN_{key}={value}' for key, value in {**baseline_controls, **controls}.items()),
                   sys.executable, '-m', 'nidan.eval.runner', '--name', f'{arguments.name}_{name}']
        if arguments.manifest:
            command.extend(['--manifest', str(arguments.manifest), '--case-directory', str(arguments.case_directory)])
        elif arguments.case_directory:
            command.extend(['--case-directory', str(arguments.case_directory)])
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        summary = None
        for line in reversed(completed.stdout.splitlines()):
            try:
                candidate = json.loads(line)
                if isinstance(candidate, dict) and 'path' in candidate:
                    summary = candidate
                    break
            except ValueError:
                continue
        if completed.returncode or summary is None:
            raise RuntimeError(f'matrix arm {name} failed; completed records remain in data/runs')
        records[name] = json.loads(Path(summary['path']).read_text())
        records[name]['path'] = summary['path']
        if name != 'baseline':
            baseline = records['baseline']
            if any(record_value != baseline[key] for key, record_value in
                   ((key, records[name][key]) for key in ('dataset_digest', 'implementation_digest'))):
                raise RuntimeError(f'matrix arm {name} differs in data or implementation; comparison refused')
    comparisons = {name: compare_runs(records['baseline'], record) for name, record in records.items()
                   if name != 'baseline'}
    columns = ['Arm', 'Cases', 'AC@1', 'AC@3', 'Link precision', 'Link recall', 'Groundedness', 'Action validity']
    lines = ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---'] * len(columns)) + ' |']
    for name, record in records.items():
        metrics = record['metrics']
        values = [name, str(len(record['cases']))]
        values.extend(f'{metrics[key]:.4f}' if key in metrics else 'N/A' for key in
                      ('ac_at_1', 'ac_at_3', 'reconciliation_precision', 'reconciliation_recall',
                       'groundedness', 'remediation_validity'))
        lines.append('| ' + ' | '.join(values) + ' |')
    return {'run_id': _run_id(settings.ablation_fingerprint()), 'run_type': 'matched_matrix',
            'fingerprint': settings.ablation_fingerprint(), 'comparisons': comparisons,
            'arms': {name: {'run_id': record['run_id'], 'path': record['path'], 'metrics': record['metrics'],
                           'analysis': record['analysis'], 'cases': len(record['cases'])}
                     for name, record in records.items()},
            'comparison_table_markdown': '\n'.join(lines),
            'scope': 'same frozen cases; each child changes one declared component; no published-method comparison'}


def _main(argv: Sequence[str] | None = None) -> None:
    """Run one named arm from the command line so reported experiments are reproducible."""
    parser = argparse.ArgumentParser(description="Run one Nidan evaluation arm.")
    parser.add_argument("--name", required=True, help="Human-readable label for this run.")
    parser.add_argument("--limit", type=int, help="Run only the first N configured cases for development.")
    parser.add_argument(
        "--retrieval-only", action="store_true", help="Measure authored retrieval probes without a model."
    )
    parser.add_argument("--case-directory", type=Path, help="Evaluate locally installed RCAEval cases below this path.")
    parser.add_argument("--prepare-benchmark", action="store_true", help="Freeze local case hashes and grouped split.")
    parser.add_argument("--manifest", type=Path, help="Use a previously frozen benchmark manifest.")
    parser.add_argument("--exposure-record", type=Path, action="append", default=[],
                        help="Keep previously inspected incident groups in development when preparing a manifest.")
    parser.add_argument("--matrix", action="store_true", help="Run matched component comparisons and generate a table.")
    parser.add_argument("--corpus-review", action="store_true", help="Save the public-source structural corpus review.")
    arguments = parser.parse_args(argv)
    if arguments.limit is not None and arguments.limit < 1:
        parser.error("--limit must be greater than zero")
    if arguments.retrieval_only and arguments.case_directory:
        parser.error("--case-directory cannot be combined with --retrieval-only")
    if sum((arguments.retrieval_only, arguments.prepare_benchmark, arguments.matrix, arguments.corpus_review)) > 1:
        parser.error("retrieval-only, prepare-benchmark and matrix are separate operations")
    if arguments.manifest and arguments.prepare_benchmark:
        parser.error("a frozen manifest cannot be overwritten by prepare-benchmark")
    if (arguments.manifest or arguments.prepare_benchmark) and not arguments.case_directory:
        parser.error("benchmark manifests require --case-directory")
    if arguments.matrix and arguments.limit:
        parser.error("matrix requires the full selected partition; prepare a bounded cohort manifest instead")
    if arguments.exposure_record and not arguments.prepare_benchmark:
        parser.error("--exposure-record is used only when preparing a benchmark manifest")
    if arguments.corpus_review and (arguments.manifest or arguments.case_directory or arguments.limit):
        parser.error("--corpus-review does not execute benchmark cases")

    if arguments.corpus_review:
        record = {"run_id": _run_id(settings.ablation_fingerprint()), "run_type": "corpus_structural_review",
                  "fingerprint": settings.ablation_fingerprint(), **public_postmortem_review()}
    elif arguments.prepare_benchmark:
        record = _prepare_benchmark(arguments.case_directory, arguments.exposure_record)
    elif arguments.matrix:
        record = _run_matrix(arguments)
    elif arguments.retrieval_only:
        record = run_retrieval_evaluation()
    else:
        if arguments.manifest:
            cases = _ManifestCases(arguments.case_directory, json.loads(arguments.manifest.read_text()))
        else:
            cases = (
                load_rcaeval_suite(arguments.case_directory)
                if arguments.case_directory
                else _load_configured_cases()
            )
        if arguments.limit is not None:
            if isinstance(cases, _ManifestCases):
                cases.rows = cases.rows[: arguments.limit]
            else:
                cases = cases[: arguments.limit]
        record = run_ablation_arm(cases, save=False, name=arguments.name)
    record["name"] = arguments.name
    path = save_run(record)
    summary = {"name": arguments.name, "path": str(path), "metrics": record.get("metrics")}
    if "corpus" in record:
        summary["corpus"] = record["corpus"]
    if "comparison_table_markdown" in record:
        summary["comparison_table_markdown"] = record["comparison_table_markdown"]
    if "counts" in record:
        summary["counts"] = record["counts"]
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    _main()
