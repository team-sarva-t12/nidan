"""Compute reproducible root-cause, grounding, reconciliation, and operational metrics."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from statistics import fmean

import numpy as np

from nidan.knowledge.store import KnowledgeStore
from nidan.models import CaseResult, GroundTruth, Observation, Verdict
from nidan.verify.validators import validate_entity_links, validate_remediation, verify_claims

_METRIC_KEYS = (
    "ac_at_1",
    "ac_at_3",
    "groundedness",
    "remediation_validity",
    "reconciliation_recall",
    "reconciliation_recall_hard",
    "reconciliation_precision",
    "indicator_accuracy",
    "code_file_accuracy",
    "mean_cost_inr",
    "p95_latency_s",
)


def score_case(
    verdict: Verdict,
    truth: GroundTruth,
    observations: Sequence[Observation],
) -> dict[str, float]:
    """Score evidence deterministically, including posthoc action checks when the runtime gate is disabled."""
    ranking = _service_ranking(verdict, truth)
    true_ids = truth.true_ids
    correct_links = sum(
        1
        for key, backend_id in true_ids.items()
        if key in verdict.entity_map
        and verdict.entity_map[key].backend_id == backend_id
        and verdict.entity_map[key].entity == key.split("/", 1)[0]
    )
    hard_link_set = set(truth.hard_links)
    predicted_by_backend_id = {f"{link.backend}:{link.backend_id}": link for link in verdict.entity_map.values()}
    correct_hard_links = sum(
        1
        for backend_id in hard_link_set
        if backend_id in predicted_by_backend_id
        and f"{predicted_by_backend_id[backend_id].entity}/{predicted_by_backend_id[backend_id].backend}" in true_ids
        and true_ids[f"{predicted_by_backend_id[backend_id].entity}/{predicted_by_backend_id[backend_id].backend}"]
        == predicted_by_backend_id[backend_id].backend_id
    )
    checked_claims = verify_claims(verdict.claims, observations)
    grounded = sum(claim.verified for claim in checked_claims) / len(checked_claims) if checked_claims else 1.0
    valid_action = 0.0
    if verdict.remediation is not None:
        _, is_valid, _ = validate_remediation(
            verdict.remediation,
            known_services={key.split("/", 1)[0] for key in truth.true_ids},
            procedures=[item.payload for item in observations if item.kind == "knowledge"],
            # The published leading candidate is the diagnosis the action must address.
            expected_target=ranking[0] if ranking else None,
        )
        valid_action = float(is_valid)
    metrics = {
        "ac_at_1": float(bool(ranking) and ranking[0].casefold() == truth.root_cause_service.casefold()),
        "ac_at_3": float(truth.root_cause_service.casefold() in [value.casefold() for value in ranking[:3]]),
        "groundedness": grounded,
        "remediation_validity": valid_action,
        "reconciliation_recall": correct_links / len(true_ids) if true_ids else 1.0,
        "reconciliation_recall_hard": correct_hard_links / len(hard_link_set) if hard_link_set else 1.0,
        "mean_cost_inr": verdict.cost_inr,
        "p95_latency_s": verdict.latency_s,
    }
    if verdict.entity_map:
        metrics["reconciliation_precision"] = correct_links / len(verdict.entity_map)
    if truth.root_cause_indicator:
        cited = {identity for claim in checked_claims if claim.verified for identity in claim.evidence_ids}
        indicator = truth.root_cause_indicator.casefold().strip()
        metrics["indicator_accuracy"] = float(
            any(
                item.observation_id in cited
                and (
                    item.service == truth.root_cause_service
                    or any(
                        link.entity == truth.root_cause_service
                        and link.backend == item.source
                        and link.backend_id == item.payload.get('backend_id')
                        and not validate_entity_links([link], observations)
                        for link in verdict.entity_map.values()
                    )
                )
                and (
                    str(item.payload.get("metric", "")).casefold() == indicator
                    or any(
                        indicator in str(record.get("template", record.get("message", ""))).casefold()
                        for record in item.payload.get("records", [])
                        if isinstance(record, Mapping)
                    )
                )
                for item in observations
            )
        )
    if truth.code_location:
        # Only claims that re-verify here count: an unsupported claim naming the right file is not localisation.
        candidate_text = " ".join([verdict.answer, *(claim.text for claim in checked_claims if claim.verified)])
        expected_path = truth.code_location.replace("\\", "/").strip("/")
        metrics["code_file_accuracy"] = float(expected_path in candidate_text.replace("\\", "/"))
    return metrics


def aggregate(results: Sequence[CaseResult]) -> dict[str, float]:
    """Reduce case metrics using fixed means and a linear-interpolated latency p95."""
    if not results:
        return {key: 0.0 for key in _METRIC_KEYS}
    collected: dict[str, list[float]] = {key: [] for key in _METRIC_KEYS}
    for result in results:
        for key, value in result.metrics.items():
            if key in collected:
                collected[key].append(float(value))
    optional = {"code_file_accuracy", "indicator_accuracy", "reconciliation_precision",
                "reconciliation_recall", "reconciliation_recall_hard"}
    metrics = {
        key: fmean(values) if values else 0.0
        for key, values in collected.items() if values or key not in optional
    }
    latencies = [result.verdict.latency_s for result in results]
    metrics["p95_latency_s"] = float(np.percentile(latencies, 95))
    costs = [result.verdict.cost_inr for result in results]
    metrics["mean_cost_inr"] = fmean(costs)
    return metrics


def score_result(
    verdict: Verdict,
    truth: GroundTruth,
    observations: Sequence[Observation],
) -> CaseResult:
    """Attach the per-case metric record to the domain object consumed by aggregation."""
    return CaseResult(verdict=verdict, truth=truth, metrics=score_case(verdict, truth, observations))


def _service_ranking(verdict: Verdict, truth: GroundTruth) -> list[str]:
    """Read explicit causal candidates without promoting victim mentions or filtering wrong predictions by truth.

    Verdict has no ranked-service field in the frozen contract. The published answer
    therefore uses explicit candidate clauses. Unsupported answer formats score no
    ranking instead of guessing one from incidental service names.
    """
    del truth
    if re.search(r"\babstain\w*\b|evidence is insufficient", verdict.answer, flags=re.IGNORECASE):
        return []
    pattern = re.compile(
        r"\b([\w.-]+)\s+is\s+(?:the\s+leading\s+(?:root\s+cause|candidate)|"
        r"an?\s+(?:alternative\s+)?candidate|the\s+root\s+cause)\b",
        flags=re.IGNORECASE,
    )
    return list(dict.fromkeys(match.group(1) for match in pattern.finditer(verdict.answer)))


def metric_delta(before: Mapping[str, object], after: Mapping[str, object]) -> dict[str, float]:
    """Return after-minus-before deltas for shared numeric metrics."""
    return {
        key: float(after[key]) - float(before[key])
        for key in sorted(before.keys() & after.keys())
        if isinstance(before[key], (int, float)) and isinstance(after[key], (int, float))
    }


def retrieval_report(store: KnowledgeStore, queries: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Measure labelled retrieval separately so correct diagnoses cannot hide missed runbooks."""
    rows = []
    for query in queries:
        expected = set(query.get("relevant_ids", []))
        if not expected:
            raise ValueError("retrieval queries require nonempty relevant_ids")
        hits = store.search(str(query["query"]), service=query.get("service"), limit=5)
        ids = [str(item["id"]) for item in hits]
        rows.append(
            {
                "query_id": query["query_id"],
                "fault_type": query["fault_type"],
                "retrieved_ids": ids,
                "recall_at_1": len(expected & set(ids[:1])) / len(expected),
                "recall_at_3": len(expected & set(ids[:3])) / len(expected),
                "recall_at_5": len(expected & set(ids)) / len(expected),
                "decoy_at_1": bool(hits and hits[0].get("is_decoy")),
            }
        )
    return {
        "count": len(rows),
        "queries": rows,
        "by_fault": {
            fault: {
                key: fmean(float(row[key]) for row in rows if row["fault_type"] == fault)
                for key in ("recall_at_1", "recall_at_3", "recall_at_5", "decoy_at_1")
            }
            for fault in sorted({str(row["fault_type"]) for row in rows})
        },
    }


def _stratum_metrics(records: Sequence[Mapping[str, object]]) -> dict[str, float]:
    """Keep optional denominators local to each stratum, including incomplete historical records."""
    result = {}
    for key in _METRIC_KEYS:
        values = [float(row['result']['metrics'][key]) for row in records if key in row['result']['metrics']]
        if values:
            result[key] = float(np.percentile(values, 95)) if key == 'p95_latency_s' else fmean(values)
    return result


def _dataset_group(identity: str) -> str:
    """Separate fixture checks from archive strata without treating each fixture as a dataset."""
    return identity.partition('_')[0] if '_' in identity else 'fixtures_or_custom'


def diagnostic_report(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Expose denominators and observed confidence without presenting a tuned threshold as validated.

    Precision curves replay the final confidence gate on fixed candidate outputs. They
    are descriptive in-sample measurements, not evidence of held-out calibration.
    """
    fresh = [row for row in records if row.get("diagnostics", {}).get("status") == "measured"]
    curves = []
    for threshold in (0.0, 0.25, 0.45, 0.6, 0.75, 0.9, 1.0):
        accepted = [
            row
            for row in fresh
            if row["diagnostics"].get("verified_claims", 0) > 0
            and not row["diagnostics"].get("failed", False)
            and row["diagnostics"].get("candidate_service")
            and float(row["diagnostics"].get("confidence", 0.0)) >= threshold
        ]
        correct = sum(
            row["diagnostics"]["candidate_service"] == row["result"]["truth"]["root_cause_service"] for row in accepted
        )
        curves.append(
            {
                "threshold": threshold,
                "accepted": len(accepted),
                "correct": correct,
                "coverage": len(accepted) / len(fresh) if fresh else 0.0,
                "precision": correct / len(accepted) if accepted else None,
            }
        )
    groups: dict[str, dict[str, object]] = {}
    for strength in sorted({str(row.get("signal_strength", "unspecified")) for row in records}):
        members = [row for row in records if row.get("signal_strength", "unspecified") == strength]
        groups[strength] = {
            "count": len(members),
            "ac_at_1": fmean(float(row["result"]["metrics"]["ac_at_1"]) for row in members),
            "metrics": _stratum_metrics(members),
        }
    retry_rows = [row for row in fresh if row["result"]["verdict"]["retry_fired"]]
    stages = [stage for row in fresh for stage in row["diagnostics"].get("stages", []) if stage["after_retry"]]
    raw_proposals = [row for row in fresh if row["diagnostics"].get("raw_validation") is not None]
    raw_blocks = [row for row in raw_proposals if row["diagnostics"]["raw_validation"]["blocked"]]
    repaired = [row for row in fresh if row["diagnostics"].get("repair_fired")]
    retrieval_rows = [
        row["diagnostics"]["initial_retrieval"]
        for row in fresh
        if row["diagnostics"].get("initial_retrieval", {}) and row["diagnostics"]["initial_retrieval"].get("eligible")
    ]
    retrieval_by_fault = {}
    for fault in sorted({str(row["fault_type"]) for row in retrieval_rows}):
        members = [row for row in retrieval_rows if row["fault_type"] == fault]
        retrieval_by_fault[fault] = {
            "count": len(members),
            **{
                f"recall_at_{k}": fmean(float(row["expected_id"] in row["retrieved_ids"][:k]) for row in members)
                for k in (1, 3, 5)
            },
            "context_recall": fmean(float(row['expected_id'] in row['retrieved_ids']) for row in members),
            "mean_context_documents": fmean(len(row['retrieved_ids']) for row in members),
        }
    return {
        "cases": len(records),
        "measured_cases": len(fresh),
        "failed_cases": sum(bool(row["diagnostics"].get("failed")) for row in fresh),
        "cached_without_diagnostics": len(records) - len(fresh),
        "code_location_labelled_cases": sum(bool(row["result"]["truth"].get("code_location")) for row in records),
        "metric_eligible_cases": {
            key: sum(key in row["result"]["metrics"] for row in records) for key in _METRIC_KEYS
        },
        "metric_scope": "macro averages over eligible cases; empty optional denominators are omitted",
        "claims": {
            "verified": sum(int(row["diagnostics"].get("verified_claims", 0)) for row in fresh),
            "published": sum(int(row["diagnostics"].get("claim_count", 0)) for row in fresh),
            "empty_claim_cases": sum(not row["diagnostics"].get("claim_count", 0) for row in fresh),
            "limit": "grounding is citation-support checking, not causal correctness",
        },
        "tool_budget": {
            "exhausted_cases": sum(any(stage.get("budget_exhausted") for stage in row["diagnostics"].get("stages", []))
                                   for row in fresh),
            "total_calls": sum(int(stage.get("tool_calls", 0)) for row in fresh
                               for stage in row["diagnostics"].get("stages", [])),
        },
        "decoy_mechanism": {
            key: sum(int(row["diagnostics"].get("knowledge_exposure", {}).get(key, 0)) for row in fresh)
            for key in ("retrieved_decoy_documents", "hypotheses_citing_decoys", "claims_citing_decoys")
        },
        "by_signal_strength": groups,
        "by_dataset": {
            dataset: {
                'count': sum(_dataset_group(row['case_id']) == dataset for row in records),
                'metrics': _stratum_metrics([row for row in records if _dataset_group(row['case_id']) == dataset]),
            }
            for dataset in sorted({_dataset_group(row['case_id']) for row in records})
        },
        "initial_retrieval": {
            "eligible_cases": len(retrieval_rows),
            "by_fault": retrieval_by_fault,
            "scope": "actual pre-diagnosis probes; ranks flatten probe order; context recall covers all probes",
        },
        "precision_coverage": curves,
        "threshold_selection": "unchanged; held-out hosted calibration remains required",
        "retry": {
            "fired": len(retry_rows),
            "denominator": len(fresh),
            "fire_rate": len(retry_rows) / len(fresh) if fresh else 0.0,
            "subsequent_cost_inr": sum(float(stage["cost_inr"]) for stage in stages),
            "subsequent_tokens": sum(int(stage["tokens"]) for stage in stages),
        },
        "remediation": {
            "raw_proposals": len(raw_proposals),
            "raw_blocked": len(raw_blocks),
            "repair_fired": len(repaired),
            "repair_valid": sum(
                not row["diagnostics"].get("final_validation", {}).get("blocked", True) for row in repaired
            ),
        },
    }
