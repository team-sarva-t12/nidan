"""Enforce baseline tolerances without allowing missing or incomparable evidence to pass CI."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

FALL_TOLERANCES = {
    "ac_at_1": 0.02,
    "ac_at_3": 0.02,
    "groundedness": 0.03,
    "remediation_validity": 0.03,
    "reconciliation_recall": 0.03,
    "reconciliation_recall_hard": 0.05,
    "code_file_accuracy": 0.0,
}
RISE_TOLERANCES = {"mean_cost_inr": 0.25, "p95_latency_s": 0.30}


def check_gate(baseline: Mapping[str, object], candidate: Mapping[str, object]) -> list[str]:
    """Fail closed on metric, case-set or configuration drift before applying numerical tolerances."""
    failures = []
    for label, record in (("baseline", baseline), ("candidate", candidate)):
        if not isinstance(record.get("fingerprint"), Mapping) or not record["fingerprint"]:
            failures.append(f"{label}: missing fingerprint")
    if baseline.get("fingerprint") != candidate.get("fingerprint"):
        failures.append("fingerprints differ; regression comparison requires the same configuration")
    case_sets = []
    for label, record in (("baseline", baseline), ("candidate", candidate)):
        cases = record.get("cases")
        if not isinstance(cases, list) or not cases:
            failures.append(f"{label}: no case records")
            case_sets.append(set())
            continue
        identities = [case.get("case_id") if isinstance(case, Mapping) else None for case in cases]
        if any(not isinstance(identity, str) or not identity for identity in identities):
            failures.append(f"{label}: invalid case identity")
            case_sets.append(set())
            continue
        case_sets.append(set(identities))
        if len(case_sets[-1]) != len(cases):
            failures.append(f"{label}: duplicate cases")
    if case_sets[0] != case_sets[1]:
        failures.append("case sets differ; missing cases cannot pass the gate")
    for metric, tolerance in {**FALL_TOLERANCES, **RISE_TOLERANCES}.items():
        values = []
        for label, record in (("baseline", baseline), ("candidate", candidate)):
            metrics = record.get("metrics")
            value = metrics.get(metric) if isinstance(metrics, Mapping) else None
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                failures.append(f"{label}: missing or invalid {metric}")
                values = []
                break
            if metric in FALL_TOLERANCES and value > 1:
                failures.append(f"{label}: {metric} must be between zero and one")
            values.append(float(value))
        if len(values) != 2:
            continue
        old, new = values
        if metric in FALL_TOLERANCES and new < old - tolerance - 1e-12:
            failures.append(f"{metric} fell from {old:.6f} to {new:.6f} (tolerance {tolerance})")
        if metric in RISE_TOLERANCES and new > old * (1 + tolerance) + 1e-12:
            failures.append(f"{metric} rose from {old:.6f} to {new:.6f} (tolerance {tolerance:.0%})")
    return failures


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a fixture run against the approved reference.")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("data/baseline.json"))
    args = parser.parse_args(argv)
    try:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
        if not isinstance(baseline, dict) or not isinstance(candidate, dict):
            raise TypeError("Run records must be JSON objects")
        failures = check_gate(baseline, candidate)
    except (OSError, ValueError, TypeError) as exc:
        print(json.dumps({"passed": False, "errors": [str(exc)]}))
        return 1
    print(json.dumps({"passed": not failures, "errors": failures}, sort_keys=True))
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(_main())
