"""Compare ablation records and call out multi-setting comparisons that confound attribution."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from nidan.eval.scoring import metric_delta


def compare_runs(before: Mapping[str, object], after: Mapping[str, object]) -> dict[str, object]:
    """Report aggregate metric changes and per-case AC@1 flips between two saved runs."""
    before_fingerprint = _mapping(before.get("fingerprint"))
    after_fingerprint = _mapping(after.get("fingerprint"))
    changed = sorted(
        key
        for key in before_fingerprint.keys() | after_fingerprint.keys()
        if before_fingerprint.get(key) != after_fingerprint.get(key)
    )
    before_metrics = _mapping(before.get("metrics"))
    after_metrics = _mapping(after.get("metrics"))
    before_cases = _case_metrics(before.get("cases"))
    after_cases = _case_metrics(after.get("cases"))
    flips = []
    for case_id in sorted(before_cases.keys() & after_cases.keys()):
        old = before_cases[case_id].get("ac_at_1")
        new = after_cases[case_id].get("ac_at_1")
        if old != new:
            flips.append({"case_id": case_id, "before_ac_at_1": old, "after_ac_at_1": new})
    warnings = ["more than one setting differs; this comparison is confounded"] if len(changed) > 1 else []
    if before_cases.keys() != after_cases.keys():
        warnings.append("case sets differ; paired conclusions use shared cases only")
    paired = []
    before_rows = {row["case_id"]: row for row in before.get("cases", [])}
    after_rows = {row["case_id"]: row for row in after.get("cases", [])}
    for case_id in sorted(before_cases.keys() & after_cases.keys()):
        old = _mapping(_mapping(before_rows[case_id].get("result")).get("verdict"))
        new = _mapping(_mapping(after_rows[case_id].get("result")).get("verdict"))
        paired.append(
            {
                "case_id": case_id,
                "outcome_change": float(after_cases[case_id].get("ac_at_1", 0.0))
                - float(before_cases[case_id].get("ac_at_1", 0.0)),
                "incremental_cost_inr": float(new.get("cost_inr", 0.0)) - float(old.get("cost_inr", 0.0)),
                "before_retry": bool(old.get("retry_fired")),
                "after_retry": bool(new.get("retry_fired")),
            }
        )
    return {
        "changed_settings": changed,
        "metric_deltas": metric_delta(before_metrics, after_metrics),
        "case_flips": flips,
        "warnings": warnings,
        "paired_cases": paired,
        "improved_cases": sum(row["outcome_change"] > 0 for row in paired),
        "regressed_cases": sum(row["outcome_change"] < 0 for row in paired),
    }


def _mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _case_metrics(value: object) -> dict[str, Mapping[str, object]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return {}
    result = {}
    for item in value:
        if not isinstance(item, Mapping):
            continue
        case_id = item.get("case_id")
        case_result = _mapping(item.get("result"))
        metrics = _mapping(case_result.get("metrics"))
        if isinstance(case_id, str) and metrics:
            result[case_id] = metrics
    return result


def _main(argv: Sequence[str] | None = None) -> None:
    """Compare two saved arms from the command line while preserving the full delta report."""
    parser = argparse.ArgumentParser(description="Compare two Nidan evaluation runs.")
    parser.add_argument("before", type=Path, help="Earlier run JSON file.")
    parser.add_argument("after", type=Path, help="Later run JSON file.")
    arguments = parser.parse_args(argv)
    before = json.loads(arguments.before.read_text(encoding="utf-8"))
    after = json.loads(arguments.after.read_text(encoding="utf-8"))
    result = compare_runs(before, after)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
