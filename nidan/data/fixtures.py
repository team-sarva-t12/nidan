"""Generate labelled incidents with controlled signal strength for reproducible evaluation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from nidan.access.entities import EntityRegistry
from nidan.config.settings import settings

_FAULTS = ("connection_pool", "cpu_saturation", "memory_leak", "code_exception")
_TIMESTEPS = 24


def _case(index: int) -> dict[str, object]:
    """Build one incident with a fixed seed so its telemetry is stable across runs."""
    category = "easy" if index < 4 else "hard" if index < 8 else "masked_origin"
    seed = 4100 + index
    rng = np.random.default_rng(seed)
    services = ["frontend", "checkout", "ledger"]
    root_cause = services[2] if category == "masked_origin" else services[(index % 2) + 1]
    fault = _FAULTS[index % len(_FAULTS)]
    onset_index = 16
    onset = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=index * 30 + onset_index)
    start = onset - timedelta(minutes=onset_index)
    rows: list[dict[str, object]] = []
    for service_index, service in enumerate(services):
        metric = "error_rate" if service == "frontend" else "cpu_pct" if fault == "cpu_saturation" else "pool_wait_ms"
        baseline = 2.0 if metric == "error_rate" else 40.0 if metric == "cpu_pct" else 12.0
        noise = rng.normal(0.0, 0.45, _TIMESTEPS)
        values = baseline + noise
        if category == "masked_origin":
            if service == root_cause:
                values[onset_index:] += rng.normal(0.2, 0.15, _TIMESTEPS - onset_index)
            elif service == "frontend":
                values[onset_index:] += 7.0 + rng.normal(0.0, 0.5, _TIMESTEPS - onset_index)
            elif service == "checkout":
                values[onset_index:] += 4.0 + rng.normal(0.0, 0.4, _TIMESTEPS - onset_index)
        elif service == root_cause:
            strength = 8.0 if category == "easy" else 3.0
            values[onset_index:] += strength + rng.normal(0.0, 0.7, _TIMESTEPS - onset_index)
        elif category == "hard" and service == "frontend":
            values[onset_index + 2 :] += 2.2 + rng.normal(0.0, 0.4, _TIMESTEPS - onset_index - 2)
        for step, value in enumerate(values):
            rows.append(
                {
                    "timestamp": start + timedelta(minutes=step),
                    "service": service,
                    "metric": metric,
                    "value": float(value),
                    "unit": "%" if metric in {"error_rate", "cpu_pct"} else "ms",
                }
            )

    entity_map = EntityRegistry(
        services,
        opaque_fraction=settings.opaque_fraction,
        alias_fraction=settings.alias_fraction,
        aliases={"ledger": "app:gl-core:prod"},
    )
    edges = [
        {"caller": "frontend", "callee": "checkout", "call_count": 1200},
        {"caller": "checkout", "callee": "ledger", "call_count": 850},
    ]
    fault_lines = {
        "connection_pool": "PoolAcquireTimeout: connection pool exhausted",
        "cpu_saturation": "WorkerLoop: sustained CPU saturation",
        "memory_leak": "Allocator: resident memory growth exceeded budget",
        "code_exception": f"{root_cause.title()}Writer: KeyError in commit_transaction",
    }
    logs = [
        {
            "timestamp": onset + timedelta(seconds=step),
            "service": root_cause,
            "level": "ERROR",
            "message": fault_lines[fault],
            "stack_frame": f"nidan/services/{root_cause}.py:commit_transaction:84" if fault == "code_exception" else "",
        }
        for step in range(3)
    ]
    if category != "easy":
        logs.append(
            {
                "timestamp": onset + timedelta(minutes=1),
                "service": "frontend",
                "level": "WARN",
                "message": "Request latency increased after dependency slowdown request_id=48112",
                "stack_frame": "",
            }
        )
    impact = [
        {
            "timestamp": onset + timedelta(minutes=1),
            "service": "frontend",
            "symptom": "checkout requests exceed the user latency objective",
        }
    ]
    ground_truth = {
        "root_cause_service": root_cause,
        "root_cause_indicator": fault_lines[fault],
        "fault_type": fault,
        "code_location": f"nidan/services/{root_cause}.py" if fault == "code_exception" else None,
        "true_ids": entity_map.truth_ids(),
        "hard_links": entity_map.hard_links(),
    }
    return {
        "case_id": f"fixture-{index + 1:02d}",
        "seed": seed,
        "category": category,
        "services": services,
        "metrics": pd.DataFrame(rows),
        "logs": logs,
        "edges": edges,
        "impact": impact,
        "entities": entity_map,
        "ground_truth": ground_truth,
        "signal_strength": "weak" if category == "masked_origin" else "strong",
    }


def load_fixture_suite() -> list[dict[str, object]]:
    """Return the approved twelve-case mix without consulting a benchmark or network."""
    return [_case(index) for index in range(12)]
