"""Detect sustained telemetry changes deterministically so onset can guide propagation reasoning."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from nidan.models import Anomaly

_ROBUST_Z_THRESHOLD = 3.5
_SUSTAINED_RUN = 3
_MAD_SCALE = 1.4826


def normalize_counter_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert declared cumulative counters to rates so elapsed time alone cannot signal a fault.

    Counter resets restart accumulation at the current value. Duplicate or invalid
    time intervals carry no measurable rate and are excluded rather than filled.
    A rate suffix makes the derived metric explicit and prevents double conversion.
    """
    required = {"timestamp", "service", "metric", "value"}
    if not required <= set(frame.columns):
        raise ValueError("counter normalization requires timestamp, service, metric, value")
    if frame.empty:
        return frame.copy()
    chunks = []
    for (_, metric), group in frame.groupby(["service", "metric"], sort=True):
        ordered = group.sort_values("timestamp", kind="stable").copy()
        if not str(metric).endswith(("_total", "-total")):
            chunks.append(ordered)
            continue
        clock = pd.to_datetime(ordered["timestamp"], utc=True, errors="raise")
        if clock.isna().any():
            raise ValueError("counter timestamps must not be missing")
        stamps = clock.dt.as_unit("ns").astype("int64").to_numpy()
        elapsed = np.diff(stamps) / 1e9
        values = ordered["value"].astype(float).to_numpy()
        changes = np.diff(values)
        changes = np.where(changes < 0, values[1:], changes)
        valid = (elapsed > 0) & np.isfinite(changes) & (changes >= 0)
        rates = np.divide(changes, elapsed, out=np.zeros_like(changes), where=valid)
        normalized = ordered.iloc[1:].loc[valid].copy()
        normalized["value"] = rates[valid]
        normalized["metric"] = str(metric) + ":rate"
        normalized["unit"] = "per_second"
        chunks.append(normalized)
    return pd.concat(chunks, ignore_index=True)


def _robust_z(values: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    median = float(np.median(baseline))
    mad = float(np.median(np.abs(baseline - median)))
    scale = mad * _MAD_SCALE
    if scale == 0.0:
        scale = float(np.std(baseline))
    if scale == 0.0:
        scale = max(abs(median) * 1e-9, 1e-9)
    return (values - median) / scale


def _first_sustained(z_scores: np.ndarray, start: int) -> int | None:
    for index in range(start, len(z_scores) - _SUSTAINED_RUN + 1):
        window = z_scores[index : index + _SUSTAINED_RUN]
        if np.all(np.abs(window) >= _ROBUST_Z_THRESHOLD):
            return index
    return None


def fill_absent_counter_rates(frame: pd.DataFrame) -> pd.DataFrame:
    """Give a counter rate that starts late a zero rate for the earlier samples its own service already had.

    A counter series can be absent until the fault creates it: in INC-077 (a disk fault) the container's
    filesystem-write counter has no samples at all before the injection. Its own first half is then already
    the fault period, so the median/MAD baseline cannot see it. Absence of a counter means nothing was
    counted, so its rate there is zero. Only rates (normalized counters) are filled, never gauges, and only at
    timestamps where the same service reported other metrics, so a service that started late is not flagged.
    A gap shorter than a detection window is left alone: every rate loses its counter's first sample anyway.
    """
    if frame.empty:
        return frame
    chunks = [frame]
    by_service = {service: group["timestamp"].drop_duplicates().sort_values()
                  for service, group in frame.groupby("service")}
    for (service, metric), group in frame.groupby(["service", "metric"], sort=True):
        if not str(metric).endswith(":rate"):
            continue
        stamps = by_service[service]
        earlier = stamps[stamps < group["timestamp"].min()].tolist()
        if len(earlier) >= _SUSTAINED_RUN * 2:
            template = group.iloc[[0]]
            fill = template.loc[template.index.repeat(len(earlier))].copy()
            fill["timestamp"] = earlier
            fill["value"] = 0.0
            chunks.append(fill)
    return pd.concat(chunks, ignore_index=True) if len(chunks) > 1 else frame


def detect_anomalies(frame: pd.DataFrame, *, absent_counters_as_zero: bool = False) -> list[Anomaly]:
    """Find the earliest sustained robust deviation per service/metric from its own baseline.

    A median/MAD baseline is used because telemetry has spikes and heavy tails; the
    sustained-run requirement avoids making a single noisy sample an incident onset.
    absent_counters_as_zero (live telemetry): see fill_absent_counter_rates. The frozen benchmark keeps the
    default, so its results do not change.
    """
    required = {"timestamp", "service", "metric", "value"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"telemetry frame is missing columns: {', '.join(sorted(missing))}")
    if frame.empty:
        return []

    anomalies: list[Anomaly] = []
    normalized = normalize_counter_metrics(frame)
    if absent_counters_as_zero:
        normalized = fill_absent_counter_rates(normalized)
    ordered = normalized.sort_values("timestamp", kind="stable")
    for (service, metric), group in ordered.groupby(["service", "metric"], sort=True):
        values = group["value"].astype(float).to_numpy()
        timestamps = group["timestamp"].tolist()
        if len(values) < _SUSTAINED_RUN * 2:
            continue
        baseline_end = max(_SUSTAINED_RUN, len(values) // 2)
        baseline = values[:baseline_end]
        z_scores = _robust_z(values, baseline)
        onset_index = _first_sustained(z_scores, baseline_end)
        if onset_index is None:
            continue
        median = float(np.median(baseline))
        direction = "increase" if values[onset_index] >= median else "decrease"
        observed = values[onset_index : onset_index + _SUSTAINED_RUN]
        anomalies.append(
            Anomaly(
                service=str(service),
                metric=str(metric),
                onset=timestamps[onset_index],
                z_score=float(z_scores[onset_index]),
                direction=direction,
                baseline_mean=float(np.mean(baseline)),
                observed_mean=float(np.mean(observed)),
            )
        )
    return sorted(anomalies, key=lambda anomaly: (anomaly.onset, anomaly.service, anomaly.metric))


def rank_by_onset(anomalies: Iterable[Anomaly]) -> list[Anomaly]:
    """Order candidates by first signal, preserving deterministic tie-breaking."""
    return sorted(anomalies, key=lambda anomaly: (anomaly.onset, anomaly.service, anomaly.metric))
