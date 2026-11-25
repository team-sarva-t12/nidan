"""Directly upload wide-format RCAEval CSV data to a Prometheus remote-write endpoint."""

from __future__ import annotations

import argparse
import math
import struct
import time
from collections.abc import Iterable
from pathlib import Path

import httpx
import snappy

from nidan.config.settings import settings
from nidan.data.file_discovery import discover_files
from nidan.data.prometheus_exporter import read_wide_csv

_MAX_BATCH_SAMPLES = 5000


def _varint(value: int) -> bytes:
    if value < 0:
        value += 1 << 64
    output = bytearray()
    while value >= 0x80:
        output.append((value & 0x7F) | 0x80)
        value >>= 7
    output.append(value)
    return bytes(output)


def _field_bytes(field_number: int, value: bytes) -> bytes:
    return _varint(field_number << 3 | 2) + _varint(len(value)) + value


def _label(name: str, value: str) -> bytes:
    label_name = name.encode("utf-8")
    label_value = value.encode("utf-8")
    return _field_bytes(1, label_name) + _field_bytes(2, label_value)


def _sample(value: float, timestamp_ms: int) -> bytes:
    sample_value = struct.pack("<d", value)
    sample = _varint(1 << 3 | 1) + sample_value
    sample += _varint(2 << 3) + _varint(timestamp_ms)
    return sample


def encode_timeseries(metric: str, labels: dict[str, str], timestamp_ms: int, value: float) -> bytes:
    """Encode one Prometheus TimeSeries using the remote-write protobuf wire format."""
    label_fields = [_label("__name__", metric)]
    label_fields.extend(_label(name, item) for name, item in sorted(labels.items()))
    labels_bytes = b"".join(_field_bytes(1, item) for item in label_fields)

    sample_bytes = _field_bytes(2, _sample(value, timestamp_ms))
    return labels_bytes + sample_bytes


def encode_write_request(timeseries: Iterable[bytes]) -> bytes:
    """Encode a Snappy-ready Prometheus WriteRequest protobuf body."""
    body = b"".join(_field_bytes(1, item) for item in timeseries)
    return body


def encode_snappy_request(samples: Iterable[tuple[str, dict[str, str], int, float]]) -> bytes:
    timeseries = (
        encode_timeseries(metric, labels, timestamp_ms, value)
        for metric, labels, timestamp_ms, value in samples
    )
    return snappy.compress(encode_write_request(timeseries))


def upload_remote_write(
    csv_path: str | Path,
    *,
    namespace: str,
    url: str,
    username: str,
    token: str,
    timeout_s: float = 30.0,
    shift_to_now: bool = False,
) -> int:
    """Upload one metrics CSV or all nested ``metrics.csv`` files in bounded batches."""
    if not url or not url.strip():
        raise ValueError("NIDAN_PROMETHEUS_REMOTE_WRITE_URL is required")
    if not username or not username.strip():
        raise ValueError("NIDAN_PROMETHEUS_REMOTE_WRITE_USERNAME is required")
    if not token:
        raise ValueError("NIDAN_PROMETHEUS_REMOTE_WRITE_TOKEN is required")

    input_path = Path(csv_path).expanduser()
    files = discover_files(input_path, pattern="metrics.csv")
    source_root = input_path if input_path.is_dir() else None
    original_start: int | None = None
    original_end: int | None = None
    if shift_to_now:
        for file_path in files:
            samples = read_wide_csv(file_path, namespace)
            if samples:
                file_start = min(sample[2] for sample in samples)
                file_end = max(sample[2] for sample in samples)
                original_start = file_start if original_start is None else min(original_start, file_start)
                original_end = file_end if original_end is None else max(original_end, file_end)
    replay_start = None
    if original_start is not None and original_end is not None:
        replay_start = int(time.time() * 1000) - (original_end - original_start)

    uploaded = 0
    batch: list[tuple[str, dict[str, str], int, float]] = []

    with httpx.Client(timeout=timeout_s, auth=(username, token), follow_redirects=False) as client:
        for file_path in files:
            source = file_path.relative_to(source_root).parent.as_posix() if source_root else None
            for metric, labels, timestamp_ms, value in read_wide_csv(file_path, namespace):
                if not math.isfinite(value):
                    continue
                if source is not None:
                    labels = {**labels, "source": source}
                if replay_start is not None and original_start is not None:
                    timestamp_ms = replay_start + (timestamp_ms - original_start)
                batch.append((metric, labels, timestamp_ms, value))
                if len(batch) >= _MAX_BATCH_SAMPLES:
                    uploaded += _send_batch(client, url, batch)
                    batch = []
        if batch:
            uploaded += _send_batch(client, url, batch)
    return uploaded


def _send_batch(
    client: httpx.Client,
    url: str,
    samples: list[tuple[str, dict[str, str], int, float]],
) -> int:
    body = encode_snappy_request(samples)
    response = client.post(
        url,
        content=body,
        headers={
            "Content-Type": "application/x-protobuf",
            "Content-Encoding": "snappy",
            "X-Prometheus-Remote-Write-Version": "0.1.0",
        },
    )
    if response.is_error:
        detail = response.text.strip().replace("\n", " ")[:500]
        raise RuntimeError(f"Grafana Cloud remote-write failed: HTTP {response.status_code}: {detail}")
    return len(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description="Push wide-format RCAEval CSV metrics directly to Grafana Cloud")
    parser.add_argument("--path", "--csv", dest="csv_path", required=True,
                        help="Metrics CSV or directory containing nested metrics.csv files")
    parser.add_argument("--namespace", default="rcaeval")
    parser.add_argument("--url", default=settings.prometheus_remote_write_url)
    parser.add_argument("--username", default=settings.prometheus_remote_write_username)
    parser.add_argument("--token", default=settings.prometheus_remote_write_token.get_secret_value())
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument(
        "--shift-to-now",
        action="store_true",
        help="Replay the CSV timeline ending at the current time",
    )
    arguments = parser.parse_args()

    uploaded = upload_remote_write(
        arguments.csv_path,
        namespace=arguments.namespace,
        url=arguments.url,
        username=arguments.username,
        token=arguments.token,
        timeout_s=arguments.timeout,
        shift_to_now=arguments.shift_to_now,
    )
    print(f"Uploaded {uploaded} samples to Grafana Cloud remote-write.", flush=True)


if __name__ == "__main__":
    main()
