"""Import one RCAEval traces.csv file or all traces.csv files under a directory into Tempo."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from urllib.parse import unquote, urlsplit

import httpx

_HEX = re.compile(r"[0-9a-fA-F]+")
_BATCH_SIZE = 500
_SCOPE_NAME = "nidan.rcaeval.csv_import"
_OTLP_ENV_KEYS = {
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    "OTEL_EXPORTER_OTLP_HEADERS",
}


def _read_env_file(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    values = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            entry = line.strip()
            if not entry or entry.startswith("#"):
                continue
            if entry.startswith("export "):
                entry = entry[7:].lstrip()
            key, separator, value = entry.partition("=")
            if not separator or key.strip() not in _OTLP_ENV_KEYS:
                continue
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            elif " #" in value:
                value = value.split(" #", 1)[0].rstrip()
            values[key.strip()] = value
    return values


def _config_value(name: str, file_values: Mapping[str, str]) -> str:
    return os.environ.get(name) or file_values.get(name, "")


def _hex_id(value: str, length: int, field: str, *, optional: bool = False) -> str | None:
    value = value.strip()
    if optional and not value:
        return None
    if len(value) != length or not _HEX.fullmatch(value):
        raise ValueError(f"{field} must be {length} hexadecimal characters")
    return bytes.fromhex(value).hex()


def _span(
    row: Mapping[str, str],
    row_number: int,
    timestamp_shift_ns: int = 0,
) -> tuple[str, dict[str, object]]:
    try:
        trace_id = _hex_id(row.get("traceID") or "", 32, "traceID")
        span_id = _hex_id(row.get("spanID") or "", 16, "spanID")
        parent_span_id = _hex_id(row.get("parentSpanID") or "", 16, "parentSpanID", optional=True)
        service = (row.get("serviceName") or "").strip()
        if not service:
            raise ValueError("serviceName must not be empty")

        start_time = (row.get("startTime") or "").strip()
        if start_time:
            start_us = int(start_time)
        else:
            start_us = int(row["startTimeMillis"]) * 1000
        duration_us = int(row["duration"])
        if start_us < 0 or duration_us < 0:
            raise ValueError("timestamps and duration must not be negative")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid CSV row {row_number}: {exc}") from exc

    start_ns = start_us * 1000 + timestamp_shift_ns
    span: dict[str, object] = {
        "traceId": trace_id,
        "spanId": span_id,
        "name": (row.get("operationName") or "").strip() or (row.get("methodName") or "").strip() or service,
        "kind": 1,
        "startTimeUnixNano": str(start_ns),
        "endTimeUnixNano": str(start_ns + duration_us * 1000),
    }
    if parent_span_id is not None:
        span["parentSpanId"] = parent_span_id

    attributes = []
    for column in ("methodName", "statusCode", "time"):
        value = (row.get(column) or "").strip()
        if value:
            attributes.append({"key": f"rcaeval.{column}", "value": {"stringValue": value}})
    if attributes:
        span["attributes"] = attributes
    return service, span


def _batches(
    reader: Iterator[dict[str, str]],
    batch_size: int,
    timestamp_shifts_ns: Mapping[str, int] | None = None,
) -> Iterator[tuple[int, dict[str, list[dict[str, object]]]]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    count = 0
    for row_number, row in enumerate(reader, start=2):
        service, span = _span(row, row_number)
        if timestamp_shifts_ns is not None:
            shift_ns = timestamp_shifts_ns[str(span["traceId"])]
            span["startTimeUnixNano"] = str(int(span["startTimeUnixNano"]) + shift_ns)
            span["endTimeUnixNano"] = str(int(span["endTimeUnixNano"]) + shift_ns)
        grouped[service].append(span)
        count += 1
        if count == batch_size:
            yield count, dict(grouped)
            grouped.clear()
            count = 0
    if count:
        yield count, dict(grouped)


def _validate_columns(reader: csv.DictReader) -> None:
    columns = set(reader.fieldnames or [])
    required = {"traceID", "spanID", "serviceName", "duration"}
    if not required <= columns or not ({"startTime", "startTimeMillis"} & columns):
        raise ValueError("CSV must include traceID, spanID, serviceName, duration, and startTime or startTimeMillis")


def _trace_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise ValueError(f"input path is not a file or directory: {input_path}")
    files = sorted(path for path in input_path.rglob("traces.csv") if path.is_file())
    if not files:
        raise ValueError(f"no traces.csv files found under {input_path}")
    return files


def _latest_span_ends_by_trace(csv_files: Sequence[Path]) -> dict[str, int]:
    latest_ends: dict[str, int] = {}
    for csv_file in csv_files:
        with csv_file.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            _validate_columns(reader)
            for row_number, row in enumerate(reader, start=2):
                try:
                    _, span = _span(row, row_number)
                except ValueError as exc:
                    raise ValueError(f"{csv_file}: {exc}") from exc
                trace_id = str(span["traceId"])
                end_ns = int(span["endTimeUnixNano"])
                latest_ends[trace_id] = max(latest_ends.get(trace_id, 0), end_ns)
    if not latest_ends:
        raise ValueError("CSV input contains no spans")
    return latest_ends


def _endpoint(file_values: Mapping[str, str]) -> str:
    traces_endpoint = _config_value("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", file_values).strip()
    if traces_endpoint:
        endpoint = traces_endpoint
    else:
        base_endpoint = _config_value("OTEL_EXPORTER_OTLP_ENDPOINT", file_values).strip()
        if not base_endpoint:
            raise ValueError(
                "set OTEL_EXPORTER_OTLP_ENDPOINT or OTEL_EXPORTER_OTLP_TRACES_ENDPOINT "
                "in the process environment or --env-file"
            )
        endpoint = base_endpoint.rstrip("/")
        if not endpoint.endswith("/v1/traces"):
            endpoint += "/v1/traces"

    parsed = urlsplit(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("OTLP endpoint must be an HTTP(S) URL")
    return endpoint


def _headers(file_values: Mapping[str, str]) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    configured = _config_value("OTEL_EXPORTER_OTLP_HEADERS", file_values)
    for entry in configured.split(","):
        if not entry.strip():
            continue
        key, separator, value = entry.partition("=")
        if not separator or not key.strip():
            raise ValueError("OTEL_EXPORTER_OTLP_HEADERS must contain comma-separated key=value pairs")
        headers[key.strip()] = unquote(value.strip())
    return headers


def _payload(grouped: Mapping[str, list[dict[str, object]]]) -> dict[str, object]:
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": service}},
                    ],
                },
                "scopeSpans": [
                    {
                        "scope": {"name": _SCOPE_NAME},
                        "spans": spans,
                    },
                ],
            }
            for service, spans in sorted(grouped.items())
        ],
    }


def _send(client: httpx.Client, endpoint: str, grouped: Mapping[str, list[dict[str, object]]]) -> int:
    span_count = sum(len(spans) for spans in grouped.values())
    response = client.post(endpoint, json=_payload(grouped))
    response.raise_for_status()
    result = response.json() if response.content else {}
    if not isinstance(result, dict):
        raise RuntimeError("Tempo returned a malformed OTLP response")
    partial = result.get("partialSuccess", {})
    if isinstance(partial, dict):
        rejected = int(partial.get("rejectedSpans", 0))
        if rejected:
            message = partial.get("errorMessage", "")
            raise RuntimeError(f"Tempo rejected {rejected} spans: {message}")
    return span_count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_path", type=Path, help="RCAEval traces.csv file or directory containing trace files")
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="OTLP settings file (default: .env); process environment takes precedence",
    )
    parser.add_argument("--batch-size", type=int, default=_BATCH_SIZE, help="spans per OTLP request (default: 500)")
    parser.add_argument("--dry-run", action="store_true", help="validate and count spans without sending them")
    parser.add_argument(
        "--preserve-timestamps",
        action="store_true",
        help="keep original CSV timestamps instead of shifting the latest span end to now",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        csv_files = _trace_files(args.input_path)
        latest_ends_by_trace = _latest_span_ends_by_trace(csv_files)
        env_file_values = _read_env_file(args.env_file)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"Import failed: {exc}", file=sys.stderr)
        return 1
    timestamp_shifts_ns = None
    if not args.preserve_timestamps:
        import_time_ns = time.time_ns()
        timestamp_shifts_ns = {
            trace_id: import_time_ns - latest_end_ns
            for trace_id, latest_end_ns in latest_ends_by_trace.items()
        }

    endpoint = ""
    client: httpx.Client | None = None
    if not args.dry_run:
        try:
            endpoint = _endpoint(env_file_values)
            client = httpx.Client(timeout=30.0, headers=_headers(env_file_values))
        except ValueError as exc:
            parser.error(str(exc))

    total = 0
    services: set[str] = set()
    try:
        for csv_file in csv_files:
            with csv_file.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                _validate_columns(reader)
                for count, grouped in _batches(reader, args.batch_size, timestamp_shifts_ns):
                    services.update(grouped)
                    if client is not None:
                        total += _send(client, endpoint, grouped)
                        print(f"Published {total} spans")
                    else:
                        total += count
    except (OSError, UnicodeError, ValueError, httpx.HTTPError, RuntimeError) as exc:
        print(f"Import failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if client is not None:
            client.close()

    action = "Validated" if args.dry_run else "Published"
    print(f"{action} {total} spans across {len(services)} services.")
    if args.dry_run:
        print("Services: " + ", ".join(sorted(services)))
        print(f"Trace files: {len(csv_files)}")
    if args.preserve_timestamps:
        print("Original CSV timestamps preserved.")
    else:
        print("Shifted each trace so its latest span ends at import time.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
