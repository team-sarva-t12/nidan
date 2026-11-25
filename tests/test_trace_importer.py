from scripts.import_traces_to_tempo import _batches, _span


def test_span_uses_hex_trace_ids_for_otlp_json() -> None:
    service, span = _span(
        {
            "traceID": "A" * 32,
            "spanID": "B" * 16,
            "parentSpanID": "C" * 16,
            "serviceName": "checkout",
            "startTime": "1705353846065999",
            "duration": "186",
        },
        2,
    )

    assert service == "checkout"
    assert span["traceId"] == "a" * 32
    assert span["spanId"] == "b" * 16
    assert span["parentSpanId"] == "c" * 16


def test_batches_shift_each_trace_independently() -> None:
    rows = iter(
        [
            {
                "traceID": "a" * 32,
                "spanID": "1" * 16,
                "serviceName": "checkout",
                "startTime": "100",
                "duration": "2",
            },
            {
                "traceID": "a" * 32,
                "spanID": "2" * 16,
                "serviceName": "checkout",
                "startTime": "110",
                "duration": "3",
            },
            {
                "traceID": "b" * 32,
                "spanID": "3" * 16,
                "serviceName": "frontend",
                "startTime": "50",
                "duration": "4",
            },
        ]
    )
    target_end_ns = 10_000_000
    shifts = {
        "a" * 32: target_end_ns - 113_000,
        "b" * 32: target_end_ns - 54_000,
    }

    _, grouped = next(_batches(rows, batch_size=10, timestamp_shifts_ns=shifts))
    spans = [span for service_spans in grouped.values() for span in service_spans]
    latest_end_by_trace = {}
    for span in spans:
        trace_id = str(span["traceId"])
        latest_end_by_trace[trace_id] = max(
            latest_end_by_trace.get(trace_id, 0),
            int(span["endTimeUnixNano"]),
        )

    assert latest_end_by_trace == {"a" * 32: target_end_ns, "b" * 32: target_end_ns}
    checkout_spans = grouped["checkout"]
    assert int(checkout_spans[1]["startTimeUnixNano"]) - int(checkout_spans[0]["startTimeUnixNano"]) == 10_000
