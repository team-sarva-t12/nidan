"""Keep configuration behavior reproducible before the investigation layers are built."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from nidan.config.settings import Settings
from nidan.eval.scoring import aggregate, score_case
from nidan.models import (
    CaseResult,
    Claim,
    EntityLink,
    GroundTruth,
    Observation,
    RemediationAction,
    ServiceEdge,
    ValidationFinding,
    Verdict,
)
from nidan.signal.detection import detect_anomalies
from nidan.signal.logs import template_logs
from nidan.verify.validators import (
    validate_entity_links,
    validate_remediation,
    verify_claims,
)


def test_defaults_match_the_approved_fixture_baseline() -> None:
    """The zero-setup run must use the deterministic fixture configuration."""
    config = Settings(_env_file=None)

    assert config.data_source == "fixtures"
    assert config.llm_provider == "auto"
    assert config.llm_temperature == 0.0
    assert config.max_tool_calls == 30
    assert config.abstention_threshold == 0.45
    assert config.reconcile_mode == "agent"
    assert config.ablation_fingerprint() == config.model_dump(mode="json")


def test_result_affecting_environment_value_enters_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing an ablation knob must change the cache identity input."""
    baseline = Settings(_env_file=None)
    monkeypatch.setenv("NIDAN_RECONCILE_MODE", "naive")
    changed = Settings(_env_file=None)

    assert baseline.ablation_fingerprint() != changed.ablation_fingerprint()
    assert changed.ablation_fingerprint()["reconcile_mode"] == "naive"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("llm_temperature", 0.1),
        ("judge_sample_rate", 1.1),
        ("max_tool_calls", 0),
        ("reconcile_mode", "translate"),
        ("data_source", "remote"),
    ],
)
def test_invalid_result_controls_are_rejected(field: str, value: object) -> None:
    """Invalid controls should fail before they contaminate a run record."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value})


def test_evidence_models_preserve_claim_references() -> None:
    """Citations remain explicit data so verification can stay deterministic."""
    claim = Claim(text="ledger errors increased", evidence_ids=["obs-1"])
    link = EntityLink(
        entity="ledger",
        backend="splunk",
        backend_id="app:ledger:prod",
        method="evidence",
        evidence_ids=["obs-1"],
        confidence=0.8,
    )

    assert claim.evidence_ids == ["obs-1"]
    assert link.evidence_ids == ["obs-1"]
    with pytest.raises(ValidationError):
        Claim(text="uncited claim", unapproved_field=True)


@pytest.mark.parametrize(
    "record",
    [
        lambda: ServiceEdge(caller="frontend", callee="ledger", call_count=-1),
        lambda: EntityLink(
            entity="ledger",
            backend="splunk",
            backend_id="app:ledger:prod",
            method="evidence",
            confidence=1.1,
        ),
        lambda: ValidationFinding(check="rollback", severity="error", message="blocked"),
    ],
)
def test_domain_model_constraints_reject_invalid_evidence(record: Callable[[], object]) -> None:
    """Malformed values should not reach scoring or a later investigation node."""
    with pytest.raises(ValidationError):
        record()


def test_detection_requires_a_sustained_change_and_orders_onset() -> None:
    """A lone telemetry spike should not become an incident onset."""
    import pandas as pd

    start = datetime(2026, 1, 1, tzinfo=UTC)
    frame = pd.DataFrame(
        [
            {
                "timestamp": start + timedelta(minutes=index),
                "service": "ledger",
                "metric": "errors",
                "value": 1.0,
            }
            for index in range(12)
        ]
        + [
            {
                "timestamp": start + timedelta(minutes=index),
                "service": "ledger",
                "metric": "errors",
                "value": value,
            }
            for index, value in enumerate([20.0, 1.0, 1.0, 1.0, 1.0, 1.0], start=12)
        ]
        + [
            {
                "timestamp": start + timedelta(minutes=index),
                "service": "payments",
                "metric": "errors",
                "value": value,
            }
            for index, value in enumerate([1.0] * 12 + [10.0] * 4, start=0)
        ]
    )

    anomalies = detect_anomalies(frame)

    assert [item.service for item in anomalies] == ["payments"]
    assert anomalies[0].onset == start + timedelta(minutes=12)


def test_a_counter_that_appears_with_the_fault_is_detected_only_when_absence_counts_as_zero() -> None:
    """INC-077 (disk): the filesystem-write counter has no samples before the fault, so its own first half is
    already the fault. Live detection counts the absence as a zero rate; the frozen benchmark keeps the default."""
    import pandas as pd

    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = [{"timestamp": start + timedelta(minutes=index), "service": "checkout", "metric": "cpu", "value": 1.0}
            for index in range(24)]
    rows += [{"timestamp": start + timedelta(minutes=index), "service": "checkout",
              "metric": "container_fs_writes_bytes_total", "value": 47_000.0 * (index - 11)}
             for index in range(12, 24)]  # the counter exists only from minute 12, then grows steadily
    rows += [{"timestamp": start + timedelta(minutes=index), "service": "cart",
              "metric": "requests_total", "value": 10.0 * index} for index in range(20, 24)]  # a late, short series
    frame = pd.DataFrame(rows)

    assert detect_anomalies(frame) == [], "without filling, the series is its own (faulty) baseline"
    (anomaly,) = detect_anomalies(frame, absent_counters_as_zero=True)
    assert (anomaly.service, anomaly.metric) == ("checkout", "container_fs_writes_bytes_total:rate")
    assert anomaly.onset == start + timedelta(minutes=13) and anomaly.direction == "increase"
    assert anomaly.baseline_mean == 0.0, "nothing was written before the fault"


def test_detection_rejects_malformed_telemetry() -> None:
    """Missing columns must fail clearly instead of yielding a false clean signal."""
    import pandas as pd

    with pytest.raises(ValueError, match="timestamp"):
        detect_anomalies(pd.DataFrame({"service": ["ledger"]}))


def test_detection_returns_no_candidates_for_an_empty_valid_frame() -> None:
    """An empty telemetry window is a clean absence of evidence rather than a malformed input."""
    import pandas as pd

    frame = pd.DataFrame(columns=["timestamp", "service", "metric", "value"])

    assert detect_anomalies(frame) == []


def test_detection_does_not_flag_a_constant_series() -> None:
    """A zero-variance baseline must not become anomalous through numerical division behavior."""
    import pandas as pd

    start = datetime(2026, 1, 1, tzinfo=UTC)
    frame = pd.DataFrame(
        [
            {
                "timestamp": start + timedelta(minutes=index),
                "service": "ledger",
                "metric": "errors",
                "value": 0.0,
            }
            for index in range(12)
        ]
    )

    assert detect_anomalies(frame) == []


def test_log_templating_keeps_stack_frames_and_fault_signatures() -> None:
    """Variable request values should collapse while stack evidence remains exact."""
    records = template_logs(
        [
            {
                "service": "ledger",
                "level": "ERROR",
                "message": "KeyError request_id=48112 failed after 24 retries",
                "stack_frame": "nidan/services/ledger.py:commit_transaction:84",
            }
        ]
    )

    assert records[0]["template"] == "KeyError request_id=<ID> failed after <NUM> retries"
    assert records[0]["stack_frame"] == "nidan/services/ledger.py:commit_transaction:84"
    assert records[0]["severity"] == "error"
    assert records[0]["fault_signature"] == "code_exception"


def test_claim_verification_checks_citations_and_claimed_numbers() -> None:
    """A citation must exist and support the specific numeric fact in its sentence."""
    from nidan.models import Observation

    observation = Observation(
        observation_id="obs-1",
        kind="metric",
        source="dynatrace",
        service="unknown",
        summary="cpu rose",
        payload={"backend_id": "SERVICE-C0417B", "observed_mean": 90.0},
    )
    claims = [
        Claim(text="CPU reached 90 percent", evidence_ids=["obs-1"]),
        Claim(text="CPU reached 12 percent", evidence_ids=["obs-1"]),
        Claim(text="A fact without evidence"),
    ]

    result = verify_claims(claims, [observation])

    assert [claim.verified for claim in result] == [True, False, False]


def _ledger_pool_anomaly() -> Observation:
    return Observation(
        observation_id="a-ledger",
        kind="anomaly",
        source="prometheus",
        service="ledger",
        timestamp="2026-01-01T00:16:00+00:00",
        summary="pool_wait_ms increase at 2026-01-01T00:16:00+00:00",
        payload={"service": "ledger", "metric": "pool_wait_ms", "onset": "2026-01-01T00:16:00+00:00",
                 "z_score": 17.2381, "direction": "increase", "baseline_mean": 12.0, "observed_mean": 20.1},
        query="median/MAD sustained-run detector",
    )


def _frontend_error_anomaly() -> Observation:
    return Observation(
        observation_id="a-frontend",
        kind="anomaly",
        source="prometheus",
        service="frontend",
        summary="error_rate increase at 2026-01-01T00:17:00+00:00",
        payload={"service": "frontend", "metric": "error_rate", "onset": "2026-01-01T00:17:00+00:00",
                 "z_score": 9.5, "direction": "increase", "baseline_mean": 2.0, "observed_mean": 9.0},
    )


def test_claim_naming_a_service_absent_from_its_evidence_is_rejected() -> None:
    """The gap-analysis false positive: blaming checkout while citing a ledger anomaly.

    The old verifier passed it because the word 'service' matched a JSON key of the evidence.
    """
    claim = Claim(text="checkout service is the leading candidate for the cpu_saturation fault.",
                  evidence_ids=["a-ledger"])
    checkout = Observation(observation_id="t", kind="topology", source="tempo", service="frontend", summary="edge",
                           payload={"caller": "frontend", "callee": "checkout", "call_count": 3})

    result = verify_claims([claim], [_ledger_pool_anomaly(), checkout])

    assert result[0].verified is False
    assert "checkout" in result[0].verification_note


def test_claimed_root_cause_must_appear_in_cited_evidence_even_if_never_observed() -> None:
    """A hallucinated candidate that no tool ever returned cannot be grounded by generic words."""
    claim = Claim(text="payment-gateway is the leading candidate for the pool_wait_ms increase.",
                  evidence_ids=["a-ledger"])

    assert verify_claims([claim], [_ledger_pool_anomaly()])[0].verified is False


def test_claim_must_cite_the_observation_for_the_number_it_quotes() -> None:
    """Baseline trap: quoting one metric's number while citing another metric's observation.

    The ledger anomaly happens to contain 12.0 (its baseline), so the old verifier accepted an
    error_rate figure of 12 cited to it.
    """
    frontend = _frontend_error_anomaly().model_copy(
        update={"payload": {**_frontend_error_anomaly().payload, "observed_mean": 12.0}}
    )
    quoted = "error_rate increase reached 12"
    observations = [_ledger_pool_anomaly(), frontend]

    wrong = verify_claims([Claim(text=quoted, evidence_ids=["a-ledger"])], observations)[0]
    right = verify_claims([Claim(text=quoted, evidence_ids=["a-frontend"])], observations)[0]

    assert wrong.verified is False
    assert right.verified is True


def test_json_keys_and_timestamp_digits_do_not_count_as_support() -> None:
    """Only evidence values support a claim; key names, ids and timestamp digits are not facts."""
    keys_only = Claim(text="The metric source summary query service", evidence_ids=["a-ledger"])
    year = Claim(text="ledger pool waits reached 2026", evidence_ids=["a-ledger"])
    minute = Claim(text="ledger pool waits reached 16", evidence_ids=["a-ledger"])

    result = verify_claims([keys_only, year, minute], [_ledger_pool_anomaly()])

    assert [claim.verified for claim in result] == [False, False, False]


def test_claimed_numbers_match_evidence_at_the_claimed_precision() -> None:
    """A rounded figure is a faithful quote; a different figure at the same precision is not."""
    observations = [_ledger_pool_anomaly()]
    faithful = Claim(text="ledger pool_wait_ms has a z-score of 17.2", evidence_ids=["a-ledger"])
    altered = Claim(text="ledger pool_wait_ms has a z-score of 17.3", evidence_ids=["a-ledger"])

    result = verify_claims([faithful, altered], observations)

    assert [claim.verified for claim in result] == [True, False]


def test_times_of_day_are_checked_as_times_not_as_numbers() -> None:
    """Found in the first real-model run: true claims quoting '00:16' were rejected as numbers 00 and 16.

    A time of day must match a cited timestamp's time; a different time must still be rejected.
    """
    observations = [_ledger_pool_anomaly()]  # onset 2026-01-01T00:16:00+00:00
    claims = [
        Claim(text="ledger pool_wait_ms rose at 00:16", evidence_ids=["a-ledger"]),
        Claim(text="ledger pool_wait_ms rose at 00:16:00Z", evidence_ids=["a-ledger"]),
        Claim(text="ledger pool_wait_ms rose starting at 2026-01-01T00:16:00Z", evidence_ids=["a-ledger"]),
        Claim(text="ledger pool_wait_ms rose at 00:17", evidence_ids=["a-ledger"]),
        Claim(text="ledger pool_wait_ms rose starting at 2026-01-01T00:17:00Z", evidence_ids=["a-ledger"]),
    ]

    result = verify_claims(claims, observations)

    assert [claim.verified for claim in result] == [True, True, True, False, False]
    assert "00:17" in result[3].verification_note


def test_datetime_values_in_payloads_count_as_evidence() -> None:
    """Fixture log, metric and impact records hold datetime objects, not strings.

    The evidence walker skipped them, so a true time quoted from a log line could never verify.
    """
    start = datetime(2026, 1, 1, 0, 16, tzinfo=UTC)
    logs = Observation(
        observation_id="l1", kind="logs", source="splunk", service="unknown", summary="3 templated log records",
        payload={"backend_id": "app:177627:prod",
                 "records": [{"timestamp": start + timedelta(seconds=step), "severity": "error",
                              "template": "PoolAcquireTimeout: connection pool exhausted"} for step in range(3)]},
    )
    claims = [
        Claim(text="app:177627:prod logged PoolAcquireTimeout between 00:16:00Z and 00:16:02Z", evidence_ids=["l1"]),
        Claim(text="app:177627:prod logged PoolAcquireTimeout at 00:18", evidence_ids=["l1"]),
    ]

    assert [claim.verified for claim in verify_claims(claims, [logs])] == [True, False]


def test_correct_causal_and_impact_claims_still_verify() -> None:
    """Hardening must not reject what the evidence actually shows."""
    topology = Observation(observation_id="t", kind="topology", source="tempo", service="checkout", summary="edge",
                           payload={"caller": "checkout", "callee": "ledger", "call_count": 3})
    claims = [
        Claim(text="ledger is the leading candidate for the connection_pool fault based on the observed evidence.",
              evidence_ids=["a-ledger", "t"]),
        Claim(text="The incident also affects user-facing service frontend through the dependency path.",
              evidence_ids=["a-frontend", "t"]),
    ]

    result = verify_claims(claims, [_ledger_pool_anomaly(), _frontend_error_anomaly(), topology])

    assert [claim.verified for claim in result] == [True, True]


def test_claim_verification_rejects_an_unknown_observation_id() -> None:
    """A plausible sentence cannot pass grounding when its citation target is absent."""
    observation = Observation(
        observation_id="obs-present",
        kind="metric",
        source="prometheus",
        service="ledger",
        summary="errors increased",
        payload={"metric": "errors"},
    )
    claim = Claim(text="ledger errors increased", evidence_ids=["obs-missing"])

    result = verify_claims([claim], [observation])

    assert result[0].verified is False
    assert "obs-missing" in result[0].verification_note


def test_entity_link_consistency_requires_matching_backend_id() -> None:
    """Evidence from the right vendor must also mention the identifier being linked."""
    from nidan.models import Observation

    observation = Observation(
        observation_id="obs-2",
        kind="entity_detail",
        source="dynatrace",
        service="ledger",
        summary="ledger entity",
        payload={"backend_id": "SERVICE-C0417B"},
    )
    valid = EntityLink(
        entity="ledger",
        backend="dynatrace",
        backend_id="SERVICE-C0417B",
        method="display_name",
        evidence_ids=["obs-2"],
        confidence=0.9,
    )
    invalid = valid.model_copy(update={"backend_id": "SERVICE-OTHER"})

    assert validate_entity_links([valid], [observation]) == []
    assert validate_entity_links([invalid], [observation])[0].check == "entity_identifier_consistency"


def test_remediation_validation_separates_validity_from_effectiveness() -> None:
    """A valid privileged proposal may still need human approval and can remain effective."""
    from nidan.models import RemediationAction

    action = RemediationAction(
        action_class="rollback_configuration",
        target_service="ledger",
        description="Roll back the ledger pool configuration to the previous size",
        reversible=True,
        rollback="Restore the captured pool setting",
        requires_privilege=True,
    )
    procedures = [
        {
            "service": "ledger",
            "fault_type": "connection_pool",
            "action_class": "rollback_configuration",
            "text": "roll back pool configuration to the previous size",
        }
    ]

    findings, is_valid, would_work = validate_remediation(action, known_services={"ledger"}, procedures=procedures)

    assert len(findings) == 5
    assert is_valid is True
    assert would_work is True
    assert findings[-1].severity == "warn"


def test_remediation_blocks_unknown_target_and_missing_rollback() -> None:
    """A reversible action aimed at an unknown service cannot pass the deterministic gate."""
    from nidan.models import RemediationAction

    action = RemediationAction(
        action_class="restart_service",
        target_service="unknown",
        description="Restart service after memory growth",
        reversible=True,
        rollback="",
        requires_privilege=False,
    )
    procedures = [
        {"service": "ledger", "fault_type": "memory_leak", "action_class": "restart_service", "text": "restart service"}
    ]

    findings, is_valid, would_work = validate_remediation(action, known_services={"ledger"}, procedures=procedures)

    assert is_valid is False
    assert would_work is False
    assert {finding.check for finding in findings if finding.severity == "block"} >= {
        "target_service_exists",
        "rollback_available",
    }


def test_remediation_rejects_an_action_class_missing_from_procedures() -> None:
    """An action class outside the fixed controlled vocabulary is blocked."""
    action = RemediationAction(
        action_class="unlisted_action",
        target_service="ledger",
        description="inspect pool active idle wait counts",
        reversible=True,
        rollback="Restore the captured pool settings",
        requires_privilege=False,
    )
    procedures = [
        {
            "service": "ledger",
            "fault_type": "connection_pool",
            "action_class": "rollback_configuration",
            "text": "inspect pool active idle wait counts",
        }
    ]

    findings, is_valid, would_work = validate_remediation(action, known_services={"ledger"}, procedures=procedures)

    assert findings[0].severity == "block"
    assert is_valid is False
    assert would_work is False


_POOL_PROCEDURE = {
    "service": "ledger",
    "fault_type": "connection_pool",
    "action_class": "rollback_configuration",
    "text": "ledger connection_pool: inspect pool active idle wait counts; restore the last known pool size",
}


def _pool_rollback(**changes: object) -> RemediationAction:
    values = {
        "action_class": "rollback_configuration",
        "target_service": "ledger",
        "description": "Restore the last known pool size for ledger after inspecting pool wait counts",
        "reversible": True,
        "rollback": "Re-apply the current pool size captured before the change",
        "requires_privilege": True,
    }
    return RemediationAction(**{**values, **changes})


def _blocked(findings: list) -> set[str]:
    return {finding.check for finding in findings if finding.severity == "block"}


def test_destructive_action_is_blocked_even_when_it_shares_procedure_words() -> None:
    """The gap-analysis false positive: an irreversible destructive proposal was rated valid.

    It passed because 'the' appeared in both the description and a procedure.
    """
    action = _pool_rollback(description="delete the production database and reboot the cluster",
                            reversible=False, rollback="", requires_privilege=False)

    findings, is_valid, would_work = validate_remediation(action, known_services={"ledger"},
                                                          procedures=[_POOL_PROCEDURE])

    assert is_valid is False and would_work is False
    assert "privilege_review" in _blocked(findings)


def test_action_class_must_be_in_the_fixed_vocabulary_even_if_a_document_uses_it() -> None:
    """The vocabulary is fixed; a retrieved (possibly decoy) document cannot introduce a new class."""
    procedure = {**_POOL_PROCEDURE, "action_class": "drop_tables"}
    action = _pool_rollback(action_class="drop_tables")

    findings, is_valid, _ = validate_remediation(action, known_services={"ledger"}, procedures=[procedure])

    assert is_valid is False
    assert "action_class_controlled" in _blocked(findings)


def test_grounding_needs_a_matching_procedure_not_generic_shared_words() -> None:
    """Grounding means a procedure for this service and action exists and the proposal follows it."""
    generic = _pool_rollback(description="restart the service and watch the dashboards")
    other_service = {**_POOL_PROCEDURE, "service": "checkout"}

    generic_findings, generic_valid, _ = validate_remediation(generic, known_services={"ledger"},
                                                              procedures=[_POOL_PROCEDURE])
    scope_findings, scope_valid, _ = validate_remediation(_pool_rollback(), known_services={"ledger", "checkout"},
                                                          procedures=[other_service])

    assert generic_valid is False and "procedure_grounding" in _blocked(generic_findings)
    assert scope_valid is False and "procedure_grounding" in _blocked(scope_findings)


def test_remediation_must_target_the_diagnosed_service() -> None:
    """Fixing a different service than the leading hypothesis cannot pass as a valid action."""
    findings, is_valid, would_work = validate_remediation(
        _pool_rollback(), known_services={"ledger", "checkout"}, procedures=[_POOL_PROCEDURE],
        expected_target="checkout",
    )

    assert is_valid is False and would_work is False
    assert "target_service_exists" in _blocked(findings)


def test_placeholder_rollback_does_not_count_as_rollback_guidance() -> None:
    findings, is_valid, _ = validate_remediation(_pool_rollback(rollback="n/a"), known_services={"ledger"},
                                                 procedures=[_POOL_PROCEDURE])

    assert is_valid is False
    assert "rollback_available" in _blocked(findings)


def test_a_grounded_targeted_privileged_action_is_valid_and_would_work() -> None:
    """Hardening must still accept a proper proposal; privilege is a warning, not a block."""
    findings, is_valid, would_work = validate_remediation(
        _pool_rollback(), known_services={"ledger"}, procedures=[_POOL_PROCEDURE], expected_target="ledger",
    )

    assert is_valid is True and would_work is True
    assert len(findings) == 5
    assert [finding.severity for finding in findings if finding.check == "privilege_review"] == ["warn"]


def test_scoring_checks_top_rank_grounding_reconciliation_and_code_path() -> None:
    """Headline scores should be computed from the saved verdict and independent truth record."""
    observation = Observation(
        observation_id="obs-root",
        kind="anomaly",
        source="prometheus",
        service="checkout",
        summary="pool wait increased",
        payload={"metric": "pool_wait_ms", "z_score": 8.0},
    )
    claim = Claim(text="checkout is the root cause in nidan/services/checkout.py", evidence_ids=["obs-root"])
    entity_link = EntityLink(
        entity="checkout",
        backend="splunk",
        backend_id="app:opaque:prod",
        method="signature_correlation",
        evidence_ids=["obs-root"],
        confidence=0.8,
    )
    action = RemediationAction(
        action_class="rollback_configuration",
        target_service="checkout",
        description="Restore pool configuration",
        reversible=True,
        rollback="Restore the captured settings",
        requires_privilege=False,
    )
    truth = GroundTruth(
        root_cause_service="checkout",
        root_cause_indicator="pool wait",
        fault_type="connection_pool",
        code_location="nidan/services/checkout.py",
        true_ids={"checkout/splunk": "app:opaque:prod", "checkout/prometheus": "k8s_container:checkout"},
        hard_links=["splunk:app:opaque:prod"],
    )
    verdict = Verdict(
        answer="checkout is the leading root cause",
        entity_map={"checkout/splunk": entity_link},
        claims=[claim],
        remediation=action,
    )

    procedure = Observation(
        observation_id="procedure",
        kind="knowledge",
        source="knowledge",
        service="checkout",
        summary="runbook",
        payload={
            "service": "checkout",
            "fault_type": "connection_pool",
            "action_class": "rollback_configuration",
            "text": "Restore pool configuration",
        },
    )
    metrics = score_case(verdict, truth, [observation, procedure])

    assert metrics["ac_at_1"] == 1.0
    assert metrics["ac_at_3"] == 1.0
    assert metrics["groundedness"] == 1.0
    assert metrics["remediation_validity"] == 1.0
    assert metrics["reconciliation_recall"] == 0.5
    assert metrics["reconciliation_recall_hard"] == 1.0
    assert metrics["code_file_accuracy"] == 1.0


def test_aggregate_uses_mean_cost_and_linear_latency_percentile() -> None:
    """Run metrics should reduce per-case results with stable, documented arithmetic."""
    truth = GroundTruth(
        root_cause_service="checkout",
        root_cause_indicator="cpu",
        fault_type="cpu_saturation",
    )
    results = [
        CaseResult(
            verdict=Verdict(answer="", cost_inr=cost, latency_s=latency),
            truth=truth,
            metrics={"ac_at_1": 1.0},
        )
        for cost, latency in ((1.0, 1.0), (3.0, 2.0), (5.0, 3.0), (7.0, 4.0))
    ]

    metrics = aggregate(results)

    assert metrics["mean_cost_inr"] == 4.0
    assert metrics["p95_latency_s"] == pytest.approx(3.85)
    assert metrics["ac_at_1"] == 1.0


def test_aggregate_returns_zero_metrics_for_no_results() -> None:
    """An empty arm should still have a stable metric schema for reporting and comparison."""
    metrics = aggregate([])

    assert set(metrics) == {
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
    }
    assert set(metrics.values()) == {0.0}


@pytest.mark.parametrize(
    "field,value",
    [
        ("prompt_version", "changed"),
        ("token_pricing", {"dated": (1.0, 2.0)}),
        ("usd_to_inr", 83.0),
        ("mcp_endpoints", {"splunk": "http://vendor.test/mcp"}),
        ("mcp_tool_names", {"splunk.search": "new_tool"}),
        ("mcp_tool_arguments", {"splunk.search": {"query": "spl"}}),
        ("live_window_minutes", 45),
        ("live_result_limit", 500),
        ("live_scope", "staging"),
        ("live_metric", "other_metric"),
        ("mcp_timeout_s", 20),
        ("mcp_protocol_version", "another-version"),
        ("mcp_max_response_bytes", 1000),
    ],
)
def test_phase3_result_controls_change_cache_identity(field: str, value: object) -> None:
    from nidan.eval.cache import ResultCache

    baseline = Settings(_env_file=None)
    changed = Settings(_env_file=None, **{field: value})
    assert ResultCache.key(baseline.ablation_fingerprint(), "case") != ResultCache.key(
        changed.ablation_fingerprint(), "case"
    )


def test_secret_settings_never_enter_fingerprints_or_saved_records() -> None:
    import json

    config = Settings(
        _env_file=None,
        anthropic_api_key="secret-generator",
        openai_api_key="secret-judge",
        mcp_headers={"splunk": {"Authorization": "Bearer secret-backend"}},
        langfuse_secret_key="secret-langfuse",
    )
    assert "secret-" not in json.dumps(config.ablation_fingerprint())
    assert "secret-" not in config.model_dump_json()


@pytest.mark.parametrize(
    "metric,tolerance",
    [
        ("ac_at_1", 0.02),
        ("ac_at_3", 0.02),
        ("groundedness", 0.03),
        ("remediation_validity", 0.03),
        ("reconciliation_recall", 0.03),
        ("reconciliation_recall_hard", 0.05),
        ("code_file_accuracy", 0.0),
    ],
)
def test_gate_applies_each_quality_tolerance(metric: str, tolerance: float) -> None:
    from scripts.check_gate import FALL_TOLERANCES, RISE_TOLERANCES, check_gate

    baseline = {
        "fingerprint": {"llm_provider": "offline"},
        "cases": [{"case_id": "one"}],
        "metrics": {key: 1.0 for key in FALL_TOLERANCES | RISE_TOLERANCES},
    }
    candidate = {**baseline, "metrics": {**baseline["metrics"], metric: 1.0 - tolerance}}
    assert check_gate(baseline, candidate) == []
    candidate["metrics"][metric] -= 0.0001
    assert any(metric in error for error in check_gate(baseline, candidate))


@pytest.mark.parametrize("metric,ratio", [("mean_cost_inr", 1.25), ("p95_latency_s", 1.3)])
def test_gate_applies_cost_and_latency_increase_limits(metric: str, ratio: float) -> None:
    from scripts.check_gate import FALL_TOLERANCES, RISE_TOLERANCES, check_gate

    baseline = {
        "fingerprint": {"provider": "offline"},
        "cases": [{"case_id": "one"}],
        "metrics": {key: 1.0 for key in FALL_TOLERANCES | RISE_TOLERANCES},
    }
    candidate = {**baseline, "metrics": {**baseline["metrics"], metric: ratio}}
    assert check_gate(baseline, candidate) == []
    candidate["metrics"][metric] += 0.001
    assert any(metric in error for error in check_gate(baseline, candidate))
    baseline["metrics"][metric] = 0
    assert any(metric in error for error in check_gate(baseline, candidate))


@pytest.mark.parametrize("bad", ["missing_metric", "nan", "bool", "empty_cases", "duplicate", "config", "missing_case"])
def test_gate_rejects_incomplete_or_incomparable_runs(bad: str) -> None:
    import copy

    from scripts.check_gate import FALL_TOLERANCES, RISE_TOLERANCES, check_gate

    baseline = {
        "fingerprint": {"provider": "offline"},
        "cases": [{"case_id": "one"}],
        "metrics": {key: 1.0 for key in FALL_TOLERANCES | RISE_TOLERANCES},
    }
    candidate = copy.deepcopy(baseline)
    if bad == "missing_metric":
        candidate["metrics"].pop("ac_at_1")
    elif bad in {"nan", "bool"}:
        candidate["metrics"]["ac_at_1"] = float("nan") if bad == "nan" else True
    elif bad == "empty_cases":
        candidate["cases"] = []
    elif bad == "duplicate":
        candidate["cases"] *= 2
    elif bad == "config":
        candidate["fingerprint"]["provider"] = "other"
    else:
        candidate["cases"][0]["case_id"] = "other"
    assert check_gate(baseline, candidate)


def test_gate_blocks_a_deliberate_real_investigation_regression() -> None:
    import json

    from nidan.agent.llm import LLMResponse, OfflineProvider
    from nidan.data.fixtures import load_fixture_suite
    from nidan.eval.runner import run_ablation_arm
    from scripts.check_gate import check_gate

    class RegressedProvider(OfflineProvider):
        """Remove hypothesis generation deliberately to prove that the gate sees lost diagnosis quality."""

        def complete(self, system: str, user: str, *, cheap: bool = False) -> LLMResponse:
            if json.loads(user)["task"] == "hypothesise":
                return LLMResponse('{"hypotheses":[]}', 0, 0, "offline-rules-v1", 0)
            return super().complete(system, user, cheap=cheap)

    cases = load_fixture_suite()[:2]
    baseline = run_ablation_arm(cases, provider=OfflineProvider(), save=False)
    regressed = run_ablation_arm(cases, provider=RegressedProvider(), save=False)
    failures = check_gate(baseline, regressed)
    assert regressed["metrics"]["ac_at_1"] == 0
    assert any("ac_at_1 fell" in failure for failure in failures)


@pytest.mark.parametrize(("field", "value"), [("decoy_plausibility", 0.5), ("corpus_version", "next")])
def test_corpus_controls_change_fingerprint(field: str, value: object) -> None:
    from nidan.eval.cache import ResultCache

    first = Settings(_env_file=None)
    changed = Settings(_env_file=None, **{field: value})
    assert ResultCache.key(first.ablation_fingerprint(), "a") != ResultCache.key(changed.ablation_fingerprint(), "a")


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_invalid_decoy_plausibility_is_rejected(value: float) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, decoy_plausibility=value)


@pytest.mark.parametrize(
    "message,expected",
    [
        ('Traceback File "app/main.py", line 42', "app/main.py:42"),
        ("panic at src/main.go:17", "src/main.go:17"),
        ("ordinary 42", ""),
    ],
)
def test_stack_frames_survive_variable_number_templating(message: str, expected: str) -> None:
    row = template_logs([{"message": message, "stack_frame": None, "level": None, "severity": "ERROR"}])[0]
    assert row["stack_frame"] == expected
    assert row["severity"] == "error"


def test_retrieval_report_uses_gold_ids_and_fault_denominators() -> None:
    from nidan.eval.scoring import retrieval_report
    from nidan.knowledge.store import KnowledgeStore

    store = KnowledgeStore(
        [
            {
                "id": "a",
                "text": "pool exhausted",
                "fault_type": "connection_pool",
                "action_class": "rollback_configuration",
                "service": "ledger",
            }
        ]
    )
    queries = [{"query_id": "q", "query": "pool", "fault_type": "connection_pool", "relevant_ids": ["a", "missing"]}]
    report = retrieval_report(store, queries)
    assert report["count"] == 1
    assert report["by_fault"]["connection_pool"]["recall_at_5"] == 0.5
    with pytest.raises(ValueError, match="relevant_ids"):
        retrieval_report(store, [{**queries[0], "relevant_ids": []}])


def test_precision_coverage_undefined_precision_and_code_denominator() -> None:
    from nidan.eval.scoring import diagnostic_report

    rows = [
        {
            "case_id": "a",
            "signal_strength": "none",
            "diagnostics": {
                "status": "measured",
                "confidence": 0.6,
                "candidate_service": "ledger",
                "verified_claims": 1,
                "stages": [],
                "raw_validation": {"blocked": True},
                "repair_fired": True,
                "final_validation": {"blocked": False},
            },
            "result": {
                "truth": {"root_cause_service": "ledger", "code_location": None},
                "verdict": {"retry_fired": False},
                "metrics": {"ac_at_1": 1.0},
            },
        }
    ]
    report = diagnostic_report(rows)
    assert report["precision_coverage"][3]["precision"] == 1.0
    assert report["precision_coverage"][-1]["precision"] is None
    assert report["code_location_labelled_cases"] == 0
    assert report["remediation"]["raw_blocked"] == 1
    assert report["remediation"]["repair_valid"] == 1
    assert diagnostic_report([])["cases"] == 0
    assert report['by_dataset']['fixtures_or_custom']['count'] == 1
    assert report['by_dataset']['fixtures_or_custom']['metrics']['ac_at_1'] == 1.0


def test_posthoc_action_scoring_rejects_an_unchecked_invalid_proposal() -> None:
    """Disabling runtime validation must not award validity to an ungrounded action."""
    truth = GroundTruth(
        root_cause_service="ledger",
        root_cause_indicator="pool",
        fault_type="connection_pool",
        true_ids={"ledger/prometheus": "k8s_container:ledger"},
    )
    action = RemediationAction(
        action_class="unlisted",
        target_service="ledger",
        description="unsupported",
        reversible=True,
        rollback="",
        requires_privilege=False,
    )
    verdict = Verdict(answer="ledger", remediation=action, validation=[])
    assert score_case(verdict, truth, [])["remediation_validity"] == 0.0


def test_initial_retrieval_recall_is_separate_from_final_diagnosis() -> None:
    from nidan.eval.scoring import diagnostic_report

    row = {
        "case_id": "a",
        "diagnostics": {
            "status": "measured",
            "stages": [],
            "initial_retrieval": {
                "eligible": True,
                "fault_type": "cpu",
                "expected_id": "target",
                "retrieved_ids": ["other", "target"],
            },
        },
        "result": {"verdict": {"retry_fired": False}, "truth": {"code_location": None}, "metrics": {"ac_at_1": 0.0}},
    }
    report = diagnostic_report([row])["initial_retrieval"]
    assert report["eligible_cases"] == 1
    assert report["by_fault"]["cpu"] == {
        "count": 1, "recall_at_1": 0.0, "recall_at_3": 1.0, "recall_at_5": 1.0,
        "context_recall": 1.0, "mean_context_documents": 2.0,
    }


@pytest.mark.parametrize(("field", "value"), [("entity_probe_limit", 2), ("impact_probe_limit", 2)])
def test_initial_probe_limits_are_validated_and_fingerprinted(field: str, value: int) -> None:
    baseline = Settings(_env_file=None)
    assert Settings(_env_file=None, **{field: value}).ablation_fingerprint() != baseline.ablation_fingerprint()
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: 0})


def test_counter_normalization_suppresses_accumulation_and_preserves_gauge_changes() -> None:
    import pandas as pd

    from nidan.signal.detection import normalize_counter_metrics

    clock = pd.date_range("2026-01-01", periods=24, freq="s", tz="UTC")
    frame = pd.DataFrame({"timestamp": clock, "service": "a", "metric": "cpu_total", "value": range(24)})
    before = frame.copy(deep=True)
    normalized = normalize_counter_metrics(frame)
    assert set(normalized["metric"]) == {"cpu_total:rate"}
    assert set(normalized["value"]) == {1.0}
    assert detect_anomalies(frame) == []
    pd.testing.assert_frame_equal(frame, before)
    pd.testing.assert_frame_equal(normalize_counter_metrics(normalized), normalized)
    gauge = frame.assign(metric="queue_depth", value=[1] * 12 + [10] * 12)
    assert detect_anomalies(gauge)[0].metric == "queue_depth"


def test_counter_rate_change_has_a_deterministic_onset() -> None:
    import numpy as np
    import pandas as pd

    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=24, freq="s", tz="UTC"),
            "service": "a",
            "metric": "cpu-total",
            "value": np.cumsum([0] + [1] * 11 + [10] * 12),
        }
    )
    anomaly = detect_anomalies(frame)[0]
    assert anomaly.metric == "cpu-total:rate"
    assert anomaly.observed_mean == 10
    assert anomaly.onset == frame["timestamp"].iloc[12]


def test_counter_resets_duplicate_clocks_and_missing_time() -> None:
    import pandas as pd

    from nidan.signal.detection import normalize_counter_metrics

    clock = pd.to_datetime(
        ["2026-01-01T00:00:00Z", "2026-01-01T00:00:01Z", "2026-01-01T00:00:01Z", "2026-01-01T00:00:02Z"]
    )
    frame = pd.DataFrame({"timestamp": clock, "service": "a", "metric": "requests_total", "value": [10, 12, 1, 3]})
    assert normalize_counter_metrics(frame)["value"].tolist() == [2.0, 2.0]
    reset = frame.assign(timestamp=pd.date_range("2026-01-01", periods=4, freq="s", tz="UTC"))
    assert normalize_counter_metrics(reset)["value"].tolist() == [2.0, 1.0, 2.0]
    missing = reset.copy()
    missing.loc[1, "timestamp"] = pd.NaT
    with pytest.raises(ValueError, match="must not be missing"):
        normalize_counter_metrics(missing)
    with pytest.raises(ValueError, match="requires"):
        normalize_counter_metrics(pd.DataFrame())
    assert normalize_counter_metrics(frame.iloc[:0]).empty


def test_hypotheses_require_service_specific_signal_evidence() -> None:
    from nidan.models import Hypothesis
    from nidan.verify.validators import hypothesis_has_evidence

    hypothesis = Hypothesis(
        statement="ledger fault",
        suspected_service="ledger",
        suspected_fault="connection_pool",
        test="inspect logs",
        supported_by=["e"],
        confidence=0.8,
    )
    for kind in ["topology", "knowledge", "entity"]:
        observation = Observation(
            observation_id="e", kind=kind, source="tempo", service="ledger", summary="ledger fault"
        )
        assert not hypothesis_has_evidence(hypothesis, [observation], entity_map={})
    anomaly = Observation(observation_id="e", kind="anomaly", source="prometheus", service="ledger", summary="changed")
    assert hypothesis_has_evidence(hypothesis, [anomaly], entity_map={})
    assert not hypothesis_has_evidence(hypothesis, [anomaly.model_copy(update={"service": "other"})], entity_map={})
    metric = anomaly.model_copy(update={"kind": "metric", "payload": {"samples": []}})
    assert not hypothesis_has_evidence(hypothesis, [metric], entity_map={})
    assert hypothesis_has_evidence(
        hypothesis, [metric.model_copy(update={"payload": {"samples": [{"value": 1}]}})], entity_map={}
    )


def test_hypothesis_log_support_requires_signature_and_proven_service_scope() -> None:
    from nidan.models import Hypothesis
    from nidan.verify.validators import hypothesis_has_evidence

    hypothesis = Hypothesis(
        statement="ledger fault",
        suspected_service="ledger",
        suspected_fault="connection_pool",
        test="inspect pool",
        supported_by=["e"],
        confidence=0.8,
    )
    log = Observation(
        observation_id="e",
        kind="logs",
        source="splunk",
        service="unknown",
        summary="pool fault",
        payload={"backend_id": "app:opaque:prod", "records": [{"fault_signature": "connection_pool"}]},
    )
    assert not hypothesis_has_evidence(hypothesis, [log], entity_map={})
    link = EntityLink(
        entity="ledger",
        backend="splunk",
        backend_id="app:opaque:prod",
        method="signature_correlation",
        evidence_ids=["e"],
        confidence=0.7,
    )
    assert hypothesis_has_evidence(hypothesis, [log], entity_map={"ledger/splunk": link})
    bad = link.model_copy(update={"evidence_ids": ["missing"]})
    assert not hypothesis_has_evidence(hypothesis, [log], entity_map={"ledger/splunk": bad})
    frame = log.model_copy(
        update={
            "payload": {
                "records": [{"fault_signature": "connection_pool", "stack_frame": "nidan/services/ledger.py:42"}]
            }
        }
    )
    assert hypothesis_has_evidence(hypothesis, [frame], entity_map={})


@pytest.mark.parametrize(
    ('answer', 'top_one', 'top_three'),
    [
        ('frontend has errors. ledger is the leading candidate for cpu.', 1.0, 1.0),
        ('unknown is the leading candidate for cpu. ledger is an alternative candidate for cpu.', 0.0, 1.0),
        ('frontend is the leading candidate for cpu. The incident affects ledger.', 0.0, 0.0),
        ('ledger has errors but evidence is insufficient and the investigation abstains.', 0.0, 0.0),
        ('ledger has errors.', 0.0, 0.0),
    ],
)
def test_causal_ranking_excludes_victims_and_keeps_wrong_candidates(
    answer: str, top_one: float, top_three: float,
) -> None:
    truth = GroundTruth(root_cause_service='ledger', root_cause_indicator='', fault_type='cpu')
    measured = score_case(Verdict(answer=answer), truth, [])
    assert measured['ac_at_1'] == top_one
    assert measured['ac_at_3'] == top_three
    assert 'indicator_accuracy' not in measured


def test_precision_counts_extra_incorrect_mappings_and_missing_labels_are_not_zero() -> None:
    truth = GroundTruth(
        root_cause_service='ledger', root_cause_indicator='', fault_type='cpu',
        true_ids={'ledger/splunk': 'app:ledger'},
    )
    links = {
        'ledger/splunk': EntityLink(
            entity='ledger', backend='splunk', backend_id='app:ledger', method='name', confidence=.8
        ),
        'wrong/splunk': EntityLink(
            entity='wrong', backend='splunk', backend_id='app:wrong', method='name', confidence=.8
        ),
    }
    verdict = Verdict(answer='ledger is the leading candidate for cpu.', entity_map=links)
    measured = score_case(verdict, truth, [])
    assert measured['reconciliation_precision'] == .5
    assert measured['reconciliation_recall'] == 1.0
    report = aggregate([CaseResult(verdict=verdict, truth=truth, metrics=measured)])
    assert 'code_file_accuracy' not in report
    assert 'indicator_accuracy' not in report


def test_indicator_accuracy_requires_cited_scoped_annotated_indicator() -> None:
    truth = GroundTruth(root_cause_service='ledger', root_cause_indicator='cpu_usage', fault_type='cpu')
    observation = Observation(observation_id='metric', kind='metric', source='prometheus', service='ledger',
                              summary='cpu_usage', payload={'metric': 'cpu_usage'})
    claim = Claim(text='ledger cpu_usage increased', evidence_ids=['metric'])
    assert score_case(Verdict(answer='', claims=[claim]), truth, [observation])['indicator_accuracy'] == 1.0
    assert score_case(Verdict(answer=''), truth, [observation])['indicator_accuracy'] == 0.0


@pytest.mark.parametrize('field,value', [
    ('evaluation_version', 'guide-v2'), ('benchmark_partition', 'evaluation'),
    ('benchmark_split_seed', 'different'), ('benchmark_eval_fraction', .3),
    ('max_plan_entries', 4), ('retrieval_candidate_limit', 2), ('retrieval_signature_limit', 2),
])
def test_guide_controls_change_cache_identity(field: str, value: object) -> None:
    from nidan.eval.cache import ResultCache

    original = Settings(_env_file=None)
    changed = Settings(_env_file=None, **{field: value})
    original_key = ResultCache.key(original.ablation_fingerprint(), 'case')
    assert original_key != ResultCache.key(changed.ablation_fingerprint(), 'case')


@pytest.mark.parametrize('value', [{}, {'triage': 1}, {'triage': 0}, {'triage': True}])
def test_node_limits_require_the_fixed_complete_positive_integer_map(value: dict[str, object]) -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(_env_file=None, node_tool_limits=value)


def test_node_limit_change_invalidates_fingerprint() -> None:
    original = Settings(_env_file=None)
    changed = Settings(_env_file=None, node_tool_limits={**original.node_tool_limits, 'triage': 2})
    assert original.ablation_fingerprint() != changed.ablation_fingerprint()


def test_indicator_scoring_can_use_a_valid_reconciled_backend_identifier() -> None:
    observation = Observation(observation_id='opaque', kind='logs', source='splunk', service='unknown',
                              summary='pool exhausted', payload={'backend_id': 'vendor-id',
                                                                'records': [{'template': 'pool exhausted'}]})
    claim = Claim(text='pool exhausted', evidence_ids=['opaque'])
    truth = GroundTruth(
        root_cause_service='ledger', root_cause_indicator='pool exhausted', fault_type='connection_pool'
    )
    link = EntityLink(entity='ledger', backend='splunk', backend_id='vendor-id', method='signature_correlation',
                      confidence=.8, evidence_ids=['opaque'])
    verdict = Verdict(answer='', claims=[claim], entity_map={'ledger/splunk': link})
    assert score_case(verdict, truth, [observation])['indicator_accuracy'] == 1.0
    bad = link.model_copy(update={'evidence_ids': ['missing']})
    assert score_case(verdict.model_copy(update={'entity_map': {'ledger/splunk': bad}}), truth,
                      [observation])['indicator_accuracy'] == 0.0



def test_documented_env_example_loads_and_temperature_stays_zero(tmp_path: Path) -> None:
    """Copying .env.example to .env must start cleanly; a non-zero temperature must still fail."""
    loaded = Settings(_env_file=".env.example")
    assert loaded.llm_temperature == 0.0
    bad = tmp_path / "bad.env"
    bad.write_text("NIDAN_LLM_TEMPERATURE=0.7\n")
    with pytest.raises(ValidationError):
        Settings(_env_file=str(bad))
