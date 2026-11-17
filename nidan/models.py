"""Shared domain records keep tool evidence, reasoning, and scoring on one contract."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolError(Exception):
    """Signal an expected tool failure that the agent can repair or report."""


class _DomainModel(BaseModel):
    """Reject unknown fields so saved evidence cannot drift silently between layers."""

    model_config = ConfigDict(extra="forbid")


class Observation(_DomainModel):
    """Represent one reproducible backend result that later claims can cite."""

    observation_id: str
    kind: str
    source: str
    service: str
    timestamp: datetime | None = None
    summary: str
    payload: dict[str, object] = Field(default_factory=dict)
    query: str | None = None


class Anomaly(_DomainModel):
    """Preserve onset and direction so propagation can distinguish origin from victims."""

    service: str
    metric: str
    onset: datetime
    z_score: float
    direction: str
    baseline_mean: float
    observed_mean: float


class ServiceEdge(_DomainModel):
    """Keep dependency direction explicit because reversing it misattributes faults."""

    caller: str
    callee: str
    call_count: int = Field(ge=0)


class Hypothesis(_DomainModel):
    """Require a falsifiable test and explicit evidence references for each candidate cause."""

    statement: str
    suspected_service: str
    suspected_fault: str
    test: str
    supported_by: list[str] = Field(default_factory=list)
    refuted_by: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class Claim(_DomainModel):
    """Carry citations with each factual sentence so deterministic grounding can inspect it."""

    text: str
    evidence_ids: list[str] = Field(default_factory=list)
    verified: bool = False
    verification_note: str = ""


class EntityLink(_DomainModel):
    """Record an evidence-backed mapping between a canonical service and a vendor identifier."""

    entity: str
    backend: str
    backend_id: str
    method: str
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class RemediationAction(_DomainModel):
    """Represent a proposed, reviewable action without executing it against a system."""

    action_class: str
    target_service: str
    description: str
    reversible: bool
    rollback: str
    requires_privilege: bool


class ValidationFinding(_DomainModel):
    """Report a deterministic remediation check with a machine-readable severity."""

    check: str
    severity: Literal["info", "warn", "block"]
    message: str


class Verdict(_DomainModel):
    """Capture the investigator's answer and the evidence and checks that constrain it."""

    answer: str
    entity_map: dict[str, EntityLink] = Field(default_factory=dict)
    claims: list[Claim] = Field(default_factory=list)
    remediation: RemediationAction | None = None
    validation: list[ValidationFinding] = Field(default_factory=list)
    retry_fired: bool = False
    cost_inr: float = Field(default=0.0, ge=0.0)
    latency_s: float = Field(default=0.0, ge=0.0)


class GroundTruth(_DomainModel):
    """Keep benchmark labels separate from agent-visible observations."""

    root_cause_service: str
    root_cause_indicator: str
    fault_type: str
    code_location: str | None = None
    true_ids: dict[str, str] = Field(default_factory=dict)
    hard_links: list[str] = Field(default_factory=list)


class CaseResult(_DomainModel):
    """Pair one verdict with scoring-only truth and computed per-case measurements."""

    verdict: Verdict
    truth: GroundTruth
    metrics: dict[str, float] = Field(default_factory=dict)
