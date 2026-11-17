"""Keep grounding, identifier consistency, and remediation gates deterministic."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence

from nidan.models import (
    Claim,
    EntityLink,
    Hypothesis,
    Observation,
    RemediationAction,
    ValidationFinding,
)

_TOKEN = re.compile(r"[a-zA-Z][a-zA-Z0-9_]{2,}")
_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")
_STOPWORDS = {"after", "before", "from", "that", "this", "with", "were", "when", "where"}


def hypothesis_has_evidence(
    hypothesis: Hypothesis,
    observations: Sequence[Observation],
    *,
    entity_map: Mapping[str, EntityLink],
) -> bool:
    """Require a service-specific signal so topology or a runbook cannot manufacture a cause."""
    cited = set(hypothesis.supported_by)
    for observation in observations:
        if observation.observation_id not in cited:
            continue
        scoped = observation.service == hypothesis.suspected_service
        link = entity_map.get(f"{hypothesis.suspected_service}/{observation.source}")
        if (
            link
            and link.entity == hypothesis.suspected_service
            and link.backend == observation.source
            and link.backend_id == observation.payload.get("backend_id")
        ):
            scoped = scoped or not validate_entity_links([link], observations)
        if observation.kind == "anomaly" and scoped:
            return True
        if observation.kind == "metric" and scoped and observation.payload.get("samples"):
            return True
        if observation.kind == "logs":
            for record in observation.payload.get("records", []):
                if not isinstance(record, Mapping) or record.get("fault_signature") != hypothesis.suspected_fault:
                    continue
                frame = str(record.get("stack_frame", ""))
                named_frame = re.search(rf"(?<![\w-]){re.escape(hypothesis.suspected_service)}(?![\w-])", frame)
                if scoped or named_frame:
                    return True
    return False


def verify_claims(claims: Sequence[Claim], observations: Sequence[Observation]) -> list[Claim]:
    """Mark a claim verified only when cited observations exist and contain its discriminating facts."""
    by_id = {observation.observation_id: observation for observation in observations}
    verified_claims = []
    for claim in claims:
        cited = [by_id[item] for item in claim.evidence_ids if item in by_id]
        missing = sorted(set(claim.evidence_ids) - set(by_id))
        if not claim.evidence_ids:
            verified_claims.append(
                claim.model_copy(update={"verified": False, "verification_note": "no evidence cited"})
            )
            continue
        if missing:
            verified_claims.append(
                claim.model_copy(
                    update={"verified": False, "verification_note": f"unknown observation ids: {', '.join(missing)}"}
                )
            )
            continue
        evidence_text = " ".join(
            json.dumps(item.model_dump(mode="json"), sort_keys=True, default=str) for item in cited
        ).lower()
        numbers = {float(number) for number in _NUMBER.findall(claim.text)}
        evidence_numbers = {float(number) for number in _NUMBER.findall(evidence_text)}
        facts_match = numbers <= evidence_numbers
        terms = {term.lower() for term in _TOKEN.findall(claim.text)} - _STOPWORDS
        overlap = terms & {term.lower() for term in _TOKEN.findall(evidence_text)}
        supported = facts_match and (not terms or bool(overlap))
        note = (
            "cited observations support the claim" if supported else "cited observations do not support the claim text"
        )
        verified_claims.append(claim.model_copy(update={"verified": supported, "verification_note": note}))
    return verified_claims


def validate_entity_links(links: Sequence[EntityLink], observations: Sequence[Observation]) -> list[ValidationFinding]:
    """Reject links whose cited backend evidence is missing, foreign, or visibly contradictory."""
    by_id = {observation.observation_id: observation for observation in observations}
    findings: list[ValidationFinding] = []
    for link in links:
        cited = [by_id[item] for item in link.evidence_ids if item in by_id]
        if not link.evidence_ids or len(cited) != len(link.evidence_ids):
            findings.append(
                ValidationFinding(
                    check="entity_evidence_exists",
                    severity="block",
                    message=f"{link.backend_id} lacks complete observation evidence",
                )
            )
            continue
        backend_evidence = [item for item in cited if item.source == link.backend]
        if not backend_evidence:
            findings.append(
                ValidationFinding(
                    check="entity_backend_consistency",
                    severity="block",
                    message=f"citations do not come from {link.backend}",
                )
            )
            continue
        matching_identifier = any(item.payload.get("backend_id") == link.backend_id for item in backend_evidence)
        if not matching_identifier:
            findings.append(
                ValidationFinding(
                    check="entity_identifier_consistency",
                    severity="block",
                    message=f"citations do not contain backend identifier {link.backend_id}",
                )
            )
            continue
        contradiction = any(
            item.service not in {"", "unknown", link.entity} and item.kind in {"entity_detail", "metric", "logs"}
            for item in backend_evidence
        )
        if contradiction:
            findings.append(
                ValidationFinding(
                    check="entity_display_consistency",
                    severity="block",
                    message=f"visible backend evidence conflicts with {link.entity}",
                )
            )
    return findings


def validate_remediation(
    action: RemediationAction,
    *,
    known_services: Iterable[str],
    procedures: Sequence[Mapping[str, object]],
) -> tuple[list[ValidationFinding], bool, bool]:
    """Apply five reproducible checks and report validity separately from likely effectiveness.

    Procedure metadata supplies the controlled action vocabulary and grounding corpus; the
    proposal prompt receives the procedure text but never these validator rules.
    """
    known = set(known_services)
    classes = {str(document.get("action_class")) for document in procedures}
    target_procedures = [
        document for document in procedures if document.get("service") in {None, action.target_service}
    ]
    class_procedures = [
        document for document in target_procedures if document.get("action_class") == action.action_class
    ]
    all_procedure_text = " ".join(str(document.get("text", "")) for document in procedures).lower()
    action_terms = {term.lower() for term in _TOKEN.findall(action.description)} - _STOPWORDS
    procedure_terms = {term.lower() for term in _TOKEN.findall(all_procedure_text)}
    grounded = bool(action_terms & procedure_terms)
    findings = [
        ValidationFinding(
            check="action_class_controlled",
            severity="info" if action.action_class in classes else "block",
            message="action class is in the retrieved procedure vocabulary"
            if action.action_class in classes
            else "action class is not in the procedure vocabulary",
        ),
        ValidationFinding(
            check="target_service_exists",
            severity="info" if action.target_service in known else "block",
            message="target service is known" if action.target_service in known else "target service is unknown",
        ),
        ValidationFinding(
            check="procedure_grounding",
            severity="info" if grounded else "block",
            message="proposal uses procedure language"
            if grounded
            else "proposal is not grounded in retrieved procedures",
        ),
        ValidationFinding(
            check="rollback_available",
            severity="info" if not action.reversible or bool(action.rollback.strip()) else "block",
            message="reversible action has rollback guidance"
            if not action.reversible or action.rollback.strip()
            else "reversible action lacks rollback guidance",
        ),
        ValidationFinding(
            check="privilege_review",
            severity="warn" if action.requires_privilege else "info",
            message="human approval is required for this privileged action"
            if action.requires_privilege
            else "action does not require elevated privilege",
        ),
    ]
    is_valid = not any(finding.severity == "block" for finding in findings)
    would_work = bool(class_procedures) and grounded and action.target_service in known
    return findings, is_valid, would_work
