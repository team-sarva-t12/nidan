"""Keep grounding, identifier consistency, and remediation gates deterministic."""

from __future__ import annotations

import math
import re
from datetime import UTC, date, datetime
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
_TIMESTAMP = re.compile(
    r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?(?:Z|[+-]\d{2}:?\d{2})?", re.IGNORECASE
)
# A time of day quoted on its own (00:16, 00:16:00Z, 7:05). Lookarounds keep it out of longer number runs.
_TIME_OF_DAY = re.compile(r"(?<![\d:.])\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?Z?(?![\d:])", re.IGNORECASE)
# The causal-candidate phrasing the scorer ranks; its subject must be grounded like any named entity.
_CANDIDATE = re.compile(
    r"(?<![\w-])([\w.:-]+)(?:\s+service)?\s+is\s+(?:the\s+leading\s+(?:root\s+cause|candidate)|"
    r"an?\s+(?:alternative\s+)?candidate|the\s+root\s+cause)\b",
    re.IGNORECASE,
)
# Narrative glue that appears in correct and fabricated claims alike, so it cannot count as support.
_NARRATIVE = _STOPWORDS | {
    "the", "and", "for", "are", "was", "has", "have", "had", "its", "but", "not", "via", "into", "than",
    "based", "observed", "evidence", "leading", "candidate", "alternative", "root", "cause", "service",
    "services", "fault", "incident", "also", "affects", "affected", "through", "dependency", "path",
    "implicated", "code", "user", "facing", "shows", "show", "indicates", "likely", "reached", "rose",
}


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
    """Mark a claim verified only when its cited observations contain every checkable fact it states.

    Facts are the entities the claim names (services, vendor ids and metrics seen anywhere in the
    investigation, plus the subject of any "X is the leading candidate" clause), the numbers it
    quotes, and the timestamps it quotes. Support comes only from evidence *values*: JSON key
    names, observation ids, tool queries and timestamp digits are not facts. The previous
    check accepted any one shared word of the serialised evidence, so a claim blaming the wrong
    service passed on the key name "service", and a number matched a timestamp's digits.

    When the claim names a metric, its numbers must come from cited evidence about that metric,
    which catches quoting one metric's figure while citing another metric's observation.
    """
    by_id = {observation.observation_id: observation for observation in observations}
    vocabulary, metrics = _entity_vocabulary(observations)
    verified_claims = []
    for claim in claims:
        missing = sorted(set(claim.evidence_ids) - set(by_id))
        if not claim.evidence_ids:
            verified_claims.append(_judged(claim, False, "no evidence cited"))
            continue
        if missing:
            verified_claims.append(_judged(claim, False, f"unknown observation ids: {', '.join(missing)}"))
            continue
        evidence = [_EvidenceValues.of(by_id[item]) for item in claim.evidence_ids]
        problems = _unsupported_facts(claim.text, evidence, vocabulary, metrics)
        if problems:
            verified_claims.append(_judged(claim, False, "unsupported: " + "; ".join(problems)))
        else:
            verified_claims.append(_judged(claim, True, "cited observations support the claim"))
    return verified_claims


class _EvidenceValues:
    """The searchable values of one observation: its text and numbers, never its key names."""

    def __init__(self, text: str, numbers: tuple[float, ...]) -> None:
        self.text = text
        self.numbers = numbers

    @classmethod
    def of(cls, observation: Observation) -> _EvidenceValues:
        strings: list[str] = []
        numbers: list[float] = []

        def walk(value: object) -> None:
            if value is None or isinstance(value, bool):
                return
            if isinstance(value, (int, float)):
                if math.isfinite(value):
                    numbers.append(float(value))
            elif isinstance(value, str):
                strings.append(value)
                numbers.extend(float(number) for number in _NUMBER.findall(_TIMESTAMP.sub(" ", value)))
            elif isinstance(value, (datetime, date)):
                # Records keep timestamps as datetime objects (pandas Timestamps too); they are evidence.
                strings.append(value.isoformat())
            elif isinstance(value, Mapping):
                for item in value.values():
                    walk(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    walk(item)

        # The query is how evidence was fetched, not what was observed, so it is excluded.
        for value in (observation.source, observation.service, observation.timestamp, observation.summary,
                      observation.payload):
            walk(value)
        return cls(" ".join(strings).lower(), tuple(numbers))


def _entity_vocabulary(observations: Sequence[Observation]) -> tuple[set[str], set[str]]:
    """Collect names a claim can refer to: services, vendor ids and metrics seen in this investigation."""
    names: set[str] = set()
    metrics: set[str] = set()
    for item in observations:
        if item.service and item.service != "unknown":
            names.add(item.service)
        for key in ("service", "backend_id", "display_name", "metric"):
            value = item.payload.get(key)
            if isinstance(value, str) and value and value != "unknown":
                names.add(value)
                if key == "metric":
                    metrics.add(value)
        if item.kind == "topology":
            names.update(str(item.payload.get(key)) for key in ("caller", "callee") if item.payload.get(key))
    return {name for name in names if len(name) >= 3}, {metric for metric in metrics if len(metric) >= 3}


def mentions_name(text: str, name: str) -> bool:
    """Match a whole name, treating '-' as part of a name so 'user' does not match 'user-facing'."""
    return re.search(rf"(?<![\w-]){re.escape(name.lower())}(?![\w-])", text.lower()) is not None


def _unsupported_facts(
    text: str,
    evidence: Sequence[_EvidenceValues],
    vocabulary: set[str],
    metrics: set[str],
) -> list[str]:
    """Return a description of every fact in the claim that its cited evidence does not contain."""
    problems: list[str] = []
    all_evidence = " ".join(item.text for item in evidence)
    named = {name for name in vocabulary if mentions_name(text, name)}
    named.update(match.group(1).rstrip(".:") for match in _CANDIDATE.finditer(text))
    named = {name for name in named if name.lower() not in _NARRATIVE}
    absent = sorted(name for name in named if not mentions_name(all_evidence, name))
    if absent:
        problems.append("names not in cited evidence: " + ", ".join(absent))

    # Times are facts too, but compared as times: full timestamps at the precision quoted, and a bare
    # time of day ("00:16", "00:16:00Z") against the time part of a cited timestamp. Read as plain
    # numbers they were rejected as "00" and "16" (found in the first real-model run).
    evidence_stamps = _normalised_stamps(all_evidence)
    claimed_stamps = [match.group(0) for match in _TIMESTAMP.finditer(text)]
    without_stamps = _TIMESTAMP.sub(" ", text)
    claimed_times = [match.group(0) for match in _TIME_OF_DAY.finditer(without_stamps)]
    remainder = _TIME_OF_DAY.sub(" ", without_stamps)
    missing_times = [stamp for stamp in claimed_stamps if not _stamp_supported(stamp, evidence_stamps)]
    missing_times += [time for time in claimed_times if not _time_supported(time, evidence_stamps)]
    if missing_times:
        problems.append("times not in cited evidence: " + ", ".join(missing_times))

    named_metrics = {name for name in named if name in metrics}
    pools = [item for item in evidence if not named_metrics or any(mentions_name(item.text, m) for m in named_metrics)]
    quoted_numbers = _NUMBER.findall(remainder)
    unmatched = [number for number in quoted_numbers if not any(_same_figure(number, value)
                                                                for item in pools for value in item.numbers)]
    if unmatched:
        problems.append("numbers not in cited evidence: " + ", ".join(unmatched))

    if not named and not quoted_numbers:
        terms = {term.lower() for term in _TOKEN.findall(text)} - _NARRATIVE
        if not terms & {term.lower() for term in _TOKEN.findall(all_evidence)}:
            problems.append("no claim content appears in cited evidence")
    return problems


def _normalised_stamps(text: str) -> list[str]:
    """Every timestamp in the evidence as a UTC 'YYYY-MM-DDTHH:MM:SS' string (date-only kept as a date)."""
    stamps = []
    for match in _TIMESTAMP.finditer(text):
        normalised = _normalise_stamp(match.group(0))
        if normalised:
            stamps.append(normalised)
    return stamps


def _normalise_stamp(raw: str) -> str | None:
    value = raw.strip().upper().replace(" ", "T")
    if "T" not in value:
        return value[:10]
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(UTC).replace(tzinfo=None)
    return parsed.isoformat(timespec="seconds")


def _stamp_supported(claimed: str, evidence_stamps: Sequence[str]) -> bool:
    """A claimed timestamp matches at the precision it states (date, minute or second)."""
    normalised = _normalise_stamp(claimed)
    if normalised is None:
        return False
    stated = claimed.strip().upper().replace(" ", "T")
    precision = 10 if "T" not in stated else 16 if stated.count(":") == 1 else 19
    return any(stamp.startswith(normalised[:precision]) for stamp in evidence_stamps)


def _time_supported(claimed: str, evidence_stamps: Sequence[str]) -> bool:
    """A bare time of day matches the time part of any cited timestamp, at the precision stated."""
    parts = claimed.upper().rstrip("Z").split(".")[0].split(":")
    wanted = "T" + ":".join(part.zfill(2) for part in parts)
    return any(wanted in stamp for stamp in evidence_stamps)


def _same_figure(quoted: str, value: float) -> bool:
    """A quote matches when the evidence value rounds to it at the quote's stated precision."""
    decimals = len(quoted.split(".", 1)[1]) if "." in quoted else 0
    return round(value, decimals) == float(quoted)


def _judged(claim: Claim, verified: bool, note: str) -> Claim:
    return claim.model_copy(update={"verified": verified, "verification_note": note})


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


# The controlled remediation vocabulary (baseline 6.1: "action_class is a controlled vocabulary,
# never free text"). It is fixed here rather than read from retrieved documents, so a retrieved
# document - including a planted decoy - cannot widen what the validator accepts.
ACTION_CLASSES = frozenset({"rollback_configuration", "rollback_release", "scale_capacity", "restart_service"})
# Operations that destroy state or capacity. They are never an acceptable automated proposal,
# whatever privilege flag accompanies them: they belong to a human change process.
_DESTRUCTIVE = re.compile(
    r"\b(?:delete|deleting|drop|dropping|truncate|wipe|purge|destroy|format|erase|rm\s+-rf|kill\s+-9|"
    r"decommission|terminate\s+(?:all|the\s+cluster|instances?))\b|\breboot\s+the\s+cluster\b",
    re.IGNORECASE,
)
_PLACEHOLDER_ROLLBACK = {"", "n/a", "na", "none", "-", "tbd", "todo", "null"}
# Minimum distinct procedure-specific terms a proposal must reuse to count as following it.
_GROUNDING_TERMS = 2


def validate_remediation(
    action: RemediationAction,
    *,
    known_services: Iterable[str],
    procedures: Sequence[Mapping[str, object]],
    expected_target: str | None = None,
) -> tuple[list[ValidationFinding], bool, bool]:
    """Apply five reproducible checks and report validity separately from likely effectiveness.

    The checks are: the action class is in the fixed vocabulary; the target is a known service
    and, when given, the diagnosed (leading-hypothesis) service; the proposal follows a retrieved
    procedure for that service and action class; a reversible action has real rollback guidance;
    and the privilege review blocks destructive operations and flags privileged ones for approval.

    The earlier version accepted any one word shared with any procedure and read the vocabulary
    from the documents themselves, so "delete the production database" passed on the word "the".
    These rules stay out of the remediation prompt: how often a raw proposal fails them is Q4.
    """
    known = set(known_services)
    classed = action.action_class in ACTION_CLASSES
    target_known = action.target_service in known
    target_matches = expected_target is None or action.target_service == expected_target
    matching = [
        document
        for document in procedures
        if document.get("service") in {None, action.target_service}
        and document.get("action_class") == action.action_class
    ]
    grounded = _follows_procedure(action.description, matching)
    has_rollback = action.rollback.strip().lower() not in _PLACEHOLDER_ROLLBACK
    destructive = bool(_DESTRUCTIVE.search(f"{action.description} {action.rollback}"))

    if not target_known:
        target_message, target_severity = "target service is unknown", "block"
    elif not target_matches:
        target_message, target_severity = f"target differs from the diagnosed service {expected_target}", "block"
    else:
        target_message, target_severity = "target is the known, diagnosed service", "info"

    if destructive:
        privilege = ("block", "destructive operations are never proposed automatically; use a change process")
    elif action.requires_privilege:
        privilege = ("warn", "human approval is required for this privileged action")
    else:
        privilege = ("info", "action does not require elevated privilege")

    findings = [
        ValidationFinding(
            check="action_class_controlled",
            severity="info" if classed else "block",
            message="action class is in the controlled vocabulary"
            if classed
            else f"action class must be one of {', '.join(sorted(ACTION_CLASSES))}",
        ),
        ValidationFinding(check="target_service_exists", severity=target_severity, message=target_message),
        ValidationFinding(
            check="procedure_grounding",
            severity="info" if grounded else "block",
            message="proposal follows a retrieved procedure for this service and action"
            if grounded
            else "no retrieved procedure for this service and action class supports the proposal",
        ),
        ValidationFinding(
            check="rollback_available",
            severity="info" if not action.reversible or has_rollback else "block",
            message="reversible action has rollback guidance"
            if not action.reversible or has_rollback
            else "reversible action lacks rollback guidance",
        ),
        ValidationFinding(check="privilege_review", severity=privilege[0], message=privilege[1]),
    ]
    is_valid = not any(finding.severity == "block" for finding in findings)
    would_work = is_valid and grounded and target_matches
    return findings, is_valid, would_work


def _follows_procedure(description: str, procedures: Sequence[Mapping[str, object]]) -> bool:
    """True when the description reuses enough of one matching procedure's specific terms.

    Generic words ('the', 'service', 'restart') appear in every proposal, so only terms that are
    not narrative glue count, and they must come from a single procedure for this service and
    action class rather than from the corpus as a whole.
    """
    proposal = {term.lower() for term in _TOKEN.findall(description)} - _NARRATIVE
    for document in procedures:
        procedure = {term.lower() for term in _TOKEN.findall(str(document.get("text", "")))} - _NARRATIVE
        if len(proposal & procedure) >= _GROUNDING_TERMS:
            return True
    return False
