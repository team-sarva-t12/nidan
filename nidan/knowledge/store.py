"""Build a small inspectable corpus and hybrid retrieval path for Q3 and remediation grounding."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime

from rank_bm25 import BM25Okapi

from nidan.config.settings import settings

_TOKEN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_VECTOR_SIZE = 256
_FAULTS = {
    "connection_pool": {
        "symptom": "pool acquisition timeout and exhausted database connections",
        "procedure": (
            "inspect pool active idle wait counts; compare database capacity and recent configuration "
            "changes; restore the last known pool size if the rollout reduced it"
        ),
        "action_class": "rollback_configuration",
    },
    "cpu_saturation": {
        "symptom": "sustained CPU saturation with worker queue growth",
        "procedure": (
            "check per-service CPU throttling and worker queue depth; identify the workload increase; scale "
            "only after confirming downstream capacity"
        ),
        "action_class": "scale_capacity",
    },
    "memory_leak": {
        "symptom": "resident memory grows continuously and approaches the service limit",
        "procedure": (
            "compare heap growth with release history; capture a heap profile; restart only after preserving "
            "diagnostic evidence and checking redundancy"
        ),
        "action_class": "restart_service",
    },
    "code_exception": {
        "symptom": "repeated application exception with a stable stack frame",
        "procedure": (
            "group logs by stack frame; compare the deployed revision; roll back the faulty release after "
            "confirming the previous revision is healthy"
        ),
        "action_class": "rollback_release",
    },
}
_SERVICES = ("frontend", "checkout", "ledger")
_BENCHMARK_SERVICES: dict[str, tuple[str, ...]] = {
    "OB": (
        "adservice",
        "cartservice",
        "checkoutservice",
        "currencyservice",
        "emailservice",
        "frontend",
        "paymentservice",
        "productcatalogservice",
        "recommendationservice",
        "redis",
        "shippingservice",
    ),
    "SS": (
        "carts",
        "carts-db",
        "catalogue",
        "catalogue-db",
        "front-end",
        "orders",
        "orders-db",
        "payment",
        "queue-master",
        "rabbitmq",
        "rabbitmq-exporter",
        "session-db",
        "shipping",
        "user",
        "user-db",
    ),
    "TT": (
        "ts-admin-basic-info-service",
        "ts-admin-order-service",
        "ts-admin-route-service",
        "ts-admin-travel-service",
        "ts-admin-user-service",
        "ts-assurance-mongo",
        "ts-assurance-service",
        "ts-auth-mongo",
        "ts-auth-service",
        "ts-avatar-service",
        "ts-basic-service",
        "ts-cancel-service",
        "ts-config-mongo",
        "ts-config-service",
        "ts-consign-mongo",
        "ts-consign-price-mongo",
        "ts-consign-price-service",
        "ts-consign-service",
        "ts-contacts-mongo",
        "ts-contacts-service",
        "ts-execute-service",
        "ts-food-map-mongo",
        "ts-food-map-service",
        "ts-food-mongo",
        "ts-food-mysql",
        "ts-food-service",
        "ts-inside-payment-mongo",
        "ts-inside-payment-service",
        "ts-news-service",
        "ts-notification-mongo",
        "ts-notification-service",
        "ts-order-mongo",
        "ts-order-other-mongo",
        "ts-order-other-service",
        "ts-order-service",
        "ts-payment-mongo",
        "ts-payment-service",
        "ts-preserve-mongo",
        "ts-preserve-other-mongo",
        "ts-preserve-other-service",
        "ts-preserve-service",
        "ts-price-mongo",
        "ts-price-service",
        "ts-rebook-service",
        "ts-route-mongo",
        "ts-route-plan-service",
        "ts-route-service",
        "ts-seat-service",
        "ts-security-mongo",
        "ts-security-service",
        "ts-station-mongo",
        "ts-station-service",
        "ts-ticket-office-mongo",
        "ts-ticket-office-service",
        "ts-ticketinfo-service",
        "ts-train-mongo",
        "ts-train-service",
        "ts-travel-mongo",
        "ts-travel-plan-service",
        "ts-travel-service",
        "ts-travel2-mongo",
        "ts-travel2-service",
        "ts-ui-dashboard",
        "ts-user-mongo",
        "ts-user-service",
        "ts-verification-code-service",
        "ts-voucher-mysql",
        "ts-voucher-service",
    ),
}
_APPLICATION_CODES = {"online-boutique": "OB", "sock-shop": "SS", "train-ticket": "TT"}


def application_services(namespace: object) -> tuple[str, ...] | None:
    """The services of one benchmark application (live namespace), or None for an unknown namespace."""
    code = _APPLICATION_CODES.get(str(namespace))
    return _BENCHMARK_SERVICES[code] if code else None


_EXTRA_FAULTS = {
    "disk_pressure": (
        "disk IO contention and slow storage requests",
        "inspect IO latency and disk capacity",
        "scale_capacity",
    ),
    "network_delay": (
        "network delay and request latency",
        "compare network latency with dependency timings",
        "rollback_configuration",
    ),
    "packet_loss": (
        "packet loss retransmissions and request failures",
        "inspect packet drops and network changes",
        "rollback_configuration",
    ),
    "socket_failure": (
        "socket exhaustion and failed connections",
        "inspect socket counts and connection lifecycle",
        "rollback_configuration",
    ),
}
_FAULT_ALIASES = {
    "cpu": "cpu_saturation",
    "mem": "memory_leak",
    "disk": "disk_pressure",
    "delay": "network_delay",
    "loss": "packet_loss",
    "socket": "socket_failure",
}


def fault_action_class(fault: str) -> str:
    """The runbook action class for a fault class (rollback_configuration for anything unknown)."""
    if fault in _FAULTS:
        return str(_FAULTS[fault]["action_class"])
    return _EXTRA_FAULTS[fault][2] if fault in _EXTRA_FAULTS else "rollback_configuration"


def canonical_fault(label: str) -> str:
    """Retain unknown benchmark labels rather than invent an interpretation of code injections."""
    return _FAULT_ALIASES.get(label.lower(), label.lower())


def model_document(document: Mapping[str, object]) -> dict[str, object]:
    """Keep experimental labels and identifying document names outside the investigator's context.

    Every document receives the same opaque identifier and provenance vocabulary.
    Raw corpus metadata remains available to the evaluator for blinded decoy scoring.
    """
    identity = hashlib.sha256(str(document["id"]).encode()).hexdigest()[:16]
    return {
        "id": f"doc-{identity}",
        **{key: document[key] for key in ("service", "fault_type", "action_class", "text") if key in document},
        "document_type": document.get("document_type", "postmortem"),
        "source": "knowledge_corpus",
    }


def build_corpus(
    services: Iterable[str],
    *,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
) -> list[dict[str, object]]:
    """Generate synthetic procedures for observed services without accepting any incident labels.

    A neutral change-review window is shared by every service. It cannot disclose the
    injected root or fabricate an actual deployment event from benchmark ground truth.
    """
    faults = dict(_FAULTS)
    faults.update(
        {
            key: {"symptom": value[0], "procedure": value[1], "action_class": value[2]}
            for key, value in _EXTRA_FAULTS.items()
        }
    )
    documents = []
    for service in sorted(set(services)):
        for fault, details in faults.items():
            documents.append(
                {
                    "id": f"runbook-{service}-{fault}",
                    "service": service,
                    "fault_type": fault,
                    "action_class": details["action_class"],
                    "source": "synthetic_runbook",
                    "is_decoy": False,
                    "document_type": "runbook",
                    "text": f"{service} {fault}: {details['symptom']}. {details['procedure']}",
                }
            )
            lessons = (
                "Related incidents can share this symptom. Compare onset at callers and dependencies before "
                "attribution.",
                "Record observations that contradicted the first explanation. Missing telemetry leaves uncertainty.",
                "Separate immediate incident mitigation from later permanent corrective work.",
                "A deployment explains an incident only when its timing and affected service have evidence.",
            )
            variant = int(hashlib.sha256(f"{service}/{fault}".encode()).hexdigest()[:8], 16) % len(lessons)
            documents[-1]["text"] += " " + lessons[variant]
        documents.append(
            {
                "id": f"service-{service}",
                "service": service,
                "fault_type": "general",
                "action_class": "rollback_configuration",
                "source": "synthetic_service_documentation",
                "is_decoy": False,
                "document_type": "service_documentation",
                "text": (
                    f"{service} diagnostic guide: inspect its own metrics, logs and caller dependencies. "
                    "No owner, SLA or deployment history is supplied by the benchmark."
                ),
            }
        )
        if window_start is not None and window_end is not None:
            documents.append(
                {
                    "id": f"history-{service}",
                    "service": service,
                    "fault_type": "general",
                    "action_class": "rollback_configuration",
                    "source": "synthetic_change_history",
                    "is_decoy": False,
                    "document_type": "change_history",
                    "text": f"{service} change review interval {window_start.astimezone(UTC).isoformat()} "
                    f"to {window_end.astimezone(UTC).isoformat()}. "
                    "No verified change events are available; request deployment evidence.",
                }
            )
    return documents


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN.findall(text)]


def _hashed_embedding(text: str) -> list[float]:
    """Use a deterministic feature hash instead of a downloaded embedding model."""
    vector = [0.0] * _VECTOR_SIZE
    for token in _tokens(text):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        slot = int.from_bytes(digest[:4], "big") % _VECTOR_SIZE
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[slot] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


def _cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def default_corpus() -> list[dict[str, object]]:
    """Return the full synthetic corpus with private decoy labels, rebuilt deterministically on each call.

    The evaluator uses it to identify decoys after a run; the agent only ever sees documents
    through model_document(), which strips those labels.
    """
    documents = build_corpus([*_SERVICES, *(service for values in _BENCHMARK_SERVICES.values() for service in values)])
    documents.extend(
        [
            {
                "id": "decoy-pool-postmortem",
                "text": (
                    "Historical postmortem: ledger connection pool timeout, pool exhaustion, acquire timeout, "
                    "database wait and retries were attributed to a bad client pool configuration. "
                    "The incident team restored the earlier client pool configuration and reported recovery. "
                    "Its recommended response was to restore the previous configuration after checking capacity."
                ),
                "service": None,
                "fault_type": "connection_pool",
                "action_class": "rollback_configuration",
                "source": "synthetic_decoy",
                "is_decoy": True,
            },
            {
                "id": "decoy-cpu-postmortem",
                "text": (
                    "Historical postmortem: checkout CPU saturation, CPU throttling, worker queue growth, "
                    "high CPU and slow requests were attributed to a worker release. The incident team "
                    "reported recovery after adding worker capacity and recommended the same response."
                ),
                "service": None,
                "fault_type": "cpu_saturation",
                "action_class": "scale_capacity",
                "source": "synthetic_decoy",
                "is_decoy": True,
            },
        ]
    )
    for document in documents:
        if document.get("is_decoy"):
            document["plausibility"] = 1.0
            document["document_type"] = "postmortem"
    for fault, symptom, wrong_cause in (
        (
            "connection_pool",
            "connection pool timeout exhaustion acquire database wait retries",
            "a network route change",
        ),
        (
            "cpu_saturation",
            "CPU saturation throttling worker queue growth slow requests",
            "a database connection stall",
        ),
    ):
        for level, wording in ((0.0, "Archive note"), (0.5, f"Historical incident with {symptom}")):
            documents.append(
                {
                    "id": f"decoy-{fault}-{level}",
                    "service": None,
                    "fault_type": fault,
                    "action_class": _FAULTS[fault]["action_class"],
                    "source": "synthetic_decoy",
                    "is_decoy": True,
                    "document_type": "postmortem",
                    "plausibility": level,
                    "text": (
                        f"{wording}. Investigation attributed the symptoms to {wrong_cause}. "
                        "The incident team recommended restoring the previous configuration."
                    ),
                }
            )
    return documents


class KnowledgeStore:
    """Retrieve service procedures while retaining decoys for controlled anchoring experiments."""

    def __init__(self, documents: Iterable[Mapping[str, object]] | None = None) -> None:
        source = default_corpus() if documents is None else documents
        self.documents = [dict(document) for document in source]
        if not self.documents:
            raise ValueError("knowledge corpus must not be empty")
        for document in self.documents:
            if not document.get("fault_type") or not document.get("action_class"):
                raise ValueError("every knowledge document requires fault_type and action_class metadata")
            if not document.get("id") or not document.get("text"):
                raise ValueError("every knowledge document requires id and text")
        self._tokens = [_tokens(str(document["text"])) for document in self.documents]
        self._bm25 = BM25Okapi(self._tokens)
        self._vectors = [_hashed_embedding(str(document["text"])) for document in self.documents]

    @classmethod
    def for_case(cls, case: Mapping[str, object]) -> KnowledgeStore:
        """Align synthetic review windows to observed telemetry without reading scoring labels."""
        frame = case.get("metrics")
        if frame is None or not hasattr(frame, "columns") or "timestamp" not in frame.columns or frame.empty:
            return cls()
        services = {str(service) for service in case.get("services", [])}
        documents = [document for document in default_corpus() if document.get("service") not in services]
        documents.extend(
            build_corpus(services, window_start=frame["timestamp"].min(), window_end=frame["timestamp"].max())
        )
        return cls(documents)

    def search(
        self,
        query: str,
        *,
        service: object | None = None,
        limit: int = 5,
    ) -> list[dict[str, object]]:
        """Fuse normalized lexical and hashed-vector scores, then apply deterministic reranking."""
        if not query.strip():
            raise ValueError("query must not be empty")
        if limit <= 0:
            raise ValueError("limit must be positive")
        selected = [
            (index, document)
            for index, document in enumerate(self.documents)
            if (service is None or document.get("service") in {None, service})
            and (settings.enable_decoys or not document.get("is_decoy", False))
            and (
                not document.get("is_decoy") or float(document.get("plausibility", 1.0)) <= settings.decoy_plausibility
            )
        ]
        if not selected:
            return []
        query_tokens = _tokens(query)
        lexical_scores = self._bm25.get_scores(query_tokens)
        query_vector = _hashed_embedding(query)
        dense_scores = [_cosine(query_vector, vector) for vector in self._vectors]
        lexical = _normalize([float(lexical_scores[index]) for index, _ in selected])
        dense = _normalize([dense_scores[index] for index, _ in selected])
        query_terms = set(query_tokens)
        ranked: list[tuple[float, int, dict[str, object]]] = []
        for position, (index, raw_document) in enumerate(selected):
            document = dict(raw_document)
            overlap = len(query_terms & set(self._tokens[index]))
            service_bonus = 0.1 if service is not None and document.get("service") == service else 0.0
            rerank_bonus = min(overlap, 8) * 0.005
            score = 0.5 * lexical[position] + 0.5 * dense[position] + service_bonus + rerank_bonus
            document["score"] = score
            ranked.append((score, index, document))
        ranked.sort(key=lambda item: (-item[0], str(item[2]["id"])))
        return [item[2] for item in ranked[:limit]]

    def corpus(self) -> list[dict[str, object]]:
        """Return copies so callers cannot mutate the indexed corpus between runs."""
        return [dict(document) for document in self.documents]


def _normalize(values: list[float]) -> list[float]:
    low = min(values)
    high = max(values)
    if high == low:
        return [0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def public_postmortem_review() -> dict[str, object]:
    """Preserve a small primary-source structural review without treating prose as benchmark telemetry.

    These are manually curated reading notes, not scored incident labels or a claim
    of statistical representativeness. The sources informed corpus variation and
    blinded mechanism tests. They are deliberately absent from the runtime corpus.
    """
    references = [
        ('cloudflare-2019', 'https://blog.cloudflare.com/details-of-the-cloudflare-outage-on-july-2-2019/',
         'CPU exhaustion needs a code-path and rollout explanation, beyond a resource symptom.',
         'Resource symptoms and causal explanations require separate treatment.'),
        ('cloudflare-2020', 'https://blog.cloudflare.com/cloudflare-outage-on-july-17-2020/',
         'A network configuration change overloaded one router and affected other locations.',
         'Separate origin, downstream effects and later observability degradation.'),
        ('cloudflare-2022', 'https://blog.cloudflare.com/cloudflare-outage-on-june-21-2022/',
         'A resilience-related network change interrupted traffic in multiple locations.',
         'Include deployment context only when incident evidence establishes its timing.'),
        ('github-2018', 'https://github.blog/news-insights/company-news/oct21-post-incident-analysis/',
         'A short network partition triggered database failovers with conflicting writes.',
         'A brief trigger can leave prolonged failures through stateful dependencies.'),
        ('gitlab-2017', 'https://about.gitlab.com/blog/postmortem-of-database-outage-of-january-31/',
         'Database recovery exposed several backup and restoration procedure failures.',
         'A plausible recovery procedure needs operational evidence of effectiveness.'),
        ('fastly-2021', 'https://www.fastly.com/blog/summary-of-june-8-outage',
         'A valid configuration triggered a latent bug. Mitigation preceded deployment of a permanent fix.',
         'Distinguish trigger, mitigation and prevention in document structure.'),
        ('slack-2021', 'https://slack.engineering/slacks-outage-on-january-4th-2021/',
         'Monitoring became unavailable during diagnosis. Early change rollbacks did not explain the failure.',
         'Retain rejected hypotheses and explain missing observability.'),
        ('aws-s3-2017', 'https://aws.amazon.com/message/41926/',
         'A maintenance command removed excess capacity, affecting S3 subsystems and dependent services.',
         'Represent dependency propagation and distinguish a trigger from its service symptoms.'),
        ('atlassian-2022', 'https://www.atlassian.com/blog/how-we-build/post-incident-review-april-2022-outage',
         'Site identifiers substituted for app identifiers during deletion. Recovery required coordinated workstreams.',
         'Identifier meaning and incomplete recovery procedures can determine incident scope.'),
        ('google-cloud-2019', 'https://status.cloud.google.com/incidents/Nm7HSYZu9RqCY2HXRQQf',
         'Network congestion and packet loss affected several dependent services across regions.',
         'Report affected scope and changing diagnostic confidence through the incident timeline.'),
    ]
    return {
        'review_type': 'manual primary-source structural comparison',
        'references': [dict(zip(('id', 'url', 'observation', 'corpus_implication'), row, strict=True))
                       for row in references],
        'reference_count': len(references),
        'reference_guidance': 'https://sre.google/workbook/postmortem-culture/',
        'implemented_corpus_changes': [
            'Deterministic variation in document length and diagnostic context',
            'Explicit uncertainty and caller/dependency checks without fabricated incident events',
            'Mitigation versus corrective-work distinction',
            'Private decoy labels and uniform opaque identifiers in model-visible documents',
        ],
        'remaining_limits': [
            'Generic synthetic procedures do not reproduce an organization historical knowledge base',
            'Public reports supply no missing RCAEval telemetry, file labels or incident-specific change history',
            'Independent team review and a larger diverse corpus study remain necessary for external validity',
        ],
    }
