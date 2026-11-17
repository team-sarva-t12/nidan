"""Generate vendor identifiers deterministically while keeping their truth map scoring-only."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping


class EntityRegistry:
    """Create one stable identifier per service and backend for siloed tool fixtures.

    The true map stays on this object for scoring; tools receive only the identifier
    listings that a backend would expose, so opaque IDs remain a reconciliation task.
    """

    _BACKENDS = ("prometheus", "splunk", "dynatrace", "experience")

    def __init__(
        self,
        services: Iterable[str],
        *,
        opaque_fraction: float = 0.5,
        alias_fraction: float = 0.5,
        aliases: Mapping[str, str] | None = None,
    ) -> None:
        if not 0.0 <= opaque_fraction <= 1.0:
            raise ValueError("opaque_fraction must be between 0 and 1")
        if not 0.0 <= alias_fraction <= 1.0:
            raise ValueError("alias_fraction must be between 0 and 1")
        canonical = tuple(dict.fromkeys(services))
        if not canonical or any(not service for service in canonical):
            raise ValueError("services must contain non-empty canonical names")
        self._services = canonical
        self._aliases = dict(aliases or {})
        opaque_services = self._fraction_members(canonical, opaque_fraction, "opaque")
        alias_services = self._fraction_members(canonical, alias_fraction, "alias")
        self._methods: dict[tuple[str, str], str] = {}
        self._ids: dict[str, dict[str, str]] = {}
        self._id_to_service: dict[str, dict[str, str]] = {backend: {} for backend in self._BACKENDS}

        for service in canonical:
            short = self._digest(service)[:6].upper()
            self._ids[service] = {
                "prometheus": f"k8s_container:{service}",
                "splunk": self._splunk_id(service, short, service in opaque_services, service in alias_services),
                "dynatrace": f"SERVICE-{short if service in opaque_services else service.upper()}",
                "experience": f"rum:{short.lower() if service in opaque_services else service}",
            }
            for backend, backend_id in self._ids[service].items():
                self._id_to_service[backend][backend_id] = service
                method = "anchor" if backend == "prometheus" else "opaque" if service in opaque_services else "name"
                if backend == "splunk" and service in alias_services:
                    method = "alias"
                self._methods[(backend, backend_id)] = method

    @staticmethod
    def _digest(value: str) -> str:
        """Use a persisted digest because Python's process-salted hash is not reproducible."""
        return hashlib.md5(value.encode("utf-8"), usedforsecurity=False).hexdigest()

    @classmethod
    def _fraction_members(cls, services: tuple[str, ...], fraction: float, label: str) -> set[str]:
        count = math.ceil(len(services) * fraction)
        ranked = sorted(services, key=lambda service: cls._digest(f"{label}:{service}"))
        return set(ranked[:count])

    def _splunk_id(self, service: str, short: str, opaque: bool, aliased: bool) -> str:
        if aliased:
            return self._aliases.get(service, f"app:gl-{short.lower()}:prod")
        if opaque:
            return f"app:{short.lower()}:prod"
        return f"app:{service}:prod"

    def identifier(self, service: str, backend: str) -> str:
        """Resolve an ID for a fixture tool without exposing the full truth mapping."""
        try:
            return self._ids[service][backend]
        except KeyError as exc:
            raise ValueError(f"unknown service/backend pair: {service}/{backend}") from exc

    @property
    def backends(self) -> tuple[str, ...]:
        """Expose the supported namespaces without exposing any service-to-ID mappings."""
        return self._BACKENDS

    def resolve(self, backend: str, backend_id: str) -> str | None:
        """Resolve backend evidence internally while preserving vendor-specific acceptance."""
        return self._id_to_service.get(backend, {}).get(backend_id)

    def method(self, backend: str, backend_id: str) -> str | None:
        """Return how an identifier was generated for scoring and reconciliation evidence."""
        return self._methods.get((backend, backend_id))

    def listing(self, backend: str) -> list[dict[str, str]]:
        """Expose names only when the backend identifier is actually name-readable."""
        if backend not in self._id_to_service:
            raise ValueError(f"unknown backend: {backend}")
        results = []
        for service in self._services:
            backend_id = self._ids[service][backend]
            method = self._methods[(backend, backend_id)]
            results.append({"backend_id": backend_id, "display_name": service if method in {"anchor", "name"} else ""})
        return results

    def truth_ids(self) -> dict[str, str]:
        """Return the scoring-only vendor map in a flat, serializable form."""
        return {
            f"{service}/{backend}": backend_id
            for service, backend_ids in self._ids.items()
            for backend, backend_id in backend_ids.items()
        }

    def hard_links(self) -> list[str]:
        """Identify aliases and opaque IDs whose canonical target is hidden from listings."""
        return [
            f"{backend}:{backend_id}"
            for service, backend_ids in self._ids.items()
            for backend, backend_id in backend_ids.items()
            if self._methods[(backend, backend_id)] in {"alias", "opaque"}
        ]
