"""Cache completed case verdicts by the exact ablation fingerprint and stable case id."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

import structlog
from pydantic import ValidationError

from nidan.models import CaseResult

_LOG = structlog.get_logger(__name__)


class ResultCache:
    """Store validated case results as atomic, content-addressed JSON files."""

    def __init__(self, root: str | Path = "data/runs/cache") -> None:
        self.root = Path(root)

    @staticmethod
    def key(fingerprint: Mapping[str, object], case_id: str) -> str:
        """Hash sorted settings and one case id so insertion order cannot cause cache misses."""
        content = json.dumps(
            {"fingerprint": dict(fingerprint), "case_id": case_id},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def load(self, fingerprint: Mapping[str, object], case_id: str) -> CaseResult | None:
        """Return a cached result only after its stored identity and model fields validate."""
        key = self.key(fingerprint, case_id)
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("key") != key:
                return None
            return CaseResult.model_validate(record["case_result"])
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValidationError) as exc:
            _LOG.warning("cache_entry_ignored", key=key, reason=type(exc).__name__)
            return None

    def store(self, fingerprint: Mapping[str, object], case_id: str, result: CaseResult) -> Path:
        """Write a complete JSON entry before replacing its final content-addressed path."""
        key = self.key(fingerprint, case_id)
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(
            {"key": key, "case_id": case_id, "case_result": result.model_dump(mode="json")},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        handle, temporary_name = tempfile.mkstemp(prefix=f".{key}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, path)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)
        return path

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"
