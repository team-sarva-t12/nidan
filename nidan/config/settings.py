"""Centralize validated runtime choices so ablation results can be reproduced."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validate the closed set of runtime controls before an investigation starts.

    Keeping environment parsing here prevents individual components from silently
    choosing different values and makes every result-affecting option fingerprintable.
    """

    model_config = SettingsConfigDict(
        env_prefix="NIDAN_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="forbid",
        frozen=True,
    )

    llm_provider: Literal["auto", "anthropic", "offline"] = "auto"
    llm_model: str = "claude-sonnet"
    llm_model_cheap: str = "claude-haiku"
    llm_model_version: str = ""
    llm_model_cheap_version: str = ""
    llm_temperature: Literal[0.0] = 0.0
    judge_provider: Literal["auto", "openai"] = "auto"
    judge_deployment: str = ""
    judge_sample_rate: float = Field(default=0.3, ge=0.0, le=1.0)
    max_tool_calls: int = Field(default=30, gt=0)
    entity_probe_limit: int = Field(default=3, gt=0)
    impact_probe_limit: int = Field(default=3, gt=0)
    node_tool_limits: dict[str, int] = Field(
        default_factory=lambda: {
            "triage": 1, "topology": 1, "impact": 4, "reconcile": 12,
            "retrieve": 3, "investigate": 8, "remediate": 3, "repair": 3,
        }
    )
    max_plan_entries: int = Field(default=12, gt=0)
    retrieval_candidate_limit: int = Field(default=3, gt=0)
    retrieval_signature_limit: int = Field(default=4, gt=0)
    benchmark_split_seed: str = "t12-guide-v1"
    benchmark_eval_fraction: float = Field(default=0.4, gt=0.0, lt=1.0)
    benchmark_partition: Literal["all", "development", "evaluation"] = "all"
    evaluation_version: str = "guide-v1"
    abstention_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    enable_retry: bool = True
    unified_mode: bool = False
    reconcile_mode: Literal["agent", "naive"] = "agent"
    opaque_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    alias_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    enable_knowledge: bool = True
    enable_decoys: bool = False
    decoy_plausibility: float = Field(default=1.0, ge=0.0, le=1.0)
    corpus_version: str = "benchmark-v3"
    enable_validator: bool = True
    enable_experience: bool = True
    enable_topology: bool = True
    tool_surface: Literal["curated", "full"] = "curated"
    data_source: Literal["fixtures", "rcaeval", "live"] = "fixtures"
    knowledge_backend: Literal["memory", "qdrant"] = "memory"
    cache_enabled: bool = True
    prompt_version: str = "p3-v3"
    anthropic_api_key: SecretStr = Field(default=SecretStr(""), exclude=True)
    openai_api_key: SecretStr = Field(default=SecretStr(""), exclude=True)
    token_pricing: dict[str, tuple[float, float]] = Field(default_factory=dict)
    usd_to_inr: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    mcp_endpoints: dict[str, str] = Field(default_factory=dict)
    mcp_headers: dict[str, dict[str, SecretStr]] = Field(default_factory=dict, exclude=True)
    mcp_tool_names: dict[str, str] = Field(default_factory=dict)
    mcp_tool_arguments: dict[str, dict[str, str]] = Field(default_factory=dict)
    mcp_protocol_version: str = "2025-03-26"
    mcp_timeout_s: float = Field(default=15.0, gt=0, allow_inf_nan=False)
    mcp_max_response_bytes: int = Field(default=2_000_000, gt=0)
    live_window_minutes: int = Field(default=30, ge=10, le=120)
    live_result_limit: int = Field(default=1000, ge=1, le=10000)
    live_scope: str = "prod"
    live_metric: str = "container_cpu_usage_seconds_total"
    live_dynatrace_metric: str = "dt.service.request.response_time"
    api_max_investigations: int = Field(default=32, gt=0)
    api_workers: int = Field(default=2, ge=1, le=8)
    alert_dedup_seconds: int = Field(default=300, gt=0)
    langfuse_endpoint: str = ""
    langfuse_public_key: SecretStr = Field(default=SecretStr(""), exclude=True)
    langfuse_secret_key: SecretStr = Field(default=SecretStr(""), exclude=True)
    grafana_admin_password: SecretStr = Field(default=SecretStr(""), exclude=True)

    @field_validator("node_tool_limits", mode="before")
    @classmethod
    def _validate_node_limits(cls, value: dict[str, int]) -> dict[str, int]:
        """Reject misspelled stage quotas because a silent fallback would defeat the depth cap."""
        stages = {"triage", "topology", "impact", "reconcile", "retrieve", "investigate", "remediate", "repair"}
        if not isinstance(value, dict) or set(value) != stages or any(
            type(limit) is not int or limit < 1 for limit in value.values()
        ):
            raise ValueError("node_tool_limits requires a positive quota for every tool-using stage")
        return value

    def ablation_fingerprint(self) -> dict[str, object]:
        """Return every declared control that can change a verdict or reported run metrics."""
        return self.model_dump(mode="json")


settings = Settings()
