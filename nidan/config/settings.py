"""Centralize validated runtime choices so ablation results can be reproduced."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validate the closed set of runtime controls before an investigation starts.

    Keeping environment parsing here prevents individual components from silently
    choosing different values and makes every result-affecting option fingerprintable.
    """

    model_config = SettingsConfigDict(
        env_prefix="NIDAN_",
        env_file=os.environ.get("NIDAN_ENV_FILE", ".env") or None,
        env_file_encoding="utf-8",
        extra="forbid",
        frozen=True,
    )

    # Generator selection. 'openai' means any OpenAI-compatible endpoint (OpenAI itself, or a proxy via
    # openai_base_url). The model fields mean: llm_model is what is REQUESTED; llm_model_version is the
    # exact model id (snapshot) every reply must REPORT. That split pins the model even on endpoints that accept
    # only an alias, and a reply from any other snapshot fails the case instead of mixing models.
    llm_provider: Literal["auto", "anthropic", "openai", "offline"] = "auto"
    llm_model: str = "claude-sonnet"
    llm_model_cheap: str = ""  # empty: the planner uses llm_model and llm_model_version
    llm_model_version: str = ""
    llm_model_cheap_version: str = ""
    # Always 0 (baseline determinism rule). A float field fixed at 0 rather than Literal[0.0], which
    # rejected the string '0.0' read from .env files and crashed startup.
    llm_temperature: float = Field(default=0.0, ge=0.0, le=0.0)
    llm_seed: int | None = 0  # sent where supported (OpenAI); another determinism aid beside temperature 0
    llm_json_mode: bool = True  # ask the endpoint for a guaranteed JSON object where supported
    # Room for the reply AND any model thinking, which counts toward this cap on Claude models; at 4096 a
    # thinking model could be cut off mid-JSON. 16000 keeps non-streaming calls under SDK timeouts.
    llm_max_output_tokens: int = Field(default=16000, gt=0)
    # Anthropic controls (ignored by OpenAI-compatible endpoints). Current Claude models accept no sampling
    # parameters, so effort and thinking are the reproducibility and cost levers instead of temperature.
    # '' = the model's own default effort. llm_thinking 'off' sends the model's lowest setting
    # (between_tools on Claude Sonnet 5.5, disabled elsewhere); some models reject turning it off.
    llm_effort: Literal["", "low", "medium", "high", "xhigh", "max"] = ""
    llm_thinking: Literal["default", "adaptive", "off"] = "default"
    llm_timeout_s: float = Field(default=120.0, gt=0, allow_inf_nan=False)
    llm_max_retries: int = Field(default=2, ge=0, le=5)  # transient 429/5xx only; replies are idempotent reads
    allow_unpinned_model: bool = False  # testing escape hatch; recorded in every fingerprint
    openai_base_url: str = ""  # empty: api.openai.com
    anthropic_base_url: str = ""  # empty: api.anthropic.com
    judge_provider: Literal["auto", "openai"] = "auto"
    judge_deployment: str = ""
    judge_model_version: str = ""  # snapshot the judge's replies must report; empty: judge_deployment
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
    prompt_version: str = "p4-v2"
    # How observations are shown to a model. Full payloads always stay in state for verification and
    # scoring; compaction only shortens what a prompt carries (benchmark prompts were ~75k tokens each).
    prompt_compact: bool = True
    prompt_max_list_items: int = Field(default=20, ge=2)
    prompt_max_text_chars: int = Field(default=400, ge=40)
    anthropic_api_key: SecretStr = Field(default=SecretStr(""), exclude=True)
    openai_api_key: SecretStr = Field(default=SecretStr(""), exclude=True)
    token_pricing: dict[str, tuple[float, float]] = Field(default_factory=dict)
    usd_to_inr: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    mcp_endpoints: dict[str, str] = Field(default_factory=dict)
    mcp_headers: dict[str, dict[str, SecretStr]] = Field(default_factory=dict, exclude=True)
    mcp_tool_names: dict[str, str] = Field(default_factory=dict)
    mcp_tool_arguments: dict[str, dict[str, str]] = Field(default_factory=dict)
    # Importer transport settings are operational only and must never affect evaluation fingerprints.
    otel_exporter_otlp_endpoint: str = Field(
        default="",
        exclude=True,
        validation_alias="OTEL_EXPORTER_OTLP_ENDPOINT",
    )
    otel_exporter_otlp_traces_endpoint: str = Field(
        default="",
        exclude=True,
        validation_alias="OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    )
    otel_exporter_otlp_headers: SecretStr = Field(
        default=SecretStr(""),
        exclude=True,
        validation_alias="OTEL_EXPORTER_OTLP_HEADERS",
    )
    # Live-stack ingestion (python -m nidan.ingest). Transport and credentials only, so all are excluded from
    # fingerprints. Metrics and traces are WRITTEN over OTLP (the OTEL_* settings above); the Prometheus
    # settings are the Grafana Cloud Prometheus endpoint and its credentials, used to READ data back.
    prometheus_remote_write_url: str = Field(default="", exclude=True)
    prometheus_remote_write_username: str = Field(default="", exclude=True)
    prometheus_remote_write_token: SecretStr = Field(default=SecretStr(""), exclude=True)
    # Live Prometheus reads over HTTPS (Grafana Cloud has no token-based Prometheus MCP server): an access-policy
    # token scoped metrics:read, used with the instance id above against the query API beside the write path.
    prometheus_read_token: SecretStr = Field(default=SecretStr(""), exclude=True)
    splunk_hec_url: str = Field(default="", exclude=True)
    splunk_hec_token: SecretStr = Field(default=SecretStr(""), exclude=True)
    splunk_index: str = Field(default="main", exclude=True)
    # Pinned HEC server certificate (PEM), written by 'python -m nidan.ingest trust-splunk'. Empty: use
    # data/live/splunk_hec_cert.pem when present, else normal public-CA verification (paid Splunk Cloud).
    splunk_hec_certificate: str = Field(default="", exclude=True)
    mcp_protocol_version: str = "2025-03-26"
    # Versions this client can speak, accepted when a server answers initialize with a newer one than
    # requested (MCP's negotiation rule). Splunk's MCP Server 2.x answers only 2025-11-25. Transport
    # only: Nidan's client uses no feature that differs between these versions.
    mcp_accepted_protocol_versions: tuple[str, ...] = Field(
        default=("2025-03-26", "2025-06-18", "2025-11-25"), exclude=True
    )
    # Tools Nidan calls although their server does not mark them read-only, per backend. Only for a tool
    # whose every argument Nidan's own code generates and validates against a fixed read grammar (Splunk's
    # splunk_run_query runs any SPL, so Splunk marks it destructive; Nidan sends only validate_spl reads).
    # Pair it with a search-only Splunk role. Example: {"splunk": ["splunk_run_query"]}.
    mcp_reviewed_tools: dict[str, tuple[str, ...]] = Field(default_factory=dict, exclude=True)
    mcp_timeout_s: float = Field(default=15.0, gt=0, allow_inf_nan=False)
    mcp_max_response_bytes: int = Field(default=2_000_000, gt=0)
    live_window_minutes: int = Field(default=30, ge=10, le=120)
    live_result_limit: int = Field(default=1000, ge=1, le=10000)
    live_scope: str = "prod"
    live_metric: str = "container_cpu_usage_seconds_total"
    live_dynatrace_metric: str = "dt.service.request.response_time"
    # Grafana Cloud through Grafana's MCP server (mcp-grafana): the datasource UIDs it queries (Grafana Cloud's
    # provisioned ones by default) and how many traces the Tempo call graph is built from. Transport and
    # sampling for the live stack only (the benchmark never reads them), so excluded from fingerprints.
    live_prometheus_datasource_uid: str = Field(default="grafanacloud-prom", exclude=True)
    live_tempo_datasource_uid: str = Field(default="grafanacloud-traces", exclude=True)
    live_topology_traces: int = Field(default=30, ge=1, le=100, exclude=True)
    api_max_investigations: int = Field(default=32, gt=0)
    api_workers: int = Field(default=2, ge=1, le=8)
    alert_dedup_seconds: int = Field(default=300, gt=0)
    langfuse_endpoint: str = ""
    langfuse_public_key: SecretStr = Field(default=SecretStr(""), exclude=True)
    langfuse_secret_key: SecretStr = Field(default=SecretStr(""), exclude=True)
    # Prompt/reply content is off by default; live tool input/output has its own opt-in.
    langfuse_capture_content: Literal["none", "truncated", "full"] = "none"
    langfuse_content_chars: int = Field(default=2000, ge=100)
    langfuse_capture_live_tool_data: bool = False
    langfuse_timeout_s: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    langfuse_environment: str = "development"
    grafana_admin_password: SecretStr = Field(default=SecretStr(""), exclude=True)
    # Hosting (Azure App Service). Who may do what, never how an investigation reasons, so all are excluded
    # from fingerprints. 'local': today's rule (operator actions from 127.0.0.1 only). 'appservice': App Service
    # Authentication signs users in and passes them in X-MS-CLIENT-PRINCIPAL; operator actions need operator_role.
    auth_mode: Literal["local", "appservice"] = Field(default="local", exclude=True)
    operator_role: str = Field(default="Nidan.Operator", min_length=1, exclude=True)
    build_sha: str = Field(default="", exclude=True)  # commit the running image was built from (set in the image)
    # Shared secret for POST /alert (header X-Nidan-Alert-Token). Empty: /alert is open locally as before, and
    # disabled under auth_mode=appservice, where alerting systems cannot sign in.
    alert_token: SecretStr = Field(default=SecretStr(""), exclude=True)

    @field_validator("openai_base_url", "anthropic_base_url", "langfuse_endpoint")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        """Fail at startup on a malformed endpoint rather than on the first paid call of a long run."""
        if value and not value.startswith(("https://", "http://")):
            raise ValueError("model endpoint base URLs must start with https:// or http://")
        return value.rstrip("/")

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


def load_settings(**overrides: object) -> Settings:
    """Build settings, reporting bad entries by name only.

    pydantic's own message echoes each rejected input value, and a typo'd or undeclared key in .env
    is usually a credential, so the raw error would print secrets to the terminal and to logs.
    """
    try:
        return Settings(**overrides)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or 'settings'}: {error['msg']}"
            for error in exc.errors(include_input=False, include_url=False)
        )
        raise ValueError(f"invalid Nidan settings (values hidden): {problems}") from None


# NIDAN_ENV_FILE picks the dotenv file ('' disables it). It is read here and only here, because the
# test suite must never pick up a developer's real keys from .env: tests run with no keys, no network.
settings = load_settings()
