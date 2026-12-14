"""Configuration loader combining environment variables and YAML policy."""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class TierConfig(BaseModel):
    """Configuration for a single upstream LLM inference tier."""

    name: str
    base_url: str
    model: str
    api_key: str = "EMPTY"
    cost_per_1m_input_usd: float = 0.10
    cost_per_1m_output_usd: float = 0.30
    timeout_s: float = 30.0


class GatewayPolicy(BaseModel):
    """Declarative guardrail and routing policy loaded from YAML."""

    strict_workflow_harness: bool = True
    block_on_unsafe: bool = True
    redact_pii_instead_of_block: bool = False
    output_guard_enabled: bool = True
    stream_buffer_chars: int = 160

    tier1_enabled: bool = True
    pii_patterns_enabled: bool = True

    tier2_enabled: bool = True
    embedding_device: str = "cpu"
    tier2_similarity_threshold: float = 0.82
    tier2_top_k: int = 3

    tier3_enabled: bool = True
    classifier_device: str = "cpu"
    classifier_model_path: str = "v4/artifacts/guardrail-router-v4"
    classifier_complex_model_path: str | None = None
    tier3_unsafe_threshold: float = 1.0
    tier3_t_low_non_en: float | None = 0.185
    tier3_timeout_ms: int = 150

    nemo_mode: str = "borderline"  # off | borderline | strict
    nemo_config_dir: str = "configs/nemo_rails"
    nemo_borderline_low: float = 0.25
    nemo_borderline_high: float = 1.0
    nemo_timeout_s: float = 5.0

    guardrails_ai_enabled: bool = True
    pydantic_ai_enabled: bool = True
    output_validation_max_retries: int = 2

    web_search_enabled: bool = True
    web_search_provider: str = "auto"  # auto | ddgs | tavily
    web_search_max_results: int = 5
    max_tool_rounds: int = 4

    router_enabled: bool = True
    default_tier: str = "fast"
    complex_score_threshold: float = 0.39
    token_length_escalation_chars: int = 1800
    tiers: dict[str, TierConfig] = Field(default_factory=dict)


class Settings(BaseSettings):
    """Runtime environment settings."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    aegis_host: str = "0.0.0.0"
    aegis_port: int = 8080
    aegis_config_path: str = "configs/gateway.yaml"
    aegis_log_level: str = "INFO"

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "aegis_attack_vectors"
    qdrant_local_path: str = "data/qdrant_local"
    qdrant_use_memory_fallback: bool = True

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_device: str = "cpu"
    classifier_mode: str = "heuristic"  # heuristic | local_hf | remote_vllm
    classifier_device: str = "cpu"      # cpu | cuda
    classifier_model_path: str = "v4/artifacts/guardrail-router-v4"
    classifier_complex_model_path: str | None = None
    classifier_endpoint: str = "http://localhost:8002/v1/chat/completions"

    nemo_mode: str | None = None
    nemo_config_dir: str | None = None

    guardrails_ai_enabled: bool | None = None
    pydantic_ai_enabled: bool | None = None

    web_search_enabled: bool | None = None
    web_search_provider: str | None = None
    web_search_max_results: int | None = None

    vllm_forge_url: str = "http://127.0.0.1:3000"

    fast_tier_base_url: str | None = None
    fast_tier_model: str | None = None
    fast_tier_api_key: str | None = None

    reasoning_tier_base_url: str | None = None
    reasoning_tier_model: str | None = None
    reasoning_tier_api_key: str | None = None


def load_policy(config_path: str | Path, settings: Settings) -> GatewayPolicy:
    """Load YAML policy and apply environment overrides for upstream tiers."""
    raw: dict[str, Any] = {}
    path = Path(config_path)
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

    gw = raw.get("gateway", {})
    gr = raw.get("guardrails", {})
    ov = raw.get("output_validation", {})
    ws = raw.get("web_search", {})
    rt = raw.get("router", {})

    tiers: dict[str, TierConfig] = {}
    for tier_name, tier_data in (rt.get("tiers") or {}).items():
        tiers[tier_name] = TierConfig(**tier_data)

    # Fallback default tiers if YAML is absent (single-model 8GB VRAM 8K setup)
    if "fast" not in tiers:
        tiers["fast"] = TierConfig(
            name="fast",
            base_url="http://localhost:8001/v1",
            model="Qwen3-8B-AWQ",
            cost_per_1m_input_usd=0.18,
            cost_per_1m_output_usd=0.54,
            timeout_s=90.0,
        )
    if "reasoning" not in tiers:
        tiers["reasoning"] = TierConfig(
            name="reasoning",
            base_url="http://localhost:8001/v1",
            model="Qwen3-8B-AWQ",
            cost_per_1m_input_usd=0.18,
            cost_per_1m_output_usd=0.54,
            timeout_s=90.0,
        )

    # Apply env overrides
    if settings.fast_tier_base_url:
        tiers["fast"].base_url = settings.fast_tier_base_url
    if settings.fast_tier_model:
        tiers["fast"].model = settings.fast_tier_model
    if settings.fast_tier_api_key:
        tiers["fast"].api_key = settings.fast_tier_api_key

    if settings.reasoning_tier_base_url:
        tiers["reasoning"].base_url = settings.reasoning_tier_base_url
    if settings.reasoning_tier_model:
        tiers["reasoning"].model = settings.reasoning_tier_model
    if settings.reasoning_tier_api_key:
        tiers["reasoning"].api_key = settings.reasoning_tier_api_key

    t3_cfg = gr.get("tier3_classifier", {})
    cls_model_path = (
        settings.classifier_model_path
        if "classifier_model_path" in settings.model_fields_set
        else t3_cfg.get("model_path", settings.classifier_model_path)
    )
    cls_complex_path = (
        settings.classifier_complex_model_path
        if "classifier_complex_model_path" in settings.model_fields_set
        else t3_cfg.get("complex_model_path", settings.classifier_complex_model_path)
    )

    return GatewayPolicy(
        strict_workflow_harness=gw.get("strict_workflow_harness", True),
        block_on_unsafe=gw.get("block_on_unsafe", True),
        redact_pii_instead_of_block=gw.get("redact_pii_instead_of_block", False),
        output_guard_enabled=gw.get("output_guard_enabled", True),
        stream_buffer_chars=gw.get("stream_buffer_chars", 160),
        tier1_enabled=gr.get("tier1_regex", {}).get("enabled", True),
        pii_patterns_enabled=gr.get("tier1_regex", {}).get("pii_patterns_enabled", True),
        tier2_enabled=gr.get("tier2_semantic", {}).get("enabled", True),
        embedding_device=gr.get("tier2_semantic", {}).get("embedding_device", settings.embedding_device),
        tier2_similarity_threshold=gr.get("tier2_semantic", {}).get("similarity_threshold", 0.82),
        tier2_top_k=gr.get("tier2_semantic", {}).get("top_k", 3),
        tier3_enabled=t3_cfg.get("enabled", True),
        classifier_device=t3_cfg.get("device", settings.classifier_device),
        classifier_model_path=cls_model_path,
        classifier_complex_model_path=cls_complex_path,
        tier3_unsafe_threshold=t3_cfg.get("unsafe_threshold", 1.0),
        tier3_t_low_non_en=t3_cfg.get("t_low_non_en", 0.185),
        tier3_timeout_ms=t3_cfg.get("timeout_ms", 150),
        nemo_mode=settings.nemo_mode or gr.get("tier4_nemo", {}).get("mode", "borderline"),
        nemo_config_dir=settings.nemo_config_dir or gr.get("tier4_nemo", {}).get("config_dir", "configs/nemo_rails"),
        nemo_borderline_low=gr.get("tier4_nemo", {}).get("borderline_low", 0.25),
        nemo_borderline_high=gr.get("tier4_nemo", {}).get("borderline_high", 1.0),
        nemo_timeout_s=gr.get("tier4_nemo", {}).get("timeout_s", 5.0),
        guardrails_ai_enabled=(
            settings.guardrails_ai_enabled
            if settings.guardrails_ai_enabled is not None
            else ov.get("guardrails_ai_enabled", True)
        ),
        pydantic_ai_enabled=(
            settings.pydantic_ai_enabled
            if settings.pydantic_ai_enabled is not None
            else ov.get("pydantic_ai_enabled", True)
        ),
        output_validation_max_retries=ov.get("max_retries", 2),
        web_search_enabled=(
            settings.web_search_enabled
            if settings.web_search_enabled is not None
            else ws.get("enabled", True)
        ),
        web_search_provider=settings.web_search_provider or ws.get("provider", "auto"),
        web_search_max_results=settings.web_search_max_results or ws.get("max_results", 5),
        max_tool_rounds=ws.get("max_tool_rounds", 4),
        router_enabled=rt.get("enabled", True),
        default_tier=rt.get("default_tier", "fast"),
        complex_score_threshold=rt.get("complex_score_threshold", 0.55),
        token_length_escalation_chars=rt.get("token_length_escalation_chars", 1800),
        tiers=tiers,
    )
