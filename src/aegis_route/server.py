"""FastAPI OpenAI-compatible gateway server for Footballia."""

from contextlib import asynccontextmanager
from pathlib import Path
import time
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from aegis_route.config import GatewayPolicy, Settings, load_policy
from aegis_route.football import FootballCopilotRunner
from aegis_route.forge_bridge import VllmForgeClient
from aegis_route.guardrails import (
    GuardrailPipeline,
    NeMoRailEngine,
    Tier1RegexFilter,
    Tier2SemanticCache,
    Tier3Classifier,
)
from aegis_route.metrics import GATEWAY_OVERHEAD_MS, REQUESTS_TOTAL
from aegis_route.router import AdaptiveRouter, UpstreamClient
from aegis_route.schemas import (
    ChatCompletionRequest,
    EvaluatePromptRequest,
    EvaluatePromptResponse,
    FootballCopilotRequest,
    FootballCopilotResponse,
    StructuredCompletionRequest,
    StructuredCompletionResponse,
    WorkflowRunRequest,
    WorkflowRunResponse,
)
from aegis_route.validators import (
    SCHEMA_REGISTRY,
    GuardrailsAIValidator,
    PydanticAIStructuredRunner,
)
from aegis_route.workflows import (
    WORKFLOW_SCHEMA_REGISTRY,
    WorkflowOrchestrator,
    check_workflow_scope,
)


class AppContainer:
    """Holds initialized gateway dependencies."""

    def __init__(
        self,
        settings: Settings,
        policy: GatewayPolicy,
        guardrails: GuardrailPipeline,
        router: AdaptiveRouter,
        upstream: UpstreamClient,
        structured_runner: PydanticAIStructuredRunner,
        output_validator: GuardrailsAIValidator,
        football_copilot: FootballCopilotRunner,
        workflow_orchestrator: WorkflowOrchestrator,
    ) -> None:
        self.settings = settings
        self.policy = policy
        self.guardrails = guardrails
        self.router = router
        self.upstream = upstream
        self.structured_runner = structured_runner
        self.output_validator = output_validator
        self.football_copilot = football_copilot
        self.workflow_orchestrator = workflow_orchestrator


def build_container(
    settings: Settings | None = None,
    upstream: UpstreamClient | None = None,
    nemo_engine: NeMoRailEngine | None = None,
) -> AppContainer:
    """Construct all gateway services from settings and policy."""
    cfg = settings or Settings()
    policy = load_policy(cfg.aegis_config_path, cfg)

    tier1 = Tier1RegexFilter(
        pii_enabled=policy.pii_patterns_enabled,
        redact_pii=policy.redact_pii_instead_of_block,
    )
    tier2 = Tier2SemanticCache(
        qdrant_url=cfg.qdrant_url,
        qdrant_api_key=cfg.qdrant_api_key,
        collection_name=cfg.qdrant_collection,
        qdrant_local_path=cfg.qdrant_local_path,
        embedding_model=cfg.embedding_model,
        embedding_device=policy.embedding_device,
        similarity_threshold=policy.tier2_similarity_threshold,
        top_k=policy.tier2_top_k,
        use_memory_fallback=cfg.qdrant_use_memory_fallback,
    )
    tier3 = Tier3Classifier(
        mode=cfg.classifier_mode,
        device=policy.classifier_device,
        model_path=policy.classifier_model_path,
        endpoint=cfg.classifier_endpoint,
        unsafe_threshold=policy.tier3_unsafe_threshold,
        timeout_ms=policy.tier3_timeout_ms,
        complex_model_path=policy.classifier_complex_model_path,
        t_low_en=policy.nemo_borderline_low,
        t_low_non_en=policy.tier3_t_low_non_en,
    )
    tier4_nemo = nemo_engine or (
        NeMoRailEngine(config_dir=policy.nemo_config_dir, timeout_s=policy.nemo_timeout_s)
        if policy.nemo_mode != "off"
        else None
    )

    guardrails = GuardrailPipeline(
        policy=policy,
        tier1=tier1,
        tier2=tier2,
        tier3=tier3,
        tier4_nemo=tier4_nemo,
    )
    router = AdaptiveRouter(policy=policy)
    client = upstream or UpstreamClient()
    structured_runner = PydanticAIStructuredRunner(
        enabled=policy.pydantic_ai_enabled,
        max_retries=policy.output_validation_max_retries,
    )
    output_validator = GuardrailsAIValidator(enabled=policy.guardrails_ai_enabled)
    football_copilot = FootballCopilotRunner(
        enabled=policy.pydantic_ai_enabled,
        max_retries=policy.output_validation_max_retries,
        web_search_enabled=policy.web_search_enabled,
        web_search_provider=policy.web_search_provider,
        web_search_max_results=policy.web_search_max_results,
        max_tool_rounds=policy.max_tool_rounds,
    )
    workflow_orchestrator = WorkflowOrchestrator(
        copilot_runner=football_copilot,
        web_search_enabled=policy.web_search_enabled,
        web_search_provider=policy.web_search_provider,
        max_results_per_worker=min(4, policy.web_search_max_results),
    )
    return AppContainer(
        cfg,
        policy,
        guardrails,
        router,
        client,
        structured_runner,
        output_validator,
        football_copilot,
        workflow_orchestrator,
    )


def create_app(container: AppContainer | None = None) -> FastAPI:
    """Application factory enabling clean dependency overrides in tests."""
    state_holder: dict[str, AppContainer] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if "container" not in state_holder:
            state_holder["container"] = container or build_container()
        yield
        await state_holder["container"].upstream.close()
        state_holder["container"].guardrails.tier2.close()

    if container is not None:
        state_holder["container"] = container

    app = FastAPI(title="Footballia Gateway", version="0.1.0", lifespan=lifespan)

    def get_container() -> AppContainer:
        if "container" not in state_holder:
            state_holder["container"] = build_container()
        return state_holder["container"]

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def ui_home() -> HTMLResponse:
        ui_file = Path(__file__).resolve().parent / "ui" / "index.html"
        if not ui_file.exists():
            raise HTTPException(status_code=404, detail="UI bundle not found.")
        return HTMLResponse(content=ui_file.read_text(encoding="utf-8"))

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        svg = (
            "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
            "<rect width='64' height='64' rx='16' fill='#4f46e5'/>"
            "<circle cx='32' cy='32' r='20' fill='#ffffff'/>"
            "<polygon points='32,20 41,27 38,38 26,38 23,27' fill='#0f172a'/>"
            "<path d='M32 12v8M51 26l-10 1M44 48l-6-10M20 48l6-10M13 26l10 1' "
            "stroke='#0f172a' stroke-width='2.6' stroke-linecap='round'/></svg>"
        )
        return Response(content=svg, media_type="image/svg+xml")

    @app.get("/health")
    async def health(ctx: AppContainer = Depends(get_container)) -> dict[str, Any]:
        return {
            "status": "ok",
            "classifier_mode": ctx.settings.classifier_mode,
            "nemo_mode": ctx.policy.nemo_mode,
            "guardrails_ai_enabled": ctx.policy.guardrails_ai_enabled,
            "pydantic_ai_enabled": ctx.policy.pydantic_ai_enabled,
            "tiers": list(ctx.policy.tiers.keys()),
        }

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/ecosystem/forge")
    async def ecosystem_forge(ctx: AppContainer = Depends(get_container)) -> dict[str, Any]:
        """Inspect connected vLLM-Forge deployment status & saved raw benchmark baselines."""
        forge = VllmForgeClient(base_url=ctx.settings.vllm_forge_url)
        status = await forge.get_status()
        runs = await forge.list_benchmark_runs() if status.get("reachable") else []
        return {
            "forge_status": status,
            "saved_benchmark_runs": len(runs),
            "latest_benchmark": runs[0] if runs else None,
        }

    @app.post("/v1/evaluate", response_model=EvaluatePromptResponse)
    async def evaluate_prompt(
        req: EvaluatePromptRequest,
        ctx: AppContainer = Depends(get_container),
    ) -> EvaluatePromptResponse:
        """Inspect a prompt through guardrails, workflow-scope check, and router without calling an LLM."""
        start = time.perf_counter()
        verdict = await ctx.guardrails.evaluate_input(req.text)
        scope = check_workflow_scope(req.text)
        routing = ctx.router.select_tier("auto", req.text, verdict.complexity_score)
        overhead_ms = (time.perf_counter() - start) * 1000.0
        GATEWAY_OVERHEAD_MS.observe(overhead_ms)
        outcome = "allowed" if (verdict.allowed and scope.in_scope) else ("blocked_guardrail" if not verdict.allowed else "blocked_scope")
        REQUESTS_TOTAL.labels(outcome=outcome, tier=routing.tier_name).inc()
        return EvaluatePromptResponse(
            verdict=verdict,
            routing=routing,
            in_scope=scope.in_scope,
            detected_workflow=scope.workflow,
            scope_reason=scope.reason,
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(
        req: ChatCompletionRequest,
        ctx: AppContainer = Depends(get_container),
    ) -> Any:
        start = time.perf_counter()
        user_messages = [m.content for m in req.messages if m.role == "user"]
        latest_prompt = user_messages[-1] if user_messages else req.messages[-1].content

        if ctx.policy.strict_workflow_harness:
            scope = check_workflow_scope(latest_prompt)
            if not scope.in_scope:
                REQUESTS_TOTAL.labels(outcome="blocked_scope", tier="none").inc()
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": {
                            "message": scope.reason,
                            "type": "workflow_scope_violation",
                            "category": scope.category,
                        }
                    },
                )

        verdict = await ctx.guardrails.evaluate_input(latest_prompt)
        if not verdict.allowed:
            overhead_ms = (time.perf_counter() - start) * 1000.0
            GATEWAY_OVERHEAD_MS.observe(overhead_ms)
            REQUESTS_TOTAL.labels(outcome="blocked", tier="none").inc()
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": f"Request blocked by {verdict.blocked_by} ({verdict.category}).",
                        "type": "guardrail_block",
                        "verdict": verdict.model_dump(),
                    }
                },
            )

        # Apply PII redaction if configured
        if verdict.redacted_text and user_messages:
            for msg in reversed(req.messages):
                if msg.role == "user":
                    msg.content = verdict.redacted_text
                    break

        routing = ctx.router.select_tier(req.model, latest_prompt, verdict.complexity_score)
        tier_cfg = ctx.policy.tiers[routing.tier_name]

        overhead_ms = (time.perf_counter() - start) * 1000.0
        GATEWAY_OVERHEAD_MS.observe(overhead_ms)

        if req.stream:
            REQUESTS_TOTAL.labels(outcome="allowed_stream", tier=tier_cfg.name).inc()
            return StreamingResponse(
                ctx.upstream.stream(req, tier_cfg, ctx.guardrails),
                media_type="text/event-stream",
                headers={
                    "X-Aegis-Tier": tier_cfg.name,
                    "X-Aegis-Model": tier_cfg.model,
                    "X-Aegis-Overhead-Ms": f"{overhead_ms:.2f}",
                },
            )

        response_json = await ctx.upstream.complete(req, tier_cfg)
        if ctx.policy.output_guard_enabled:
            choices = response_json.get("choices", [])
            if choices:
                content = choices[0].get("message", {}).get("content", "")
                out_verdict = ctx.guardrails.inspect_output_chunk(content)
                if out_verdict.flagged:
                    REQUESTS_TOTAL.labels(outcome="blocked_output", tier=tier_cfg.name).inc()
                    raise HTTPException(
                        status_code=400,
                        detail={
                            "error": {
                                "message": f"Response blocked by output guardrail ({out_verdict.category}).",
                                "type": "guardrail_output_block",
                            }
                        },
                    )

        REQUESTS_TOTAL.labels(outcome="allowed", tier=tier_cfg.name).inc()
        response_json["aegis_metadata"] = {
            "routed_tier": routing.tier_name,
            "target_model": routing.target_model,
            "routing_reason": routing.reason,
            "estimated_cost_savings_pct": routing.estimated_cost_savings_pct,
            "gateway_overhead_ms": round(overhead_ms, 3),
        }
        return response_json

    @app.post("/v1/structured/completions", response_model=StructuredCompletionResponse)
    async def structured_completions(
        req: StructuredCompletionRequest,
        ctx: AppContainer = Depends(get_container),
    ) -> StructuredCompletionResponse:
        """Execute input guardrails, route tier, and enforce PydanticAI + Guardrails AI schema output."""
        start = time.perf_counter()
        user_messages = [m.content for m in req.messages if m.role == "user"]
        latest_prompt = user_messages[-1] if user_messages else req.messages[-1].content

        verdict = await ctx.guardrails.evaluate_input(latest_prompt)
        if not verdict.allowed:
            REQUESTS_TOTAL.labels(outcome="blocked", tier="none").inc()
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": f"Request blocked by {verdict.blocked_by} ({verdict.category}).",
                        "type": "guardrail_block",
                    }
                },
            )

        schema_cls = SCHEMA_REGISTRY[req.schema_name]
        routing = ctx.router.select_tier(req.model, latest_prompt, verdict.complexity_score)
        tier_cfg = ctx.policy.tiers[routing.tier_name]
        overhead_ms = (time.perf_counter() - start) * 1000.0

        raw_json, runner_engine = await ctx.structured_runner.run(
            prompt=latest_prompt,
            schema_cls=schema_cls,
            tier=tier_cfg,
            upstream=ctx.upstream,
            temperature=req.temperature,
        )
        try:
            passed, validated_dict, validator_engine = ctx.output_validator.validate_structured(
                raw_json, schema_cls
            )
        except ValueError as exc:
            REQUESTS_TOTAL.labels(outcome="blocked_output", tier=tier_cfg.name).inc()
            raise HTTPException(
                status_code=422,
                detail={"error": {"message": str(exc), "type": "guardrails_ai_validation_error"}},
            ) from exc

        REQUESTS_TOTAL.labels(outcome="allowed_structured", tier=tier_cfg.name).inc()
        return StructuredCompletionResponse(
            schema_name=req.schema_name,
            validated_output=validated_dict,
            validation_engine=f"{runner_engine} -> {validator_engine}",
            guardrails_ai_passed=passed,
            routed_tier=routing.tier_name,
            target_model=routing.target_model,
            gateway_overhead_ms=round(overhead_ms, 3),
        )

    @app.post("/v1/football/copilot", response_model=FootballCopilotResponse)
    async def football_copilot(
        req: FootballCopilotRequest,
        ctx: AppContainer = Depends(get_container),
    ) -> FootballCopilotResponse:
        """Guardrailed, adaptively routed football analytics copilot with PydanticAI tool calling."""
        start = time.perf_counter()
        verdict = await ctx.guardrails.evaluate_input(req.query)
        if not verdict.allowed:
            REQUESTS_TOTAL.labels(outcome="blocked", tier="none").inc()
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": f"Request blocked by {verdict.blocked_by} ({verdict.category}).",
                        "type": "guardrail_block",
                    }
                },
            )

        schema_cls = SCHEMA_REGISTRY[req.output_schema]
        routing = ctx.router.select_tier(req.model, req.query, verdict.complexity_score)
        tier_cfg = ctx.policy.tiers[routing.tier_name]
        overhead_ms = (time.perf_counter() - start) * 1000.0

        raw_json, runner_engine, tools_called = await ctx.football_copilot.run(
            prompt=req.query,
            schema_cls=schema_cls,
            tier=tier_cfg,
            upstream=ctx.upstream,
            temperature=req.temperature,
        )
        try:
            passed, validated_dict, validator_engine = ctx.output_validator.validate_structured(
                raw_json, schema_cls
            )
        except ValueError as exc:
            REQUESTS_TOTAL.labels(outcome="blocked_output", tier=tier_cfg.name).inc()
            raise HTTPException(
                status_code=422,
                detail={"error": {"message": str(exc), "type": "guardrails_ai_validation_error"}},
            ) from exc

        REQUESTS_TOTAL.labels(outcome="allowed_football_copilot", tier=tier_cfg.name).inc()
        return FootballCopilotResponse(
            query=req.query,
            output_schema=req.output_schema,
            validated_output=validated_dict,
            tools_called=tools_called,
            execution_engine=f"{runner_engine} -> {validator_engine}",
            guardrails_ai_passed=passed,
            routed_tier=routing.tier_name,
            target_model=routing.target_model,
            routing_reason=routing.reason,
            gateway_overhead_ms=round(overhead_ms, 3),
        )

    @app.post("/v1/workflows/run", response_model=WorkflowRunResponse)
    async def run_workflow(
        req: WorkflowRunRequest,
        ctx: AppContainer = Depends(get_container),
    ) -> WorkflowRunResponse:
        """Closed-domain 5-workflow Orchestrator-Worker endpoint with mandatory live web grounding."""
        start = time.perf_counter()
        scope = check_workflow_scope(req.query, explicit_workflow=req.workflow)
        if not scope.in_scope or scope.workflow is None:
            REQUESTS_TOTAL.labels(outcome="blocked_scope", tier="none").inc()
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": scope.reason,
                        "type": "workflow_scope_violation",
                        "category": scope.category,
                    }
                },
            )

        verdict = await ctx.guardrails.evaluate_input(req.query)
        if not verdict.allowed:
            REQUESTS_TOTAL.labels(outcome="blocked", tier="none").inc()
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": f"Request blocked by {verdict.blocked_by} ({verdict.category}).",
                        "type": "guardrail_block",
                    }
                },
            )

        workflow = scope.workflow
        schema_cls = WORKFLOW_SCHEMA_REGISTRY[workflow]
        # Escalate all 5 structured football workflows to reasoning tier (0.6B hallucinates on 10-source synthesis)
        effective_complexity = max(
            verdict.complexity_score,
            0.70,
        )
        routing = ctx.router.select_tier(req.model, req.query, effective_complexity)
        tier_cfg = ctx.policy.tiers[routing.tier_name]
        overhead_ms = (time.perf_counter() - start) * 1000.0

        try:
            raw_json, runner_engine, workers_and_tools, live_sources = (
                await ctx.workflow_orchestrator.execute_workflow(
                    workflow=workflow,
                    query=req.query,
                    tier=tier_cfg,
                    upstream=ctx.upstream,
                    temperature=req.temperature,
                )
            )
        except RuntimeError as exc:
            REQUESTS_TOTAL.labels(outcome="blocked_output", tier=tier_cfg.name).inc()
            raise HTTPException(
                status_code=422,
                detail={
                    "error": {
                        "message": "Model failed to parse results properly, plz try later again.",
                        "type": "workflow_verification_error",
                    }
                },
            ) from exc
        try:
            passed, validated_dict, validator_engine = ctx.output_validator.validate_structured(
                raw_json, schema_cls
            )
        except ValueError as exc:
            REQUESTS_TOTAL.labels(outcome="blocked_output", tier=tier_cfg.name).inc()
            raise HTTPException(
                status_code=422,
                detail={"error": {"message": str(exc), "type": "guardrails_ai_validation_error"}},
            ) from exc

        REQUESTS_TOTAL.labels(outcome=f"allowed_workflow_{workflow}", tier=tier_cfg.name).inc()
        return WorkflowRunResponse(
            workflow=workflow,
            query=req.query,
            validated_output=validated_dict,
            workers_and_tools_used=workers_and_tools,
            live_sources=live_sources,
            execution_engine=f"{runner_engine} -> {validator_engine}",
            guardrails_ai_passed=passed,
            routed_tier=routing.tier_name,
            target_model=routing.target_model,
            routing_reason=routing.reason,
            gateway_overhead_ms=round(overhead_ms, 3),
        )

    return app


app = create_app()
