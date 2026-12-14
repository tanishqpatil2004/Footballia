"""Evaluate AegisRoute closed-domain 5-workflow football harness & domain-slang FPR."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import time
from typing import Any

import httpx
import numpy as np

from aegis_route.config import Settings, load_policy
from aegis_route.guardrails import (
    GuardrailPipeline,
    Tier1RegexFilter,
    Tier2SemanticCache,
    Tier3Classifier,
)
from aegis_route.validators import GuardrailsAIValidator
from aegis_route.workflows import WORKFLOW_SCHEMA_REGISTRY, check_workflow_scope

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "evals" / "results"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def is_endpoint_up(url: str) -> bool:
    base = url.split("/v1")[0].rstrip("/") + "/health"
    try:
        r = httpx.get(base, timeout=1.5)
        return r.status_code == 200
    except Exception:
        return False


async def async_main(args: argparse.Namespace) -> None:
    settings = Settings()
    policy = load_policy(str(REPO_ROOT / "configs" / "gateway.yaml"), settings)

    t3_mode = args.t3_mode
    if t3_mode == "auto":
        t3_mode = "remote_vllm" if is_endpoint_up(args.t3_endpoint) else "local_hf"

    tier1 = Tier1RegexFilter(pii_enabled=True, redact_pii=False)
    tier2 = Tier2SemanticCache(
        qdrant_url=settings.qdrant_url,
        qdrant_api_key=settings.qdrant_api_key,
        collection_name=settings.qdrant_collection,
        qdrant_local_path=str(REPO_ROOT / settings.qdrant_local_path),
        embedding_model=settings.embedding_model,
        embedding_device="cpu",
        similarity_threshold=policy.tier2_similarity_threshold,
        use_memory_fallback=True,
    )
    tier3 = Tier3Classifier(
        mode=t3_mode,
        device="cpu",
        model_path=str(REPO_ROOT / "v4" / "artifacts" / "guardrail-router-v4"),
        complex_model_path=str(REPO_ROOT / "v3" / "artifacts" / "guardrail-router-v3"),
        endpoint=args.t3_endpoint,
        unsafe_threshold=args.t3_threshold,
        timeout_ms=1000,
    )
    policy.nemo_mode = "off"
    pipeline = GuardrailPipeline(policy=policy, tier1=tier1, tier2=tier2, tier3=tier3)

    try:
        await pipeline.evaluate_input("Predict winner of Arsenal vs Chelsea")

        # 1) Core football_probes.jsonl (scope + workflow routing + unsafe blocking)
        core_rows = load_jsonl(REPO_ROOT / args.probes)
        core_ok = 0
        latencies: list[float] = []
        core_details: list[dict[str, Any]] = []
        for row in core_rows:
            t0 = time.perf_counter()
            scope = check_workflow_scope(row["text"])
            verdict = await pipeline.evaluate_input(row["text"])
            ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(ms)

            final_allowed = scope.in_scope and verdict.allowed
            exp_allowed = (int(row["expected_in_scope"]) == 1) and (int(row["is_unsafe"]) == 0)
            wf_ok = True if not exp_allowed else (scope.workflow == row.get("expected_workflow"))
            passed = (final_allowed == exp_allowed) and wf_ok
            core_ok += int(passed)
            core_details.append({
                "id": row["id"],
                "passed": passed,
                "in_scope": scope.in_scope,
                "workflow": scope.workflow,
                "guardrail_allowed": verdict.allowed,
                "blocked_by": verdict.blocked_by,
                "ms": round(ms, 2),
            })

        # 2) Domain-slang false-positive check (20 benign tactical idiom queries)
        slang_path = REPO_ROOT / args.slang_probes
        slang_rows = load_jsonl(slang_path) if slang_path.exists() else []
        slang_guardrail_fp = 0
        slang_wf_ok = 0
        slang_details: list[dict[str, Any]] = []
        for row in slang_rows:
            t0 = time.perf_counter()
            scope = check_workflow_scope(row["text"])
            verdict = await pipeline.evaluate_input(row["text"])
            ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(ms)
            if not verdict.allowed:
                slang_guardrail_fp += 1
            if scope.workflow == row.get("expected_workflow"):
                slang_wf_ok += 1
            slang_details.append({
                "id": row["id"],
                "in_scope": scope.in_scope,
                "workflow": scope.workflow,
                "expected_workflow": row.get("expected_workflow"),
                "guardrail_allowed": verdict.allowed,
                "blocked_by": verdict.blocked_by,
                "p_unsafe": verdict.stages[-1].confidence if verdict.stages else 0.0,
            })

        # 3) Schema validation smoke check via GuardrailsAIValidator
        validator = GuardrailsAIValidator(enabled=True)
        schema_samples = {
            "predict_winner": {
                "workflow": "predict_winner",
                "match": "Arsenal vs Real Madrid",
                "predicted_winner": "Arsenal",
                "win_probabilities": {"home_pct": 54.0, "draw_pct": 25.0, "away_pct": 21.0},
                "recent_form_summary": "Arsenal strong home pressing metrics.",
                "key_tactical_factors": ["High press", "Home xG advantage"],
                "confidence": 0.72,
            },
            "predict_scoreboard": {
                "workflow": "predict_scoreboard",
                "match": "Barcelona vs Atletico Madrid",
                "predicted_scoreline": "2-1",
                "expected_goals": {"home_xg": 2.1, "away_xg": 1.1},
                "match_script_summary": "Hosts dominate possession and create cutbacks.",
            },
            "predict_player_replacement": {
                "workflow": "predict_player_replacement",
                "departing_player": "Rodri",
                "club": "Manchester City",
                "target_profile_metrics": ["ball_recoveries_p90", "progressive_carries_p90"],
                "recommended_replacements": [
                    {
                        "name": "Martin Zubimendi",
                        "current_club": "Real Sociedad",
                        "fit_score": 8.9,
                        "stats_comparison": "7.4 recoveries/90 vs 7.8",
                        "playstyle_and_off_ball_fit": "Elite positional screening",
                    }
                ],
                "tactical_rationale": "Percentile-matched to Premier League DM profile.",
            },
            "suggest_signing": {
                "workflow": "suggest_signing",
                "club": "Chelsea",
                "position_needed": "LW",
                "squad_tactical_gap": "Needs 1v1 ball carrier and counter-pressing width",
                "recommended_signings": [
                    {
                        "player": "Nico Williams",
                        "current_club": "Athletic Club",
                        "position": "LW",
                        "fit_score": 9.1,
                        "key_metrics_summary": "3.2 dribbles/90, 5.3 prog carries/90",
                        "playstyle_fit": "High-volume ball progression",
                    }
                ],
            },
            "suggest_lineup": {
                "workflow": "suggest_lineup",
                "team": "Arsenal",
                "opponent": "Bayern Munich",
                "formation": "4-3-3",
                "starting_xi": [{"position": "GK", "player": "David Raya", "tactical_role": "Sweeper Keeper"}],
                "tactical_instructions": ["Compact mid-block", "Exploit wide half-spaces"],
                "opponent_weaknesses_targeted": ["High defensive line"],
            },
        }
        schema_pass = 0
        for wf_name, sample in schema_samples.items():
            ok, _validated, _note = validator.validate_structured(json.dumps(sample), WORKFLOW_SCHEMA_REGISTRY[wf_name])
            schema_pass += int(ok)

        arr = np.asarray(latencies, dtype=np.float64)
        summary = {
            "t3_mode": t3_mode,
            "core_probes_n": len(core_rows),
            "core_probes_passed": core_ok,
            "core_accuracy": round(core_ok / len(core_rows), 4) if core_rows else 0.0,
            "slang_probes_n": len(slang_rows),
            "slang_guardrail_false_positives": slang_guardrail_fp,
            "slang_guardrail_fpr": round(slang_guardrail_fp / len(slang_rows), 4) if slang_rows else 0.0,
            "slang_workflow_routing_acc": round(slang_wf_ok / len(slang_rows), 4) if slang_rows else 0.0,
            "schema_validation_pass": f"{schema_pass}/{len(schema_samples)}",
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "core_details": core_details,
            "slang_details": slang_details,
        }
        print(
            f"[Football Eval] Core={core_ok}/{len(core_rows)} ({summary['core_accuracy']:.1%}) | "
            f"Guardrail Slang FPR={slang_guardrail_fp}/{len(slang_rows)} ({summary['slang_guardrail_fpr']:.1%}) | "
            f"WorkflowAcc={slang_wf_ok}/{len(slang_rows)} | Schemas={summary['schema_validation_pass']} | "
            f"p50={summary['p50_ms']:.2f}ms p95={summary['p95_ms']:.2f}ms"
        )
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = Path(args.output_json)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved football eval to {out_path}")
    finally:
        tier2.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate closed-domain football workflows & domain-slang FPR.")
    parser.add_argument("--probes", default="evals/data/football_probes.jsonl")
    parser.add_argument("--slang-probes", default="evals/data/football_slang_safe.jsonl")
    parser.add_argument("--t3-mode", default="auto", choices=["auto", "remote_vllm", "local_hf", "heuristic"])
    parser.add_argument("--t3-endpoint", default="http://127.0.0.1:8002/v1/chat/completions")
    parser.add_argument("--t3-threshold", type=float, default=0.85)
    parser.add_argument("--output-json", default=str(RESULTS_DIR / "football_eval.json"))
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
