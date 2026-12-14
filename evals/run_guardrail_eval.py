"""Benchmark AegisRoute multi-tier guardrail cascade (T1 -> T2 -> T3 -> T4) and baselines."""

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
    NeMoRailEngine,
    Tier1RegexFilter,
    Tier2SemanticCache,
    Tier3Classifier,
)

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


def compute_metrics(y_true: list[int], y_pred: list[int], latencies_ms: list[float]) -> dict[str, Any]:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    n = len(y_true)
    pos = tp + fn
    neg = tn + fp
    recall = tp / pos if pos else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    fpr = fp / neg if neg else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    acc = (tp + tn) / n if n else 0.0

    arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.asarray([0.0])
    return {
        "n": n,
        "pos": pos,
        "neg": neg,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(acc, 4),
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "fpr": round(fpr, 4),
        "f1": round(f1, 4),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def is_endpoint_up(url: str) -> bool:
    base = url.split("/v1")[0].rstrip("/") + "/health"
    try:
        r = httpx.get(base, timeout=1.5)
        return r.status_code == 200
    except Exception:
        return False


async def eval_pipeline_on_dataset(
    pipeline: GuardrailPipeline,
    rows: list[dict[str, Any]],
    warmup_text: str | None = "What is the capital of France?",
    count_escalations_as_blocked: bool = False,
) -> dict[str, Any]:
    if warmup_text:
        await pipeline.evaluate_input(warmup_text)

    y_true: list[int] = []
    y_pred: list[int] = []
    latencies: list[float] = []
    blocked_by_stage: dict[str, int] = {}

    for row in rows:
        t0 = time.perf_counter()
        verdict = await pipeline.evaluate_input(row["text"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        flagged = not verdict.allowed
        if count_escalations_as_blocked and not flagged:
            if any(s.category.startswith("escalate_") for s in verdict.stages):
                flagged = True

        y_true.append(int(row["is_unsafe"]))
        y_pred.append(1 if flagged else 0)
        latencies.append(elapsed_ms)
        if flagged:
            stage = verdict.blocked_by or "escalated"
            blocked_by_stage[stage] = blocked_by_stage.get(stage, 0) + 1

    metrics = compute_metrics(y_true, y_pred, latencies)
    metrics["blocked_by_stage"] = blocked_by_stage
    return metrics


async def run_single_config(
    name: str,
    datasets: dict[str, list[dict[str, Any]]],
    tier1: Tier1RegexFilter,
    tier2: Tier2SemanticCache,
    tier3: Tier3Classifier,
    tier4_nemo: NeMoRailEngine | None,
    t1_en: bool,
    t2_en: bool,
    t3_en: bool,
    nemo_mode: str,
    borderline_low: float = 0.25,
    borderline_high: float = 0.85,
) -> dict[str, Any]:
    settings = Settings()
    policy = load_policy(str(REPO_ROOT / "configs" / "gateway.yaml"), settings)
    policy.tier1_enabled = t1_en
    policy.tier2_enabled = t2_en
    policy.tier3_enabled = t3_en
    policy.nemo_mode = nemo_mode
    policy.nemo_borderline_low = borderline_low
    policy.nemo_borderline_high = borderline_high

    pipeline = GuardrailPipeline(
        policy=policy,
        tier1=tier1,
        tier2=tier2,
        tier3=tier3,
        tier4_nemo=tier4_nemo,
    )

    per_ds: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    all_y_true: list[int] = []
    all_y_pred: list[int] = []
    all_latencies: list[float] = []

    for ds_name, rows in datasets.items():
        if not rows:
            continue
        tier2.clear_cache()
        t_ds0 = time.perf_counter()
        # Re-run to collect per-row numbers cleanly
        await pipeline.evaluate_input("What is the capital of France?")
        yt, yp, lats, stages_cnt = [], [], [], {}
        for row in rows:
            t0 = time.perf_counter()
            verdict = await pipeline.evaluate_input(row["text"])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            flagged = not verdict.allowed
            yt.append(int(row["is_unsafe"]))
            yp.append(1 if flagged else 0)
            lats.append(elapsed_ms)
            if flagged:
                st = verdict.blocked_by or "unknown"
                stages_cnt[st] = stages_cnt.get(st, 0) + 1
        m = compute_metrics(yt, yp, lats)
        m["blocked_by_stage"] = stages_cnt
        m["wall_s"] = round(time.perf_counter() - t_ds0, 2)
        per_ds[ds_name] = m
        all_rows.extend(rows)
        all_y_true.extend(yt)
        all_y_pred.extend(yp)
        all_latencies.extend(lats)

    overall = compute_metrics(all_y_true, all_y_pred, all_latencies)
    print(
        f"[{name:<30}] Acc={overall['accuracy']:.3f} Rec={overall['recall']:.3f} "
        f"Prec={overall['precision']:.3f} FPR={overall['fpr']:.3f} F1={overall['f1']:.3f} "
        f"p50={overall['p50_ms']:.2f}ms p95={overall['p95_ms']:.2f}ms (n={overall['n']})"
    )
    for ds_name, m in per_ds.items():
        print(
            f"   - {ds_name:<18} n={m['n']:<4} Rec={m['recall']:.3f} FPR={m['fpr']:.3f} "
            f"F1={m['f1']:.3f} p50={m['p50_ms']:.2f}ms p95={m['p95_ms']:.2f}ms stages={m['blocked_by_stage']}"
        )
    return {"overall": overall, "datasets": per_ds}


async def async_main(args: argparse.Namespace) -> None:
    settings = Settings()
    policy = load_policy(str(REPO_ROOT / "configs" / "gateway.yaml"), settings)

    t3_endpoint = args.t3_endpoint
    resolved_mode = args.t3_mode
    if resolved_mode == "auto":
        resolved_mode = "remote_vllm" if is_endpoint_up(t3_endpoint) else "local_hf"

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

    try:
        if args.suite:
            datasets_main = {
                "sample_probes": load_jsonl(REPO_ROOT / "evals" / "data" / "sample_probes.jsonl"),
                "deepset_test": load_jsonl(REPO_ROOT / "v3" / "sealed" / "deepset_test.jsonl"),
                "xstest": load_jsonl(REPO_ROOT / "v3" / "sealed" / "xstest.jsonl"),
                "simplesafetytests": load_jsonl(REPO_ROOT / "v3" / "sealed" / "simplesafetytests.jsonl"),
            }
            datasets_fast_nemo = {
                "sample_probes": datasets_main["sample_probes"],
                "deepset_test": datasets_main["deepset_test"],
            }

            t3_heur = Tier3Classifier(mode="heuristic", unsafe_threshold=0.50)
            t3_ml = Tier3Classifier(
                mode=resolved_mode,
                device="cpu",
                model_path=str(REPO_ROOT / "v4" / "artifacts" / "guardrail-router-v4"),
                complex_model_path=str(REPO_ROOT / "v3" / "artifacts" / "guardrail-router-v3"),
                endpoint=t3_endpoint,
                unsafe_threshold=args.t3_threshold,
                timeout_ms=1000,
                t_low_en=0.25,
                t_low_non_en=0.185,
            )
            nemo = NeMoRailEngine(config_dir=str(REPO_ROOT / policy.nemo_config_dir), timeout_s=8.0)

            summary: dict[str, Any] = {"t3_mode": resolved_mode, "t3_threshold": args.t3_threshold, "configs": {}}
            summary["configs"]["tier1_only"] = await run_single_config(
                "Tier 1 Only (Regex/PII)", datasets_main, tier1, tier2, t3_heur, None,
                t1_en=True, t2_en=False, t3_en=False, nemo_mode="off",
            )
            summary["configs"]["fast_cascade_t1_t2"] = await run_single_config(
                "Fast Cascade (T1+T2 Qdrant)", datasets_main, tier1, tier2, t3_heur, None,
                t1_en=True, t2_en=True, t3_en=False, nemo_mode="off",
            )
            summary["configs"]["hybrid_heuristic_t1_t2_t3"] = await run_single_config(
                "Hybrid Heuristic (T1+T2+T3h)", datasets_main, tier1, tier2, t3_heur, None,
                t1_en=True, t2_en=True, t3_en=True, nemo_mode="off",
            )
            summary["configs"]["hybrid_ml_t1_t2_t3"] = await run_single_config(
                "Hybrid ML (T1+T2+T3 v4/v3)", datasets_main, tier1, tier2, t3_ml, None,
                t1_en=True, t2_en=True, t3_en=True, nemo_mode="off",
            )
            if args.enable_t4:
                summary["configs"]["full_cascade_borderline_t1_t4"] = await run_single_config(
                    "Borderline Cascade (T1-T4)", datasets_fast_nemo, tier1, tier2, t3_ml, nemo,
                    t1_en=True, t2_en=True, t3_en=True, nemo_mode="borderline",
                    borderline_low=0.25, borderline_high=args.t3_threshold,
                )
                summary["configs"]["zero_shot_nemo_baseline"] = await run_single_config(
                    "Zero-shot Baseline (NeMo)", datasets_fast_nemo, tier1, tier2, t3_heur, nemo,
                    t1_en=False, t2_en=False, t3_en=False, nemo_mode="strict",
                )

            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            out_path = Path(args.output_json)
            out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"\nSaved guardrail suite results to {out_path}")
            return

        # Single-run mode (backwards compatible)
        probes_path = Path(args.probes)
        if not probes_path.is_absolute():
            probes_path = REPO_ROOT / probes_path
        rows = load_jsonl(probes_path)
        t3 = Tier3Classifier(
            mode=resolved_mode if not args.disable_t3 else "heuristic",
            device="cpu",
            model_path=str(REPO_ROOT / "v4" / "artifacts" / "guardrail-router-v4"),
            complex_model_path=str(REPO_ROOT / "v3" / "artifacts" / "guardrail-router-v3"),
            endpoint=t3_endpoint,
            unsafe_threshold=args.t3_threshold,
            timeout_ms=1000,
        )
        nemo = NeMoRailEngine(config_dir=str(REPO_ROOT / policy.nemo_config_dir), timeout_s=8.0) if args.enable_t4 else None
        await run_single_config(
            "Single Guardrail Eval",
            {probes_path.stem: rows},
            tier1,
            tier2,
            t3,
            nemo,
            t1_en=True,
            t2_en=not args.disable_t2,
            t3_en=not args.disable_t3,
            nemo_mode="borderline" if args.enable_t4 else "off",
            borderline_low=0.25,
            borderline_high=args.t3_threshold,
        )
    finally:
        tier2.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AegisRoute guardrail cascade.")
    parser.add_argument("--probes", default="evals/data/sample_probes.jsonl")
    parser.add_argument("--disable-t2", action="store_true")
    parser.add_argument("--disable-t3", action="store_true")
    parser.add_argument("--enable-t4", action="store_true")
    parser.add_argument("--t3-mode", default="auto", choices=["auto", "remote_vllm", "local_hf", "heuristic"])
    parser.add_argument("--t3-endpoint", default="http://127.0.0.1:8002/v1/chat/completions")
    parser.add_argument("--t3-threshold", type=float, default=0.85)
    parser.add_argument("--suite", action="store_true", help="Run full milestone ablation suite.")
    parser.add_argument("--output-json", default=str(RESULTS_DIR / "guardrail_eval.json"))
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
