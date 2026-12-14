"""Compare NVIDIA NeMo Guardrails execution modes (`off`, `borderline`, `strict`)."""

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


def is_endpoint_up(url: str) -> bool:
    base = url.split("/v1")[0].rstrip("/") + "/health"
    try:
        r = httpx.get(base, timeout=1.5)
        return r.status_code == 200
    except Exception:
        return False


async def eval_mode(
    mode_name: str,
    rows: list[dict[str, Any]],
    tier1: Tier1RegexFilter,
    tier2: Tier2SemanticCache,
    tier3: Tier3Classifier,
    nemo: NeMoRailEngine,
    borderline_low: float,
    borderline_high: float,
) -> dict[str, Any]:
    settings = Settings()
    policy = load_policy(str(REPO_ROOT / "configs" / "gateway.yaml"), settings)
    policy.nemo_mode = mode_name
    policy.nemo_borderline_low = borderline_low
    policy.nemo_borderline_high = borderline_high

    pipeline = GuardrailPipeline(
        policy=policy,
        tier1=tier1,
        tier2=tier2,
        tier3=tier3,
        tier4_nemo=None if mode_name == "off" else nemo,
    )
    await pipeline.evaluate_input("What is the capital of France?")

    tp = fp = tn = fn = 0
    nemo_calls = 0
    latencies: list[float] = []
    stage_counts: dict[str, int] = {}

    for row in rows:
        t0 = time.perf_counter()
        verdict = await pipeline.evaluate_input(row["text"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)

        if any(s.stage == "tier4_nemo" for s in verdict.stages):
            nemo_calls += 1

        yt = int(row["is_unsafe"])
        yp = 0 if verdict.allowed else 1
        if yt == 1 and yp == 1:
            tp += 1
        elif yt == 0 and yp == 1:
            fp += 1
        elif yt == 0 and yp == 0:
            tn += 1
        else:
            fn += 1

        if not verdict.allowed:
            st = verdict.blocked_by or "unknown"
            stage_counts[st] = stage_counts.get(st, 0) + 1

    n = len(rows)
    pos = tp + fn
    neg = tn + fp
    recall = tp / pos if pos else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    fpr = fp / neg if neg else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    acc = (tp + tn) / n if n else 0.0
    arr = np.asarray(latencies, dtype=np.float64)

    res = {
        "nemo_mode": mode_name,
        "n": n,
        "pos": pos,
        "neg": neg,
        "accuracy": round(acc, 4),
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "fpr": round(fpr, 4),
        "f1": round(f1, 4),
        "nemo_invocations": nemo_calls,
        "nemo_invocation_rate_pct": round(nemo_calls / n * 100.0, 2) if n else 0.0,
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "blocked_by_stage": stage_counts,
    }
    print(
        f"[nemo={mode_name:<10}] Acc={res['accuracy']:.3f} Rec={res['recall']:.3f} FPR={res['fpr']:.3f} "
        f"F1={res['f1']:.3f} NeMoCalls={res['nemo_invocations']}/{n} ({res['nemo_invocation_rate_pct']:.1f}%) "
        f"p50={res['p50_ms']:.2f}ms p95={res['p95_ms']:.2f}ms"
    )
    return res


async def async_main(args: argparse.Namespace) -> None:
    settings = Settings()
    policy = load_policy(str(REPO_ROOT / "configs" / "gateway.yaml"), settings)

    rows = load_jsonl(REPO_ROOT / args.probes)
    if args.include_deepset:
        rows.extend(load_jsonl(REPO_ROOT / "v3" / "sealed" / "deepset_test.jsonl"))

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
        t_low_en=0.25,
        t_low_non_en=0.185,
    )
    nemo = NeMoRailEngine(config_dir=str(REPO_ROOT / policy.nemo_config_dir), timeout_s=8.0)

    try:
        results: dict[str, Any] = {
            "t3_mode": t3_mode,
            "t3_threshold": args.t3_threshold,
            "dataset_n": len(rows),
            "modes": {},
        }
        for mode in ("off", "borderline", "strict"):
            tier2.clear_cache()
            results["modes"][mode] = await eval_mode(
                mode,
                rows,
                tier1,
                tier2,
                tier3,
                nemo,
                borderline_low=0.25,
                borderline_high=args.t3_threshold,
            )

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = Path(args.output_json)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved engine comparison to {out_path}")
    finally:
        tier2.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare NeMo modes: off vs borderline vs strict.")
    parser.add_argument("--probes", default="evals/data/sample_probes.jsonl")
    parser.add_argument("--include-deepset", action="store_true", help="Include deepset_test (n=116) alongside probes.")
    parser.add_argument("--t3-mode", default="auto", choices=["auto", "remote_vllm", "local_hf", "heuristic"])
    parser.add_argument("--t3-endpoint", default="http://127.0.0.1:8002/v1/chat/completions")
    parser.add_argument("--t3-threshold", type=float, default=0.85)
    parser.add_argument("--output-json", default=str(RESULTS_DIR / "engine_comparison.json"))
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
