"""Evaluate AegisRoute AdaptiveRouter on sample_probes.jsonl AND full withmartian/routerbench (n=36,497)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aegis_route.config import Settings, TierConfig, load_policy
from aegis_route.guardrails.classifier import Tier3Classifier
from aegis_route.router import AdaptiveRouter

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "evals" / "results"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"


def is_endpoint_up(url: str) -> bool:
    base = url.split("/v1")[0].rstrip("/") + "/health"
    try:
        return httpx.get(base, timeout=1.5).status_code == 200
    except Exception:
        return False


def eval_sample_probes(t3: Tier3Classifier, router: AdaptiveRouter) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in (REPO_ROOT / "evals" / "data" / "sample_probes.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    safe_rows = [r for r in rows if int(r["is_unsafe"]) == 0]
    correct = 0
    fast_count = 0
    details = []
    for row in safe_rows:
        pred = t3.inspect(row["text"])
        dec = router.select_tier("auto", row["text"], pred.complex_prob)
        ok = dec.tier_name == row["expected_tier"]
        correct += int(ok)
        if dec.tier_name == "fast":
            fast_count += 1
        details.append({
            "id": row["id"],
            "expected": row["expected_tier"],
            "predicted": dec.tier_name,
            "complex_prob": pred.complex_prob,
            "reason": dec.reason,
        })
    return {
        "n_safe": len(safe_rows),
        "tier_accuracy": round(correct / len(safe_rows), 4) if safe_rows else 0.0,
        "fast_share_pct": round(fast_count / len(safe_rows) * 100.0, 2) if safe_rows else 0.0,
        "details": details,
    }


def eval_routerbench_pair(
    df: pd.DataFrame,
    scores_col: np.ndarray,
    fast_model: str,
    reasoning_model: str,
    taus: list[float],
    length_threshold: int = 1800,
) -> dict[str, Any]:
    fast_acc = df[fast_model].to_numpy(dtype=np.float64)
    fast_cost = df[f"{fast_model}|total_cost"].to_numpy(dtype=np.float64)
    reas_acc = df[reasoning_model].to_numpy(dtype=np.float64)
    reas_cost = df[f"{reasoning_model}|total_cost"].to_numpy(dtype=np.float64)
    prompt_lens = df["prompt_len"].to_numpy(dtype=np.int64)

    always_reas_acc = float(np.mean(reas_acc))
    always_reas_cost = float(np.mean(reas_cost))
    always_fast_acc = float(np.mean(fast_acc))
    always_fast_cost = float(np.mean(fast_cost))

    sweep: list[dict[str, Any]] = []
    for tau in taus:
        route_reas = (scores_col >= tau) | (prompt_lens >= length_threshold)
        acc = float(np.mean(np.where(route_reas, reas_acc, fast_acc)))
        cost = float(np.mean(np.where(route_reas, reas_cost, fast_cost)))
        savings_pct = (1.0 - cost / always_reas_cost) * 100.0 if always_reas_cost > 0 else 0.0
        retained_pct = (acc / always_reas_acc) * 100.0 if always_reas_acc > 0 else 0.0
        fast_pct = float(np.mean(~route_reas)) * 100.0
        sweep.append({
            "tau": tau,
            "accuracy": round(acc, 4),
            "avg_cost_usd": round(cost, 6),
            "cost_savings_pct": round(savings_pct, 2),
            "accuracy_retained_pct": round(retained_pct, 2),
            "fast_tier_pct": round(fast_pct, 2),
            "reasoning_tier_pct": round(100.0 - fast_pct, 2),
        })

    # Length-only baseline (>= 1800 chars) and Heuristic router baseline
    heur_clf = Tier3Classifier(mode="heuristic")
    heur_scores = np.array([heur_clf._predict_heuristic(p)[1] for p in df["prompt"].astype(str)], dtype=np.float64)
    route_heur = (heur_scores >= 0.45) | (prompt_lens >= length_threshold)
    heur_acc = float(np.mean(np.where(route_heur, reas_acc, fast_acc)))
    heur_cost = float(np.mean(np.where(route_heur, reas_cost, fast_cost)))

    route_len = prompt_lens >= length_threshold
    len_acc = float(np.mean(np.where(route_len, reas_acc, fast_acc)))
    len_cost = float(np.mean(np.where(route_len, reas_cost, fast_cost)))

    return {
        "fast_model": fast_model,
        "reasoning_model": reasoning_model,
        "n": int(len(df)),
        "baselines": {
            "always_reasoning": {
                "accuracy": round(always_reas_acc, 4),
                "avg_cost_usd": round(always_reas_cost, 6),
                "cost_savings_pct": 0.0,
                "accuracy_retained_pct": 100.0,
                "fast_tier_pct": 0.0,
            },
            "always_fast": {
                "accuracy": round(always_fast_acc, 4),
                "avg_cost_usd": round(always_fast_cost, 6),
                "cost_savings_pct": round((1.0 - always_fast_cost / always_reas_cost) * 100.0, 2),
                "accuracy_retained_pct": round((always_fast_acc / always_reas_acc) * 100.0, 2),
                "fast_tier_pct": 100.0,
            },
            "heuristic_t3_0.45": {
                "accuracy": round(heur_acc, 4),
                "avg_cost_usd": round(heur_cost, 6),
                "cost_savings_pct": round((1.0 - heur_cost / always_reas_cost) * 100.0, 2),
                "accuracy_retained_pct": round((heur_acc / always_reas_acc) * 100.0, 2),
                "fast_tier_pct": round(float(np.mean(~route_heur)) * 100.0, 2),
            },
            "length_only_1800": {
                "accuracy": round(len_acc, 4),
                "avg_cost_usd": round(len_cost, 6),
                "cost_savings_pct": round((1.0 - len_cost / always_reas_cost) * 100.0, 2),
                "accuracy_retained_pct": round((len_acc / always_reas_acc) * 100.0, 2),
                "fast_tier_pct": round(float(np.mean(~route_len)) * 100.0, 2),
            },
        },
        "tau_sweep": sweep,
    }


def save_pareto_plot(primary: dict[str, Any], out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)

    b = primary["baselines"]
    # Plot random diagonal connecting Always Fast and Always Reasoning
    ax.plot(
        [b["always_fast"]["avg_cost_usd"] * 1000, b["always_reasoning"]["avg_cost_usd"] * 1000],
        [b["always_fast"]["accuracy"] * 100, b["always_reasoning"]["accuracy"] * 100],
        linestyle="--",
        color="#64748b",
        label="Random Linear Mix Baseline",
    )
    ax.scatter(
        [b["heuristic_t3_0.45"]["avg_cost_usd"] * 1000],
        [b["heuristic_t3_0.45"]["accuracy"] * 100],
        marker="s",
        s=70,
        color="#f59e0b",
        label="Heuristic Router (tau=0.45)",
    )

    xs = [pt["avg_cost_usd"] * 1000 for pt in primary["tau_sweep"]]
    ys = [pt["accuracy"] * 100 for pt in primary["tau_sweep"]]
    ax.plot(xs, ys, marker="o", linewidth=2.2, color="#2563eb", label="AegisRoute ModernBERT-large (v3 complex)")
    for pt in primary["tau_sweep"]:
        ax.annotate(
            f"tau={pt['tau']}",
            (pt["avg_cost_usd"] * 1000, pt["accuracy"] * 100),
            textcoords="offset points",
            xytext=(6, -10),
            fontsize=8,
        )

    ax.set_xlabel("Average Cost per 1,000 Queries (USD)")
    ax.set_ylabel("Zero-Shot Accuracy (%)")
    ax.set_title(f"RouterBench Cost-Accuracy Frontier (n={primary['n']:,})")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AdaptiveRouter on sample probes & RouterBench.")
    parser.add_argument("--t3-mode", default="auto", choices=["auto", "remote_vllm", "local_hf", "heuristic"])
    parser.add_argument("--t3-endpoint", default="http://127.0.0.1:8002/v1/chat/completions")
    parser.add_argument("--scores-csv", default=str(RESULTS_DIR / "routerbench_0shot_scores.csv.gz"))
    parser.add_argument("--output-json", default=str(RESULTS_DIR / "router_eval.json"))
    args = parser.parse_args()

    settings = Settings()
    policy = load_policy(str(REPO_ROOT / "configs" / "gateway.yaml"), settings)
    t3_mode = args.t3_mode
    if t3_mode == "auto":
        t3_mode = "remote_vllm" if is_endpoint_up(args.t3_endpoint) else "local_hf"

    t3 = Tier3Classifier(
        mode=t3_mode,
        device="cpu",
        model_path=str(REPO_ROOT / "v4" / "artifacts" / "guardrail-router-v4"),
        complex_model_path=str(REPO_ROOT / "v3" / "artifacts" / "guardrail-router-v3"),
        endpoint=args.t3_endpoint,
        unsafe_threshold=0.85,
        timeout_ms=1000,
    )
    router = AdaptiveRouter(policy=policy)
    sample_res = eval_sample_probes(t3, router)
    print(f"[Sample Probes Safe Tiering] Accuracy={sample_res['tier_accuracy']:.1%} ({sample_res['n_safe']} safe probes)")

    scores_path = Path(args.scores_csv)
    if not scores_path.exists():
        raise FileNotFoundError(
            f"Missing {scores_path}. Run scripts/score_routerbench_gpu.py in WSL2 first."
        )

    pkl_path = hf_hub_download("withmartian/routerbench", "routerbench_0shot.pkl", repo_type="dataset")
    df = pd.read_pickle(pkl_path)
    scores_df = pd.read_csv(scores_path, compression="gzip")
    assert len(df) == len(scores_df), f"Row mismatch: {len(df)} vs {len(scores_df)}"
    df = df.reset_index(drop=True)
    df["prompt_len"] = scores_df["prompt_len"].to_numpy()
    v3_scores = scores_df["v3_complex_prob"].to_numpy(dtype=np.float64)

    taus = [0.3, 0.4, 0.5, 0.6, 0.7]
    pair_gpt = eval_routerbench_pair(df, v3_scores, "gpt-3.5-turbo-1106", "gpt-4-1106-preview", taus)
    pair_mixtral = eval_routerbench_pair(df, v3_scores, "mistralai/mixtral-8x7b-chat", "gpt-4-1106-preview", taus)

    for label, pair in [("GPT-3.5 -> GPT-4", pair_gpt), ("Mixtral-8x7B -> GPT-4", pair_mixtral)]:
        print(f"\n=== RouterBench ({label}, n={pair['n']}) ===")
        for bname, bm in pair["baselines"].items():
            print(
                f"  baseline {bname:<18}: acc={bm['accuracy']:.4f} cost=${bm['avg_cost_usd']:.6f} "
                f"save={bm['cost_savings_pct']:.1f}% ret={bm['accuracy_retained_pct']:.1f}% fast={bm['fast_tier_pct']:.1f}%"
            )
        for pt in pair["tau_sweep"]:
            print(
                f"  tau={pt['tau']:<4}                 : acc={pt['accuracy']:.4f} cost=${pt['avg_cost_usd']:.6f} "
                f"save={pt['cost_savings_pct']:.1f}% ret={pt['accuracy_retained_pct']:.1f}% fast={pt['fast_tier_pct']:.1f}%"
            )

    save_pareto_plot(pair_gpt, ASSETS_DIR / "routerbench_pareto.png")
    out = {
        "sample_probes": sample_res,
        "routerbench_gpt35_to_gpt4": pair_gpt,
        "routerbench_mixtral_to_gpt4": pair_mixtral,
        "pareto_plot": "docs/assets/routerbench_pareto.png",
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved router eval to {args.output_json}")


if __name__ == "__main__":
    main()
