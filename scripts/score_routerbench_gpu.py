"""Batch-score all 36,497 prompts of withmartian/routerbench (0-shot) using v3 complex head on GPU."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import time

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

_spec = importlib.util.spec_from_file_location(
    "canonicalizer", "/mnt/e/project/src/aegis_route/guardrails/canonicalizer.py"
)
assert _spec and _spec.loader
_canon_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_canon_mod)
canonicalize_base = _canon_mod.canonicalize_base


def main() -> None:
    model_dir = Path("/mnt/e/project/v3/artifacts/guardrail-router-v3")
    cfg = json.loads((model_dir / "router_config.json").read_text(encoding="utf-8"))
    temp_complex = max(1e-4, float(cfg.get("temperatures", {}).get("complex", 1.0)))
    max_len = int(cfg.get("max_length", 256))
    use_canon = bool(cfg.get("canonicalization", {}).get("enabled", False))

    print(f"Loading v3 complex model from {model_dir} (temp_complex={temp_complex}, max_len={max_len}, use_canon={use_canon})...")
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    mdl = AutoModelForSequenceClassification.from_pretrained(str(model_dir), dtype=torch.bfloat16).to("cuda")
    mdl.eval()

    from huggingface_hub import hf_hub_download

    pkl_path = hf_hub_download("withmartian/routerbench", "routerbench_0shot.pkl", repo_type="dataset")
    df = pd.read_pickle(pkl_path)
    prompts = [str(p) for p in df["prompt"].tolist()]
    n = len(prompts)
    print(f"Scoring {n} RouterBench prompts on CUDA (bs=64)...")

    scores: list[float] = []
    t0 = time.perf_counter()
    bs = 64
    with torch.inference_mode():
        for start in range(0, n, bs):
            batch_raw = prompts[start : start + bs]
            batch_txt = [canonicalize_base(x)[0] if use_canon else x for x in batch_raw]
            enc = tok(batch_txt, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
            logits = mdl(**enc).logits[:, 1].float().cpu().tolist()
            for lg in logits:
                x = max(-40.0, min(40.0, float(lg) / temp_complex))
                scores.append(round(1.0 / (1.0 + math.exp(-x)), 6))
            if (start // bs) % 100 == 0 and start > 0:
                elapsed = time.perf_counter() - t0
                rate = start / elapsed
                print(f"  {start}/{n} ({rate:.0f} prompts/s)")

    out_dir = Path("/mnt/e/project/evals/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "routerbench_0shot_scores.csv.gz"
    out_df = pd.DataFrame({
        "sample_id": df["sample_id"].tolist(),
        "eval_name": df["eval_name"].tolist(),
        "prompt_len": [len(p) for p in prompts],
        "v3_complex_prob": scores,
    })
    out_df.to_csv(out_path, index=False, compression="gzip")
    elapsed = time.perf_counter() - t0
    print(f"Saved {len(out_df)} scores to {out_path} in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
