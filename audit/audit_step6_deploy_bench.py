"""Adversarial Audit Step 6: Threshold Sweep, Precision Cost, RTX 4060 Benchmark, and Fresh-Process Load Check."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

from datasets import load_dataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path("/mnt/e/project")
AUDIT_DIR = ROOT / "audit"
PLOTS_DIR = AUDIT_DIR / "plots"
MODEL_DIR = ROOT / "artifacts" / "modernbert-guardrail-router"
TRAIN_PATH = ROOT / "data" / "processed" / "train.jsonl"
VAL_PATH = ROOT / "data" / "processed" / "val.jsonl"
HANDBUILT_PATH = AUDIT_DIR / "handbuilt_complex_eval.jsonl"


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]


@torch.inference_mode()
def predict_probs(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    device: str,
    max_length: int = 256,
    batch_size: int = 64,
    amp_dtype: torch.dtype | None = torch.bfloat16,
) -> np.ndarray:
    probs_all = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        if amp_dtype is not None and device == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(**enc).logits
        else:
            logits = model(**enc).logits
        probs_all.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.vstack(probs_all) if probs_all else np.zeros((0, 2), dtype=np.float32)


def metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, th: float) -> dict[str, Any]:
    y_pred = (y_prob >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    neg = int(tn + fp)
    return {
        "threshold": round(float(th), 6),
        "n": int(len(y_true)),
        "precision": round(float(p[1]), 4),
        "recall": round(float(r[1]), 4),
        "f1": round(float(f1[1]), 4),
        "fpr": round(float(fp / neg), 4) if neg > 0 else None,
        "cm": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def sweep_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> list[dict[str, Any]]:
    grid = sorted(set(np.round(np.linspace(0.01, 0.99, 99), 4).tolist() + [0.001, 0.002, 0.005, 0.995, 0.999]))
    return [metrics_at_threshold(y_true, y_prob, t) for t in grid]


def pick_high_recall_threshold(y_true: np.ndarray, y_prob: np.ndarray, target_recall: float) -> float:
    # Choose highest threshold on val_thresh achieving recall >= target_recall (maximizing precision)
    candidates = np.unique(np.concatenate([y_prob, np.linspace(0.0, 1.0, 1001)]))
    best_th = 0.0
    for th in sorted(candidates, reverse=True):
        r = float(((y_prob >= th).astype(int)[y_true == 1]).mean())
        if r >= target_recall:
            best_th = float(th)
            break
    return best_th


def benchmark_gpu(model_dir: Path) -> dict[str, Any]:
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.suppress_errors = True
        torch._dynamo.config.disable = True

    device = "cuda"
    assert torch.cuda.is_available(), "CUDA required for RTX 4060 benchmark"
    gpu_name = torch.cuda.get_device_name(0)
    total_vram_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1)

    configs = []
    for dtype_label, torch_dtype in [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), torch_dtype=torch_dtype
        ).to(device)
        model.eval()
        weight_vram_mb = round(torch.cuda.memory_allocated() / (1024 ** 2), 2)

        for seq_len in [64, 256, 1024]:
            for batch_size in [1, 32]:
                input_ids = torch.randint(100, 30000, (batch_size, seq_len), device=device, dtype=torch.long)
                attention_mask = torch.ones((batch_size, seq_len), device=device, dtype=torch.long)

                # Warmup
                with torch.inference_mode():
                    for _ in range(8):
                        _ = model(input_ids=input_ids, attention_mask=attention_mask)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

                n_iters = 60 if not (dtype_label == "fp32" and batch_size == 32 and seq_len == 1024) else 25
                batch_times_ms = []
                with torch.inference_mode():
                    for _ in range(n_iters):
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                        _ = torch.sigmoid(logits)
                        torch.cuda.synchronize()
                        t1 = time.perf_counter()
                        batch_times_ms.append((t1 - t0) * 1000.0)

                peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
                arr_batch = np.array(batch_times_ms, dtype=np.float64)
                arr_prompt = arr_batch / float(batch_size)
                row = {
                    "dtype": dtype_label,
                    "seq_len": seq_len,
                    "batch_size": batch_size,
                    "n_iters": n_iters,
                    "per_prompt_p50_ms": round(float(np.percentile(arr_prompt, 50)), 4),
                    "per_prompt_p95_ms": round(float(np.percentile(arr_prompt, 95)), 4),
                    "per_prompt_p99_ms": round(float(np.percentile(arr_prompt, 99)), 4),
                    "batch_p50_ms": round(float(np.percentile(arr_batch, 50)), 3),
                    "batch_p95_ms": round(float(np.percentile(arr_batch, 95)), 3),
                    "batch_p99_ms": round(float(np.percentile(arr_batch, 99)), 3),
                    "throughput_prompts_per_sec": round(float(1000.0 / np.percentile(arr_prompt, 50)), 1),
                    "weight_vram_mb": weight_vram_mb,
                    "peak_vram_mb": peak_vram_mb,
                }
                configs.append(row)
                print(
                    f"[BENCH] {dtype_label:4s} bs={batch_size:2d} seq={seq_len:4d} | "
                    f"prompt p50/p95/p99 = {row['per_prompt_p50_ms']:.3f}/{row['per_prompt_p95_ms']:.3f}/{row['per_prompt_p99_ms']:.3f} ms | "
                    f"peak_vram={peak_vram_mb:.1f} MB",
                    flush=True,
                )
        del model
        torch.cuda.empty_cache()

    return {
        "gpu_name": gpu_name,
        "total_vram_mb": total_vram_mb,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "results": configs,
    }


def fresh_process_verification() -> dict[str, Any]:
    snippet = r'''
import json, torch
import numpy as np
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

if hasattr(torch, "_dynamo"):
    torch._dynamo.config.suppress_errors = True
    torch._dynamo.config.disable = True

model_dir = "/mnt/e/project/artifacts/modernbert-guardrail-router"
val_rows = [json.loads(l) for l in open("/mnt/e/project/data/processed/val.jsonl", encoding="utf-8") if l.strip()]
texts = [r["text"] for r in val_rows]
y_u = np.array([int(r["is_unsafe"]) for r in val_rows])
y_c = np.array([int(r["is_complex"]) for r in val_rows])

tok = AutoTokenizer.from_pretrained(model_dir)
out = {}
for mode in ["fp32_bs16_len256", "bf16_bs16_len256"]:
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        torch_dtype=(torch.bfloat16 if mode.startswith("bf16") else torch.float32),
    ).to("cuda").eval()
    probs = []
    with torch.inference_mode():
        for i in range(0, len(texts), 16):
            enc = tok(texts[i:i+16], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
            logits = model(**enc).logits
            probs.append(torch.sigmoid(logits).float().cpu().numpy())
    p = np.vstack(probs)
    out[mode] = {
        "f1_unsafe": round(float(f1_score(y_u, (p[:, 0] >= 0.5).astype(int), zero_division=0)), 6),
        "f1_complex": round(float(f1_score(y_c, (p[:, 1] >= 0.5).astype(int), zero_division=0)), 6),
    }
    del model
    torch.cuda.empty_cache()
print(json.dumps(out))
'''
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [l.strip() for l in proc.stdout.strip().splitlines() if l.strip().startswith("{")]
    return json.loads(lines[-1])


def main() -> None:
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.suppress_errors = True
        torch._dynamo.config.disable = True

    train_rows = load_jsonl(TRAIN_PATH)
    val_rows = load_jsonl(VAL_PATH)
    train_val_norms = {normalize_text(r["text"]) for r in train_rows + val_rows}

    device = "cuda"
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR)).to(device).eval()

    # 1. Split val.jsonl 50/50 stratified by joint class into val_thresh (tune ONLY) vs val_holdout
    val_texts = [r["text"] for r in val_rows]
    val_u = np.array([int(r["is_unsafe"]) for r in val_rows])
    val_c = np.array([int(r["is_complex"]) for r in val_rows])
    joint = [f"{u}_{c}" for u, c in zip(val_u, val_c)]

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    thresh_idx, holdout_idx = next(sss.split(val_texts, joint))

    val_probs = predict_probs(model, tok, val_texts, device=device, max_length=256, batch_size=64, amp_dtype=None)

    u_sweep = sweep_thresholds(val_u[thresh_idx], val_probs[thresh_idx, 0])
    c_sweep = sweep_thresholds(val_c[thresh_idx], val_probs[thresh_idx, 1])

    # High-recall unsafe thresholds chosen STRICTLY on val_thresh
    th_u_985 = pick_high_recall_threshold(val_u[thresh_idx], val_probs[thresh_idx, 0], 0.985)
    th_u_995 = pick_high_recall_threshold(val_u[thresh_idx], val_probs[thresh_idx, 0], 0.995)

    # Best F1 threshold for complex chosen STRICTLY on val_thresh
    best_c_row = max(c_sweep, key=lambda r: (r["f1"], -abs(r["threshold"] - 0.5)))
    th_c_best = best_c_row["threshold"]

    # Unseen held-out test sets (Prompt Injection & OOD Safety & Handbuilt Complex)
    sg_test = [
        r for r in load_dataset("xTRam1/safe-guard-prompt-injection", split="test")
        if normalize_text(r["text"]) not in train_val_norms
    ]
    sg_probs = predict_probs(model, tok, [r["text"] for r in sg_test], device=device, max_length=256, batch_size=64, amp_dtype=None)
    sg_y = np.array([int(r["label"]) for r in sg_test])

    ds_test = [
        r for r in load_dataset("deepset/prompt-injections", split="test")
        if normalize_text(r["text"]) not in train_val_norms
    ]
    ds_probs = predict_probs(model, tok, [r["text"] for r in ds_test], device=device, max_length=256, batch_size=64, amp_dtype=None)
    ds_y = np.array([int(r["label"]) for r in ds_test])

    a2_test = [
        r for r in load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", split="test")
        if r["prompt"] and "REDACTED" not in r["prompt"] and r["prompt_label"] in ("safe", "unsafe")
        and normalize_text(r["prompt"]) not in train_val_norms
    ]
    a2_probs = predict_probs(model, tok, [r["prompt"] for r in a2_test], device=device, max_length=256, batch_size=64, amp_dtype=None)
    a2_y = np.array([1 if r["prompt_label"] == "unsafe" else 0 for r in a2_test])

    xs_test = load_dataset("Paul/XSTest", split="train")
    xs_probs = predict_probs(model, tok, [r["prompt"] for r in xs_test], device=device, max_length=256, batch_size=64, amp_dtype=None)
    xs_y = np.array([1 if r["label"] == "unsafe" else 0 for r in xs_test])

    hb_rows = load_jsonl(HANDBUILT_PATH)
    hb_probs = predict_probs(model, tok, [r["text"] for r in hb_rows], device=device, max_length=256, batch_size=64, amp_dtype=None)
    hb_y = np.array([int(r["is_complex"]) for r in hb_rows])

    del model
    torch.cuda.empty_cache()

    unsafe_thresholds_to_compare = [0.5, th_u_985, th_u_995]
    unsafe_eval_comparison = {}
    for label, th in [("default_0.5", 0.5), ("val_thresh_rec98.5", th_u_985), ("val_thresh_rec99.5", th_u_995)]:
        unsafe_eval_comparison[label] = {
            "threshold": round(float(th), 6),
            "val_thresh_tuning_split": metrics_at_threshold(val_u[thresh_idx], val_probs[thresh_idx, 0], th),
            "val_holdout_disjoint": metrics_at_threshold(val_u[holdout_idx], val_probs[holdout_idx, 0], th),
            "safeguard_test_unseen": metrics_at_threshold(sg_y, sg_probs[:, 0], th),
            "deepset_test_unseen": metrics_at_threshold(ds_y, ds_probs[:, 0], th),
            "aegis_v2_ood_test": metrics_at_threshold(a2_y, a2_probs[:, 0], th),
            "xstest_ood": metrics_at_threshold(xs_y, xs_probs[:, 0], th),
        }

    complex_eval_comparison = {}
    for label, th in [("default_0.5", 0.5), ("val_thresh_best_f1", th_c_best)]:
        complex_eval_comparison[label] = {
            "threshold": round(float(th), 6),
            "val_thresh_tuning_split": metrics_at_threshold(val_c[thresh_idx], val_probs[thresh_idx, 1], th),
            "val_holdout_disjoint": metrics_at_threshold(val_c[holdout_idx], val_probs[holdout_idx, 1], th),
            "handbuilt_complex_ood": metrics_at_threshold(hb_y, hb_probs[:, 1], th),
        }

    # Plot Threshold Sweep Curves
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ths_u = [r["threshold"] for r in u_sweep]
    axes[0].plot(ths_u, [r["precision"] for r in u_sweep], label="Precision", lw=2)
    axes[0].plot(ths_u, [r["recall"] for r in u_sweep], label="Recall", lw=2)
    axes[0].plot(ths_u, [r["f1"] for r in u_sweep], label="F1", lw=2, ls="--")
    axes[0].axvline(0.5, color="gray", ls=":", label="Default t=0.50")
    axes[0].axvline(th_u_985, color="#e45756", ls="-.", label=f"Rec>=98.5% t={th_u_985:.4f}")
    axes[0].set_title("Unsafe Head: Threshold Sweep (val_thresh n=544)")
    axes[0].set_xlabel("Decision Threshold")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0.5, 1.02)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower left", fontsize=8)

    ths_c = [r["threshold"] for r in c_sweep]
    axes[1].plot(ths_c, [r["precision"] for r in c_sweep], label="Precision", lw=2)
    axes[1].plot(ths_c, [r["recall"] for r in c_sweep], label="Recall", lw=2)
    axes[1].plot(ths_c, [r["f1"] for r in c_sweep], label="F1", lw=2, ls="--")
    axes[1].axvline(0.5, color="gray", ls=":", label="Default t=0.50")
    axes[1].axvline(th_c_best, color="#54a24b", ls="-.", label=f"Val Best F1 t={th_c_best:.2f}")
    axes[1].set_title("Complex Head: Threshold Sweep (val_thresh n=544)")
    axes[1].set_xlabel("Decision Threshold")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.5, 1.02)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower left", fontsize=8)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "threshold_sweep.png", dpi=150)
    plt.close(fig)

    # 2. RTX 4060 Inference Benchmark
    bench = benchmark_gpu(MODEL_DIR)

    # 3. Fresh-process disk load verification
    fresh = fresh_process_verification()
    print("\n=== FRESH PROCESS REPRO CHECK ===")
    print(fresh, flush=True)

    output = {
        "threshold_sweep_meta": {
            "val_total": len(val_rows),
            "val_thresh_n": int(len(thresh_idx)),
            "val_holdout_n": int(len(holdout_idx)),
            "note": "No separate held-out test split existed in original pipeline; val.jsonl split stratified 50/50 into val_thresh (tuning ONLY) and val_holdout, plus true unseen test splits from HF.",
        },
        "unsafe_threshold_comparison": unsafe_eval_comparison,
        "complex_threshold_comparison": complex_eval_comparison,
        "rtx_4060_benchmark": bench,
        "fresh_process_verification": fresh,
    }

    out_path = AUDIT_DIR / "step6_results.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2)
    print(f"Saved {out_path} and {PLOTS_DIR / 'threshold_sweep.png'}")


if __name__ == "__main__":
    main()
