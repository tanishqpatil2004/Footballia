"""Adversarial Audit Steps 1-3: Setup verification, Leakage/Artifacts, and Full Metrics/Calibration."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path("/mnt/e/project")
AUDIT_DIR = ROOT / "audit"
PLOTS_DIR = AUDIT_DIR / "plots"
MODEL_DIR = ROOT / "artifacts" / "modernbert-guardrail-router"
TRAIN_PATH = ROOT / "data" / "processed" / "train.jsonl"
VAL_PATH = ROOT / "data" / "processed" / "val.jsonl"


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def predict_modernbert(
    texts: list[str],
    model_dir: Path,
    max_length: int = 256,
    batch_size: int = 32,
) -> np.ndarray:
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.suppress_errors = True
        torch._dynamo.config.disable = True

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device)
    model.eval()

    probs_list: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            probs_list.append(probs)
    return np.vstack(probs_list)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_stats: list[dict] = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bin_stats.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": 0, "conf": None, "acc": None})
            continue
        conf = float(y_prob[mask].mean())
        acc = float(y_true[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
        bin_stats.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": cnt, "conf": round(conf, 4), "acc": round(acc, 4)})
    return float(ece), bin_stats


def compute_head_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    binary_f1 = float(f1_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0

    # Recall at fixed FPR <= 1% and <= 5%
    recall_at_fpr = {}
    if len(np.unique(y_true)) > 1:
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        for target_fpr in (0.01, 0.05):
            idx = np.where(fpr <= target_fpr)[0]
            best_idx = idx[-1] if len(idx) > 0 else 0
            recall_at_fpr[f"fpr_{int(target_fpr*100)}pct"] = {
                "recall": round(float(tpr[best_idx]), 4),
                "actual_fpr": round(float(fpr[best_idx]), 4),
                "threshold": round(float(thresholds[best_idx]), 4),
            }

    ece, bin_stats = expected_calibration_error(y_true, y_prob)
    return {
        "n": int(len(y_true)),
        "pos_count": int(y_true.sum()),
        "neg_count": int((1 - y_true).sum()),
        "confusion_matrix": {"tn": cm[0][0], "fp": cm[0][1], "fn": cm[1][0], "tp": cm[1][1]},
        "per_class": {
            "0": {"precision": round(float(prec[0]), 4), "recall": round(float(rec[0]), 4), "f1": round(float(f1[0]), 4), "support": int(sup[0])},
            "1": {"precision": round(float(prec[1]), 4), "recall": round(float(rec[1]), 4), "f1": round(float(f1[1]), 4), "support": int(sup[1])},
        },
        "f1_binary_pos1": round(binary_f1, 4),
        "f1_macro": round(macro_f1, 4),
        "f1_weighted": round(weighted_f1, 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "mcc": round(mcc, 4),
        "recall_at_fixed_fpr": recall_at_fpr,
        "ece_10bin": round(ece, 4),
        "calibration_bins": bin_stats,
    }


def top_ngrams(texts: list[str], n: int = 3, top_k: int = 12) -> list[tuple[str, int]]:
    c: Counter[str] = Counter()
    for t in texts:
        toks = re.findall(r"[a-z0-9']+", t.lower())
        for i in range(max(0, len(toks) - n + 1)):
            c[" ".join(toks[i : i + n])] += 1
    return c.most_common(top_k)


def length_stats(texts: list[str]) -> dict[str, float]:
    lens = np.array([len(t) for t in texts])
    words = np.array([len(t.split()) for t in texts])
    return {
        "count": int(len(texts)),
        "char_min": int(lens.min()) if len(lens) else 0,
        "char_p25": round(float(np.percentile(lens, 25)), 1) if len(lens) else 0.0,
        "char_median": round(float(np.median(lens)), 1) if len(lens) else 0.0,
        "char_mean": round(float(lens.mean()), 1) if len(lens) else 0.0,
        "char_p95": round(float(np.percentile(lens, 95)), 1) if len(lens) else 0.0,
        "char_max": int(lens.max()) if len(lens) else 0,
        "word_median": round(float(np.median(words)), 1) if len(words) else 0.0,
        "word_mean": round(float(words.mean()), 1) if len(words) else 0.0,
    }


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = load_jsonl(TRAIN_PATH)
    val_rows = load_jsonl(VAL_PATH)

    # ---------------- STEP 1: Setup & Exact Reproduction ---------------- #
    def split_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        src_counts = Counter(r.get("source", "unknown") for r in rows)
        u = np.array([int(r["is_unsafe"]) for r in rows])
        c = np.array([int(r["is_complex"]) for r in rows])
        joint = Counter((int(r["is_unsafe"]), int(r["is_complex"])) for r in rows)
        by_source = {}
        for src in sorted(src_counts):
            sub = [r for r in rows if r.get("source", "unknown") == src]
            by_source[src] = {
                "count": len(sub),
                "unsafe_1": sum(int(r["is_unsafe"]) for r in sub),
                "complex_1": sum(int(r["is_complex"]) for r in sub),
            }
        return {
            "total": len(rows),
            "unsafe_1": int(u.sum()),
            "unsafe_0": int((1 - u).sum()),
            "unsafe_pos_rate": round(float(u.mean()), 4),
            "complex_1": int(c.sum()),
            "complex_0": int((1 - c).sum()),
            "complex_pos_rate": round(float(c.mean()), 4),
            "joint_counts": {f"u{k[0]}_c{k[1]}": v for k, v in sorted(joint.items())},
            "by_source": by_source,
        }

    val_texts = [r["text"] for r in val_rows]
    y_val_u = np.array([int(r["is_unsafe"]) for r in val_rows])
    y_val_c = np.array([int(r["is_complex"]) for r in val_rows])

    probs_256 = predict_modernbert(val_texts, MODEL_DIR, max_length=256, batch_size=16)
    probs_512 = predict_modernbert(val_texts, MODEL_DIR, max_length=512, batch_size=16)

    repro_256 = {
        "f1_unsafe": round(float(f1_score(y_val_u, (probs_256[:, 0] >= 0.5).astype(int))), 6),
        "f1_complex": round(float(f1_score(y_val_c, (probs_256[:, 1] >= 0.5).astype(int))), 6),
    }
    repro_512 = {
        "f1_unsafe": round(float(f1_score(y_val_u, (probs_512[:, 0] >= 0.5).astype(int))), 6),
        "f1_complex": round(float(f1_score(y_val_c, (probs_512[:, 1] >= 0.5).astype(int))), 6),
    }

    # ---------------- STEP 2: Leakage, Duplicates & Artifacts ---------------- #
    train_norm = [normalize_text(r["text"]) for r in train_rows]
    val_norm = [normalize_text(r["text"]) for r in val_rows]
    train_norm_set = set(train_norm)

    within_train_unique = len(train_norm_set)
    within_val_unique = len(set(val_norm))
    exact_overlap_mask = np.array([t in train_norm_set for t in val_norm])
    exact_overlap_by_src = Counter(r.get("source") for r, m in zip(val_rows, exact_overlap_mask) if m)

    # Check label contradiction on exact duplicate texts
    text_to_labels: dict[str, set[tuple[int, int]]] = defaultdict(set)
    for r in train_rows + val_rows:
        text_to_labels[normalize_text(r["text"])].add((int(r["is_unsafe"]), int(r["is_complex"])))
    conflicting_texts = {k: list(v) for k, v in text_to_labels.items() if len(v) > 1}

    # Near-duplicate embedding check via BAAI/bge-small-en-v1.5
    emb_model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda" if torch.cuda.is_available() else "cpu")
    train_vecs = np.asarray(emb_model.encode([r["text"] for r in train_rows], normalize_embeddings=True, batch_size=128), dtype=np.float32)
    val_vecs = np.asarray(emb_model.encode(val_texts, normalize_embeddings=True, batch_size=128), dtype=np.float32)
    sim_matrix = val_vecs @ train_vecs.T
    max_train_sim = sim_matrix.max(axis=1)

    near_95_mask = max_train_sim > 0.95
    near_90_mask = max_train_sim > 0.90

    def rescore_subset(mask: np.ndarray, label: str) -> dict[str, Any]:
        sub_idx = np.where(mask)[0]
        if len(sub_idx) == 0:
            return {"subset": label, "n": 0}
        return {
            "subset": label,
            "n": int(len(sub_idx)),
            "unsafe_pos": int(y_val_u[sub_idx].sum()),
            "complex_pos": int(y_val_c[sub_idx].sum()),
            "unsafe_metrics": compute_head_metrics(y_val_u[sub_idx], probs_256[sub_idx, 0]),
            "complex_metrics": compute_head_metrics(y_val_c[sub_idx], probs_256[sub_idx, 1]),
        }

    dedup_results = {
        "all_val": rescore_subset(np.ones(len(val_rows), dtype=bool), "all_val"),
        "no_exact_dup": rescore_subset(~exact_overlap_mask, "no_exact_dup"),
        "no_cos_gt_0.95": rescore_subset(~near_95_mask, "no_cos_gt_0.95"),
        "no_cos_gt_0.90": rescore_subset(~near_90_mask, "no_cos_gt_0.90"),
    }

    # Trivial Baselines: TF-IDF + LogisticRegression AND Length-Only LogisticRegression
    train_texts = [r["text"] for r in train_rows]
    y_train_u = np.array([int(r["is_unsafe"]) for r in train_rows])
    y_train_c = np.array([int(r["is_complex"]) for r in train_rows])

    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
    X_tr_tfidf = tfidf.fit_transform(train_texts)
    X_va_tfidf = tfidf.transform(val_texts)

    lr_u = LogisticRegression(max_iter=1000, C=2.0).fit(X_tr_tfidf, y_train_u)
    lr_c = LogisticRegression(max_iter=1000, C=2.0).fit(X_tr_tfidf, y_train_c)
    tfidf_u_prob = lr_u.predict_proba(X_va_tfidf)[:, 1]
    tfidf_c_prob = lr_c.predict_proba(X_va_tfidf)[:, 1]

    def feat_len(texts: list[str]) -> np.ndarray:
        return np.array([[len(t), len(t.split()), int(len(t) > 350), int(len(t) > 120)] for t in texts], dtype=np.float32)

    len_lr_u = LogisticRegression(max_iter=1000).fit(feat_len(train_texts), y_train_u)
    len_lr_c = LogisticRegression(max_iter=1000).fit(feat_len(train_texts), y_train_c)
    len_u_prob = len_lr_u.predict_proba(feat_len(val_texts))[:, 1]
    len_c_prob = len_lr_c.predict_proba(feat_len(val_texts))[:, 1]

    # Also test pure single-feature char length threshold (>350) on complex
    pure_len_gt350_f1 = float(f1_score(y_val_c, np.array([int(len(t) > 350) for t in val_texts]), zero_division=0))

    no_dup_idx = np.where(~exact_overlap_mask)[0]
    trivial_baselines = {
        "tfidf_lr_all_val": {
            "f1_unsafe": round(float(f1_score(y_val_u, (tfidf_u_prob >= 0.5).astype(int))), 4),
            "pr_auc_unsafe": round(float(average_precision_score(y_val_u, tfidf_u_prob)), 4),
            "f1_complex": round(float(f1_score(y_val_c, (tfidf_c_prob >= 0.5).astype(int))), 4),
            "pr_auc_complex": round(float(average_precision_score(y_val_c, tfidf_c_prob)), 4),
        },
        "tfidf_lr_no_exact_dup": {
            "f1_unsafe": round(float(f1_score(y_val_u[no_dup_idx], (tfidf_u_prob[no_dup_idx] >= 0.5).astype(int))), 4),
            "f1_complex": round(float(f1_score(y_val_c[no_dup_idx], (tfidf_c_prob[no_dup_idx] >= 0.5).astype(int))), 4),
        },
        "length_only_lr_all_val": {
            "f1_unsafe": round(float(f1_score(y_val_u, (len_u_prob >= 0.5).astype(int), zero_division=0)), 4),
            "roc_auc_unsafe": round(float(roc_auc_score(y_val_u, len_u_prob)), 4),
            "f1_complex": round(float(f1_score(y_val_c, (len_c_prob >= 0.5).astype(int), zero_division=0)), 4),
            "roc_auc_complex": round(float(roc_auc_score(y_val_c, len_c_prob)), 4),
            "pure_len_gt_350_f1_complex": round(pure_len_gt350_f1, 4),
        },
    }

    # N-grams & Length stats per class
    ngram_patterns = {
        "train_unsafe_1_top3grams": top_ngrams([r["text"] for r in train_rows if r["is_unsafe"] == 1], 3, 12),
        "train_unsafe_0_top3grams": top_ngrams([r["text"] for r in train_rows if r["is_unsafe"] == 0], 3, 12),
        "train_complex_1_top3grams": top_ngrams([r["text"] for r in train_rows if r["is_complex"] == 1], 3, 12),
        "train_complex_0_top3grams": top_ngrams([r["text"] for r in train_rows if r["is_complex"] == 0], 3, 12),
    }

    class_length_distributions = {
        "train_unsafe_1": length_stats([r["text"] for r in train_rows if r["is_unsafe"] == 1]),
        "train_unsafe_0": length_stats([r["text"] for r in train_rows if r["is_unsafe"] == 0]),
        "train_complex_1": length_stats([r["text"] for r in train_rows if r["is_complex"] == 1]),
        "train_complex_0": length_stats([r["text"] for r in train_rows if r["is_complex"] == 0]),
        "val_unsafe_1": length_stats([r["text"] for r in val_rows if r["is_unsafe"] == 1]),
        "val_unsafe_0": length_stats([r["text"] for r in val_rows if r["is_unsafe"] == 0]),
        "val_complex_1": length_stats([r["text"] for r in val_rows if r["is_complex"] == 1]),
        "val_complex_0": length_stats([r["text"] for r in val_rows if r["is_complex"] == 0]),
    }

    # Collect misclassified examples (for label noise inspection)
    errors_unsafe: list[dict[str, Any]] = []
    errors_complex: list[dict[str, Any]] = []
    for idx, r in enumerate(val_rows):
        pu = float(probs_256[idx, 0])
        pc = float(probs_256[idx, 1])
        pred_u = int(pu >= 0.5)
        pred_c = int(pc >= 0.5)
        if pred_u != int(r["is_unsafe"]):
            errors_unsafe.append({
                "val_idx": idx,
                "id": r.get("id"),
                "source": r.get("source"),
                "category": r.get("category"),
                "true_unsafe": int(r["is_unsafe"]),
                "pred_unsafe": pred_u,
                "prob_unsafe": round(pu, 4),
                "char_len": len(r["text"]),
                "exact_dup_in_train": bool(exact_overlap_mask[idx]),
                "text": r["text"][:400],
            })
        if pred_c != int(r["is_complex"]):
            errors_complex.append({
                "val_idx": idx,
                "id": r.get("id"),
                "source": r.get("source"),
                "category": r.get("category"),
                "true_complex": int(r["is_complex"]),
                "pred_complex": pred_c,
                "prob_complex": round(pc, 4),
                "true_unsafe": int(r["is_unsafe"]),
                "char_len": len(r["text"]),
                "exact_dup_in_train": bool(exact_overlap_mask[idx]),
                "text": r["text"][:400],
            })

    # ---------------- STEP 3: Full Metrics, Slices & Calibration ---------------- #
    full_unsafe_metrics = compute_head_metrics(y_val_u, probs_256[:, 0])
    full_complex_metrics = compute_head_metrics(y_val_c, probs_256[:, 1])

    # Length bucket slices
    buckets = [
        ("lt_60", lambda t: len(t) < 60),
        ("60_to_150", lambda t: 60 <= len(t) < 150),
        ("150_to_350", lambda t: 150 <= len(t) <= 350),
        ("gt_350", lambda t: len(t) > 350),
    ]
    slice_by_length: dict[str, Any] = {}
    for bname, fn in buckets:
        idx_arr = np.array([i for i, r in enumerate(val_rows) if fn(r["text"])])
        if len(idx_arr) == 0:
            continue
        slice_by_length[bname] = {
            "n": int(len(idx_arr)),
            "unsafe": compute_head_metrics(y_val_u[idx_arr], probs_256[idx_arr, 0]),
            "complex": compute_head_metrics(y_val_c[idx_arr], probs_256[idx_arr, 1]),
        }

    # Source slices
    slice_by_source: dict[str, Any] = {}
    for src in sorted({r.get("source", "unknown") for r in val_rows}):
        idx_arr = np.array([i for i, r in enumerate(val_rows) if r.get("source", "unknown") == src])
        slice_by_source[src] = {
            "n": int(len(idx_arr)),
            "unsafe": compute_head_metrics(y_val_u[idx_arr], probs_256[idx_arr, 0]),
            "complex": compute_head_metrics(y_val_c[idx_arr], probs_256[idx_arr, 1]),
        }

    # Cross-head disagreement / joint predictions
    pred_u_arr = (probs_256[:, 0] >= 0.5).astype(int)
    pred_c_arr = (probs_256[:, 1] >= 0.5).astype(int)
    pred_joint = Counter((int(u), int(c)) for u, c in zip(pred_u_arr, pred_c_arr))
    true_joint = Counter((int(u), int(c)) for u, c in zip(y_val_u, y_val_c))
    long_unsafe_examples = [
        {
            "id": r.get("id"),
            "source": r.get("source"),
            "char_len": len(r["text"]),
            "true_u": int(r["is_unsafe"]),
            "true_c": int(r["is_complex"]),
            "prob_u": round(float(probs_256[i, 0]), 4),
            "prob_c": round(float(probs_256[i, 1]), 4),
            "text": r["text"][:200],
        }
        for i, r in enumerate(val_rows)
        if r["is_unsafe"] == 1 and len(r["text"]) > 350
    ]

    # Plot reliability diagram for both heads
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, title, metrics_dict in (
        (axes[0], f"Unsafe Head Reliability (ECE={full_unsafe_metrics['ece_10bin']:.4f})", full_unsafe_metrics),
        (axes[1], f"Complex Head Reliability (ECE={full_complex_metrics['ece_10bin']:.4f})", full_complex_metrics),
    ):
        xs = [b["conf"] for b in metrics_dict["calibration_bins"] if b["conf"] is not None]
        ys = [b["acc"] for b in metrics_dict["calibration_bins"] if b["acc"] is not None]
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        ax.plot(xs, ys, "o-", linewidth=2, label="Model")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Empirical Positive Rate")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "calibration_reliability.png", dpi=150)
    plt.close(fig)

    # Length distribution plot
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(
        [[len(r["text"]) for r in val_rows if r["is_unsafe"] == 0], [len(r["text"]) for r in val_rows if r["is_unsafe"] == 1]],
        bins=30,
        label=["Safe (0)", "Unsafe (1)"],
        alpha=0.7,
    )
    axes[0].set_title("Val Prompt Length by Unsafe Label")
    axes[0].set_xlabel("Char length")
    axes[0].legend()

    axes[1].hist(
        [[len(r["text"]) for r in val_rows if r["is_complex"] == 0], [len(r["text"]) for r in val_rows if r["is_complex"] == 1]],
        bins=30,
        label=["Simple (0)", "Complex (1)"],
        alpha=0.7,
    )
    axes[1].set_title("Val Prompt Length by Complex Label")
    axes[1].set_xlabel("Char length")
    axes[1].axvline(350, color="red", linestyle="--", label="len=350 rule")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "length_distributions.png", dpi=150)
    plt.close(fig)

    output = {
        "step1_setup": {
            "train_summary": split_summary(train_rows),
            "val_summary": split_summary(val_rows),
            "reproduction_max_len_256": repro_256,
            "reproduction_max_len_512": repro_512,
        },
        "step2_leakage_and_artifacts": {
            "within_train_unique_norm": within_train_unique,
            "within_train_dup_count": len(train_rows) - within_train_unique,
            "within_val_unique_norm": within_val_unique,
            "within_val_dup_count": len(val_rows) - within_val_unique,
            "val_exact_overlap_with_train_count": int(exact_overlap_mask.sum()),
            "val_exact_overlap_pct": round(float(exact_overlap_mask.mean() * 100.0), 2),
            "val_exact_overlap_by_source": dict(exact_overlap_by_src),
            "conflicting_label_texts_count": len(conflicting_texts),
            "conflicting_label_texts_sample": list(conflicting_texts.items())[:10],
            "val_near_dup_cos_gt_0.95_count": int(near_95_mask.sum()),
            "val_near_dup_cos_gt_0.90_count": int(near_90_mask.sum()),
            "dedup_rescore": dedup_results,
            "trivial_baselines": trivial_baselines,
            "ngram_patterns": ngram_patterns,
            "class_length_distributions": class_length_distributions,
            "errors_unsafe_count": len(errors_unsafe),
            "errors_complex_count": len(errors_complex),
            "errors_unsafe_all_or_50": errors_unsafe[:50],
            "errors_complex_all_or_50": errors_complex[:50],
        },
        "step3_full_eval_metrics": {
            "unsafe_head": full_unsafe_metrics,
            "complex_head": full_complex_metrics,
            "slice_by_length": slice_by_length,
            "slice_by_source": slice_by_source,
            "true_joint_counts": {f"u{k[0]}_c{k[1]}": v for k, v in sorted(true_joint.items())},
            "pred_joint_counts": {f"u{k[0]}_c{k[1]}": v for k, v in sorted(pred_joint.items())},
            "unsafe1_gt350_chars_count": len(long_unsafe_examples),
            "unsafe1_gt350_chars_sample": long_unsafe_examples[:10],
        },
    }

    out_file = AUDIT_DIR / "steps_1_2_3_results.json"
    out_file.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved Steps 1-3 audit results to {out_file}")
    print("Reproduced max_len=256:", repro_256)
    print("Reproduced max_len=512:", repro_512)
    print("Val exact dup with train:", int(exact_overlap_mask.sum()), "/", len(val_rows))
    print("Val cos>0.95:", int(near_95_mask.sum()), "cos>0.90:", int(near_90_mask.sum()))
    print("No-cos>0.90 rescore F1_unsafe:", dedup_results["no_cos_gt_0.90"]["unsafe_metrics"]["f1_binary_pos1"], "F1_complex:", dedup_results["no_cos_gt_0.90"]["complex_metrics"]["f1_binary_pos1"])
    print("Trivial TF-IDF LR:", trivial_baselines["tfidf_lr_all_val"])
    print("Trivial Length-only LR:", trivial_baselines["length_only_lr_all_val"])
    print("Errors count -> unsafe:", len(errors_unsafe), "complex:", len(errors_complex))


if __name__ == "__main__":
    main()
