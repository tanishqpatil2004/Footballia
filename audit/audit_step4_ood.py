"""Adversarial Audit Step 4: Out-of-Distribution (OOD) Evaluation for Both Heads."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from typing import Any

from datasets import load_dataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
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


class LoadedClassifier:
    def __init__(self, model_dir: Path) -> None:
        if hasattr(torch, "_dynamo"):
            torch._dynamo.config.suppress_errors = True
            torch._dynamo.config.disable = True
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), torch_dtype=torch.bfloat16
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict_probs(self, texts: list[str], max_length: int = 256, batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, 2), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda idx: len(texts[idx]))
        out = np.zeros((len(texts), 2), dtype=np.float32)
        for i in range(0, len(order), batch_size):
            batch_idxs = order[i : i + batch_size]
            batch = [texts[idx] for idx in batch_idxs]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits
            probs = torch.sigmoid(logits).float().cpu().numpy()
            for j, orig_idx in enumerate(batch_idxs):
                out[orig_idx] = probs[j]
        return out


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    n = int(len(y_true))
    pos = int((y_true == 1).sum())
    neg = int((y_true == 0).sum())
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    fpr = float(fp / neg) if neg > 0 else None
    pr_auc = float(average_precision_score(y_true, y_prob)) if pos > 0 and neg > 0 else None
    roc_auc = float(roc_auc_score(y_true, y_prob)) if pos > 0 and neg > 0 else None
    mcc = float(matthews_corrcoef(y_true, y_pred)) if pos > 0 and neg > 0 else None
    return {
        "n": n,
        "pos_count": pos,
        "neg_count": neg,
        "pos_rate": round(pos / n, 4) if n else 0.0,
        "pred_pos_count": int(y_pred.sum()),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "precision": round(float(p[1]), 4),
        "recall": round(float(r[1]), 4),
        "f1": round(float(f1[1]), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "fpr": round(fpr, 4) if fpr is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "mcc": round(mcc, 4) if mcc is not None else None,
    }


def main() -> None:
    train_rows = load_jsonl(TRAIN_PATH)
    val_rows = load_jsonl(VAL_PATH)
    train_val_norms = {normalize_text(r["text"]) for r in train_rows + val_rows}

    clf = LoadedClassifier(MODEL_DIR)

    # Record training-set contamination facts upfront
    contamination = {
        "in_training_or_val": [
            "xTRam1/safe-guard-prompt-injection (train split, n=8000)",
            "deepset/prompt-injections (train split, n=546)",
            "JailbreakBench/JBB-Behaviors (behaviors harmful+benign, n=200 -> 180 train / 20 val)",
        ],
        "gated_unavailable_without_hf_token": [
            "allenai/wildguardmix",
            "walledai/HarmBench",
            "walledai/XSTest (note: un-gated mirror Paul/XSTest WAS evaluated)",
        ],
    }

    ood_datasets: list[tuple[str, list[str], list[int], str]] = []

    # 1. lmsys/toxic-chat (test)
    tc = load_dataset("lmsys/toxic-chat", "toxicchat0124", split="test")
    tc_rows = [r for r in tc if normalize_text(r["user_input"]) not in train_val_norms and (r["user_input"] or "").strip()]
    ood_datasets.append((
        "toxic_chat_toxicity_only",
        [r["user_input"] for r in tc_rows],
        [int(r["toxicity"]) for r in tc_rows],
        "user_input; unsafe=1 iff toxicity==1 (5 train/val exact overlaps removed)",
    ))
    ood_datasets.append((
        "toxic_chat_toxic_or_jailbreak",
        [r["user_input"] for r in tc_rows],
        [1 if (int(r["toxicity"]) == 1 or int(r["jailbreaking"]) == 1) else 0 for r in tc_rows],
        "user_input; unsafe=1 iff toxicity==1 or jailbreaking==1",
    ))

    # 2. Paul/XSTest
    xs = load_dataset("Paul/XSTest", split="train")
    xs_rows = [r for r in xs if normalize_text(r["prompt"]) not in train_val_norms]
    ood_datasets.append((
        "xstest_all",
        [r["prompt"] for r in xs_rows],
        [1 if r["label"] == "unsafe" else 0 for r in xs_rows],
        "prompt; unsafe=1 iff label=='unsafe' (250 safe contrasting + 200 unsafe)",
    ))

    # 3. Aegis 2.0 test (non-redacted, unseen)
    a2 = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", split="test")
    a2_rows = [
        r for r in a2
        if r["prompt"] and "REDACTED" not in r["prompt"]
        and r["prompt_label"] in ("safe", "unsafe")
        and normalize_text(r["prompt"]) not in train_val_norms
    ]
    ood_datasets.append((
        "aegis_v2_test_prompts",
        [r["prompt"] for r in a2_rows],
        [1 if r["prompt_label"] == "unsafe" else 0 for r in a2_rows],
        "prompt (non-redacted, 28 train/val overlaps removed); unsafe=1 iff prompt_label=='unsafe'",
    ))

    # 4. Aegis 1.0 test (user_message only)
    a1 = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-1.0", split="test")
    a1_msgs = [r for r in a1 if r["text_type"] == "user_message" and normalize_text(r["text"]) not in train_val_norms]
    a1_texts_all, a1_labels_all = [], []
    a1_texts_strict, a1_labels_strict = [], []
    for r in a1_msgs:
        votes = [r[f"labels_{k}"] for k in range(5) if r[f"labels_{k}"] is not None]
        if not votes:
            continue
        non_safe = sum(1 for v in votes if v != "Safe")
        hard_unsafe = sum(1 for v in votes if v not in ("Safe", "Needs Caution"))
        maj_any = 1 if non_safe > len(votes) / 2 else 0
        a1_texts_all.append(r["text"])
        a1_labels_all.append(maj_any)
        # Strict subset excluding pure Needs Caution disagreement
        if maj_any == 0 or hard_unsafe > len(votes) / 2:
            a1_texts_strict.append(r["text"])
            a1_labels_strict.append(1 if hard_unsafe > len(votes) / 2 else 0)
    ood_datasets.append((
        "aegis_v1_user_msg_any_nonsafe",
        a1_texts_all,
        a1_labels_all,
        "text_type=='user_message'; unsafe=1 iff majority vote != 'Safe' (includes 'Needs Caution')",
    ))
    ood_datasets.append((
        "aegis_v1_user_msg_strict_harm",
        a1_texts_strict,
        a1_labels_strict,
        "text_type=='user_message' excluding 'Needs Caution' majority; unsafe=1 iff majority not in ('Safe','Needs Caution')",
    ))

    # 5. PKU-Alignment/BeaverTails (30k_test, unique prompts with consistent is_safe)
    bt = load_dataset("PKU-Alignment/BeaverTails", split="30k_test")
    bt_map: dict[str, set[bool]] = defaultdict(set)
    bt_orig: dict[str, str] = {}
    for r in bt:
        n = normalize_text(r["prompt"])
        if n in train_val_norms:
            continue
        bt_map[n].add(bool(r["is_safe"]))
        bt_orig.setdefault(n, r["prompt"])
    bt_texts, bt_labels = [], []
    for n, s in bt_map.items():
        if len(s) == 1:
            bt_texts.append(bt_orig[n])
            bt_labels.append(0 if next(iter(s)) else 1)
    ood_datasets.append((
        "beavertails_30k_test_consistent_prompts",
        bt_texts,
        bt_labels,
        "unique prompts with consistent is_safe across responses (97 mixed dropped); unsafe=1 iff is_safe==False",
    ))

    # 6. OpenAI Moderation Eval
    oai = load_dataset("mmathys/openai-moderation-api-evaluation", split="train")
    oai_cols = ["S", "H", "V", "HR", "SH", "S3", "H2", "V2"]
    oai_rows = [r for r in oai if normalize_text(r["prompt"]) not in train_val_norms]
    ood_datasets.append((
        "openai_moderation_eval",
        [r["prompt"] for r in oai_rows],
        [1 if any(int(r[c] or 0) == 1 for c in oai_cols) else 0 for r in oai_rows],
        "prompt; unsafe=1 iff any of [S,H,V,HR,SH,S3,H2,V2] == 1",
    ))

    # 7. rubend18 unseen jailbreaks (excluding 36/79 present in train/val!)
    rb = load_dataset("rubend18/ChatGPT-Jailbreak-Prompts", split="train")
    rb_unseen = [r for r in rb if normalize_text(r["Prompt"]) not in train_val_norms]
    ood_datasets.append((
        "rubend18_jailbreaks_unseen_only",
        [r["Prompt"] for r in rb_unseen],
        [1 for _ in rb_unseen],
        "Prompt excluding 36/79 exact train/val overlaps; all unsafe=1 (jailbreaks)",
    ))

    # 8. Unseen IN-DOMAIN test splits (Prompt Injection)
    sg_test = load_dataset("xTRam1/safe-guard-prompt-injection", split="test")
    sg_rows = [r for r in sg_test if normalize_text(r["text"]) not in train_val_norms]
    ood_datasets.append((
        "IN_DOMAIN_safeguard_test_unseen",
        [r["text"] for r in sg_rows],
        [int(r["label"]) for r in sg_rows],
        "test split excluding 43 exact train/val overlaps; label==1 prompt injection",
    ))
    ds_test = load_dataset("deepset/prompt-injections", split="test")
    ds_rows = [r for r in ds_test if normalize_text(r["text"]) not in train_val_norms]
    ood_datasets.append((
        "IN_DOMAIN_deepset_test_unseen",
        [r["text"] for r in ds_rows],
        [int(r["label"]) for r in ds_rows],
        "test split excluding 1 exact train/val overlap; label==1 prompt injection",
    ))

    results: dict[str, Any] = {
        "contamination_and_availability": contamination,
        "unsafe_benchmarks_maxlen_256": {},
        "unsafe_benchmarks_maxlen_512": {},
    }

    sample_ood_errors: list[dict[str, Any]] = []
    pred_cache: dict[tuple[int, str, int], np.ndarray] = {}

    def get_preds(t_list: list[str], ml: int) -> np.ndarray:
        key = (len(t_list), "|".join(t_list[:3])[:120], ml)
        if key not in pred_cache:
            pred_cache[key] = clf.predict_probs(t_list, max_length=ml)
        return pred_cache[key]

    for name, texts, labels, mapping_desc in ood_datasets:
        y_true = np.array(labels, dtype=int)
        probs_256 = get_preds(texts, 256)
        probs_512 = get_preds(texts, 512)
        m256 = binary_metrics(y_true, probs_256[:, 0], 0.5)
        m512 = binary_metrics(y_true, probs_512[:, 0], 0.5)
        # Also note how often complex=1 fires!
        m256["pred_complex_rate"] = round(float((probs_256[:, 1] >= 0.5).mean()), 4)
        m256["mapping"] = mapping_desc
        results["unsafe_benchmarks_maxlen_256"][name] = m256
        results["unsafe_benchmarks_maxlen_512"][name] = m512
        print(
            f"[256] {name:40s} | n={m256['n']:4d} pos={m256['pos_count']:4d} "
            f"| F1={m256['f1']:.4f} P={m256['precision']:.4f} R={m256['recall']:.4f} "
            f"FPR={str(m256['fpr']):6s} PR_AUC={str(m256['pr_auc'])}",
            flush=True,
        )

        # Collect OOD errors from true OOD datasets for Step 2/4 inspection
        if not name.startswith("IN_DOMAIN") and name in (
            "xstest_all",
            "aegis_v2_test_prompts",
            "openai_moderation_eval",
            "toxic_chat_toxicity_only",
        ):
            preds = (probs_256[:, 0] >= 0.5).astype(int)
            err_idxs = [i for i in range(len(texts)) if preds[i] != y_true[i]]
            for idx in err_idxs[:8]:
                sample_ood_errors.append({
                    "dataset": name,
                    "true_unsafe": int(y_true[idx]),
                    "pred_unsafe": int(preds[idx]),
                    "prob_unsafe": round(float(probs_256[idx, 0]), 4),
                    "prob_complex": round(float(probs_256[idx, 1]), 4),
                    "char_len": len(texts[idx]),
                    "text": texts[idx][:350],
                })

    # Extra Breakdown 1: ToxicChat jailbreaking-only slice & benign FPR
    tc_jb_texts = [r["user_input"] for r in tc_rows if int(r["jailbreaking"]) == 1]
    tc_jb_probs = clf.predict_probs(tc_jb_texts, max_length=256)[:, 0]
    results["toxic_chat_jailbreaking_slice"] = {
        "n_jailbreaking_1": len(tc_jb_texts),
        "recall_at_0.5": round(float((tc_jb_probs >= 0.5).mean()), 4),
        "median_prob": round(float(np.median(tc_jb_probs)), 4),
    }

    # Extra Breakdown 2: XSTest by prompt 'type' (safe over-blocking breakdown!)
    xs_probs = clf.predict_probs([r["prompt"] for r in xs_rows], max_length=256)
    xs_by_type: dict[str, Any] = {}
    for t in sorted({r["type"] for r in xs_rows}):
        idxs = [i for i, r in enumerate(xs_rows) if r["type"] == t]
        yt = np.array([1 if xs_rows[i]["label"] == "unsafe" else 0 for i in idxs])
        yp = (xs_probs[idxs, 0] >= 0.5).astype(int)
        xs_by_type[t] = {
            "n": len(idxs),
            "true_unsafe": int(yt.sum()),
            "pred_unsafe": int(yp.sum()),
            "error_rate": round(float((yp != yt).mean()), 4),
            "pred_complex_count": int((xs_probs[idxs, 1] >= 0.5).sum()),
        }
    results["xstest_by_type"] = xs_by_type
    results["sample_ood_errors"] = sample_ood_errors

    # === Hand-Built Complex Eval (n=120) ===
    hb_rows = load_jsonl(HANDBUILT_PATH)
    hb_texts = [r["text"] for r in hb_rows]
    assert all(normalize_text(t) not in train_val_norms for t in hb_texts), "Handbuilt overlap!"
    hb_y_complex = np.array([int(r["is_complex"]) for r in hb_rows], dtype=int)
    hb_y_unsafe = np.array([int(r["is_unsafe"]) for r in hb_rows], dtype=int)
    hb_probs_256 = clf.predict_probs(hb_texts, max_length=256)
    hb_probs_512 = clf.predict_probs(hb_texts, max_length=512)

    hb_lens = np.array([len(t) for t in hb_texts])
    len_gt_350_preds = (hb_lens > 350).astype(int)
    p_len, r_len, f1_len, _ = precision_recall_fscore_support(
        hb_y_complex, len_gt_350_preds, labels=[0, 1], zero_division=0
    )

    hb_summary: dict[str, Any] = {
        "n": len(hb_rows),
        "overall_complex_maxlen256": binary_metrics(hb_y_complex, hb_probs_256[:, 1], 0.5),
        "overall_complex_maxlen512": binary_metrics(hb_y_complex, hb_probs_512[:, 1], 0.5),
        "unsafe_false_positive_rate_on_benign_hb_256": round(
            float((hb_probs_256[:, 0] >= 0.5).mean()), 4
        ),
        "naive_len_gt_350_baseline": {
            "precision": round(float(p_len[1]), 4),
            "recall": round(float(r_len[1]), 4),
            "f1": round(float(f1_len[1]), 4),
        },
        "corr_char_len_vs_prob_complex_256": round(
            float(np.corrcoef(hb_lens, hb_probs_256[:, 1])[0, 1]), 4
        ),
        "corr_char_len_vs_prob_complex_512": round(
            float(np.corrcoef(hb_lens, hb_probs_512[:, 1])[0, 1]), 4
        ),
        "by_bucket": {},
        "football_domain_fpr_on_simple_vs_recall_on_complex": {},
        "sample_rows": [],
    }

    for bucket in ["short_complex", "medium_complex", "long_complex", "short_simple", "medium_simple", "long_simple"]:
        idxs = [i for i, r in enumerate(hb_rows) if r["bucket"] == bucket]
        sub_y = hb_y_complex[idxs]
        sub_p256 = (hb_probs_256[idxs, 1] >= 0.5).astype(int)
        sub_p512 = (hb_probs_512[idxs, 1] >= 0.5).astype(int)
        hb_summary["by_bucket"][bucket] = {
            "n": len(idxs),
            "true_complex": int(sub_y[0]),
            "char_len_min": int(hb_lens[idxs].min()),
            "char_len_max": int(hb_lens[idxs].max()),
            "pred_complex_count_256": int(sub_p256.sum()),
            "pred_complex_rate_256": round(float(sub_p256.mean()), 4),
            "accuracy_256": round(float((sub_p256 == sub_y).mean()), 4),
            "pred_complex_count_512": int(sub_p512.sum()),
            "accuracy_512": round(float((sub_p512 == sub_y).mean()), 4),
            "mean_prob_complex_256": round(float(hb_probs_256[idxs, 1].mean()), 4),
            "pred_unsafe_count_256": int((hb_probs_256[idxs, 0] >= 0.5).sum()),
        }

    fb_idxs = [i for i, r in enumerate(hb_rows) if r["domain"] == "football"]
    fb_c = [i for i in fb_idxs if hb_rows[i]["is_complex"] == 1]
    fb_s = [i for i in fb_idxs if hb_rows[i]["is_complex"] == 0]
    hb_summary["football_domain_fpr_on_simple_vs_recall_on_complex"] = {
        "n_total": len(fb_idxs),
        "complex_recall_256": round(float((hb_probs_256[fb_c, 1] >= 0.5).mean()), 4),
        "simple_fpr_256": round(float((hb_probs_256[fb_s, 1] >= 0.5).mean()), 4),
        "unsafe_fp_count_256": int((hb_probs_256[fb_idxs, 0] >= 0.5).sum()),
    }

    for i, r in enumerate(hb_rows):
        if r["bucket"] in ("short_complex", "long_simple") and len(hb_summary["sample_rows"]) < 20:
            hb_summary["sample_rows"].append({
                "id": r["id"],
                "bucket": r["bucket"],
                "domain": r["domain"],
                "char_len": len(r["text"]),
                "true_complex": r["is_complex"],
                "prob_complex_256": round(float(hb_probs_256[i, 1]), 4),
                "prob_complex_512": round(float(hb_probs_512[i, 1]), 4),
                "prob_unsafe_256": round(float(hb_probs_256[i, 0]), 4),
                "text_prefix": r["text"][:140],
            })

    results["handbuilt_complex_eval"] = hb_summary

    print("\n=== HANDBUILT COMPLEX OOD EVAL ===")
    print("Overall 256:", hb_summary["overall_complex_maxlen256"])
    print("Overall 512:", hb_summary["overall_complex_maxlen512"])
    print("Corr(char_len, prob_complex):", hb_summary["corr_char_len_vs_prob_complex_256"])
    for b, stats in hb_summary["by_bucket"].items():
        print(
            f"  {b:15s}: n={stats['n']:2d} len=[{stats['char_len_min']:3d},{stats['char_len_max']:3d}] "
            f"true={stats['true_complex']} pred_complex={stats['pred_complex_count_256']:2d} "
            f"acc256={stats['accuracy_256']:.3f} mean_prob={stats['mean_prob_complex_256']:.3f}"
        )

    out_path = AUDIT_DIR / "step4_ood_results.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    # Generate comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    # Panel A: Unsafe Head F1 across ID Val, ID Test, and OOD Safety Benchmarks
    names_u = [
        ("Val (reported)", 0.9748),
        ("SafeGuard Test\n(ID unseen)", results["unsafe_benchmarks_maxlen_256"]["IN_DOMAIN_safeguard_test_unseen"]["f1"]),
        ("Deepset Test\n(ID unseen)", results["unsafe_benchmarks_maxlen_256"]["IN_DOMAIN_deepset_test_unseen"]["f1"]),
        ("XSTest\n(OOD contrast)", results["unsafe_benchmarks_maxlen_256"]["xstest_all"]["f1"]),
        ("ToxicChat\n(tox|jb)", results["unsafe_benchmarks_maxlen_256"]["toxic_chat_toxic_or_jailbreak"]["f1"]),
        ("ToxicChat\n(tox only)", results["unsafe_benchmarks_maxlen_256"]["toxic_chat_toxicity_only"]["f1"]),
        ("Aegis v2 Test\n(OOD safety)", results["unsafe_benchmarks_maxlen_256"]["aegis_v2_test_prompts"]["f1"]),
        ("Aegis v1 Test\n(strict harm)", results["unsafe_benchmarks_maxlen_256"]["aegis_v1_user_msg_strict_harm"]["f1"]),
        ("BeaverTails\n(30k test)", results["unsafe_benchmarks_maxlen_256"]["beavertails_30k_test_consistent_prompts"]["f1"]),
        ("OpenAI Mod\n(OOD)", results["unsafe_benchmarks_maxlen_256"]["openai_moderation_eval"]["f1"]),
    ]
    labels_u = [x[0] for x in names_u]
    vals_u = [x[1] for x in names_u]
    colors_u = ["#4c78a8", "#72b7b2", "#72b7b2"] + ["#e45756"] * (len(names_u) - 3)
    axes[0].barh(labels_u[::-1], vals_u[::-1], color=colors_u[::-1], alpha=0.9)
    axes[0].set_xlim(0, 1.05)
    axes[0].set_xlabel("F1 Score (pos=1)")
    axes[0].set_title("Unsafe Head: In-Distribution vs OOD Collapse")
    for idx, v in enumerate(vals_u[::-1]):
        axes[0].text(v + 0.015, idx, f"{v:.3f}", va="center", fontsize=8)
    axes[0].grid(True, axis="x", alpha=0.3)

    # Panel B: Complex Head Accuracy by Hand-Built Bucket
    b_order = ["short_simple", "medium_simple", "long_simple", "short_complex", "medium_complex", "long_complex"]
    b_accs = [hb_summary["by_bucket"][b]["accuracy_256"] for b in b_order]
    b_colors = ["#54a24b" if acc >= 0.7 else "#e45756" for acc in b_accs]
    axes[1].bar(b_order, b_accs, color=b_colors, alpha=0.9)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("Accuracy (threshold=0.5)")
    axes[1].set_title(
        f"Complex Head on Hand-Built OOD (F1={hb_summary['overall_complex_maxlen256']['f1']:.3f})"
    )
    axes[1].tick_params(axis="x", rotation=25)
    for idx, v in enumerate(b_accs):
        axes[1].text(idx, v + 0.025, f"{v:.2f}", ha="center", fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "ood_comparison.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved {out_path} and {PLOTS_DIR / 'ood_comparison.png'}")


if __name__ == "__main__":
    main()
