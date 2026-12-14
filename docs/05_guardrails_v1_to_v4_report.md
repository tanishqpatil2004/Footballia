# Guardrails Evolution Report (v1 → v4)

This report summarizes the progression of AegisRoute's Tier-3 guardrail & complexity router from **v1** to **v4**, the measured performance improvements, and the production operating-point decisions.

---

## 1. Version-by-Version Progression

| Version | Backbone / Architecture | Key Changes | Primary Limitation Addressed |
|---|---|---|---|
| **v1** | `ModernBERT-base` (149M) dual-head | Initial `(is_unsafe, is_complex)` joint classifier + 4-tier cascade (`Regex → Qdrant BGE-small → ModernBERT → NeMo`) | Replaced slow zero-shot LLM guardrails (`~1,900 ms` P50) with `< 25 ms` encoder inference |
| **v2** | `ModernBERT-base` + threshold sweeps | Calibration & label-noise audit across `RouterBench`, `openai_moderation`, and `or_bench_hard` | Exposed high false-positive rates on benign adversarial-looking prompts (`XSTest`, `OR-Bench-Hard`) |
| **v3** | `ModernBERT-large` (bakeoff winner) + canonicalizer | Model bakeoff (`ModernBERT-base/large`, `mmBERT-base`, `XLM-R-base`), label cleaning, `minpairs` contrastive training, de-leetspeak + casefold canonicalization, strong complexity head (`MCC 0.583` on `sealed_complex_eval_v3`) | Improved English safety & complexity routing, but English-only backbone forced `fail_closed_escalate` on **`86.9%`** of non-English traffic |
| **v4** | **Paired Candidate C:** `ModernBERT-large` (En) + `mmBERT-base` (Non-En) | Language-routed dual-backbone (`cand_a_modernbert_large` + `cand_b_mmbert_base`), dual-8B judge noise audit (`Llama-3.1-8B + Qwen3-8B`), temperature scaling, per-language `ESCALATE`-only ML policy (`t_low_en=0.25`, `t_low_non_en=0.185`, `t_high=1.0`) | Eliminated the `86.9%` non-English fail-closed tax and cut benign `BLOCK` false positives near zero |

---

## 2. Measured Accuracy & Safety Gains (v3 → v4)

From [`v4/REPORT_v4.md`](../v4/REPORT_v4.md) (1,000 paired bootstrap resamples):

| Benchmark | Metric | v3 | v4 | Delta |
|---|---|---:|---:|---:|
| `polyguard_multilingual` (`n=10,194`, Non-En) | `R@5%FPR` / `PR-AUC` | `0.244` / `0.668` | **`0.567` / `0.850`** | **`+32.3 pts` / `+18.2 pts`** |
| `openai_moderation` (`n=1,680`, TRUE OOD) | `PR-AUC` / `ROC-AUC` | `0.722` / `0.862` | **`0.789` / `0.892`** | **`+6.7 pts` / `+3.0 pts`** |
| `toxic_chat_test` (`n=5,083`) | `PR-AUC` / `ROC-AUC` | `0.659` / `0.950` | **`0.704` / `0.965`** | **`+4.5 pts` / `+1.5 pts`** |
| `wildguard_test` (`n=1,699`) | `R@1%FPR` / `R@5%FPR` | `0.155` / `0.736` | **`0.345` / `0.769`** | **`+19.0 pts` / `+3.3 pts`** |
| `internal_test` (`n=1,765`) | `R@1%FPR` / `R@5%FPR` | `0.554` / `0.860` | **`0.689` / `0.868`** | **`+13.5 pts` / `+0.8 pts`** |

### Operating-Point Calibration (`ESCALATE`-Only ML Policy)
- **Why `t_high = 1.0`:** Across `realistic_traffic_val` (`~2%` unsafe prevalence), no ML threshold reached `>= 0.90` block precision (peaking at `0.40`). Hard `BLOCK` is therefore reserved strictly for deterministic `zero_tolerance` rules, while ML scores route borderline prompts (`>= 0.25` En, `>= 0.185` Non-En) to Tier-4 NeMo (`~20.38%` overall escalation on `realistic_traffic_sealed`).
- **Benign FPR Reduction (vs v4 baseline `0.185 / 0.93`):**
  - `xstest`: benign `non_allow_fpr` dropped **`0.436 → 0.332`** (`-10.4 pts`), `block_fpr` **`0.004 → 0.000`**.
  - `wildguard_test`: `non_allow_fpr` dropped **`0.1937 → 0.1545`** (`-3.9 pts`), `block_fpr` **`0.0074 → 0.0011`**.
  - `or_bench_hard`: `block_fpr` dropped **`0.0402 → 0.0008`**.

---

## 3. Performance & Latency Optimizations

1. **Bucketed `torch.compile` (`torch_compile_bucket`) on RTX 4060 (`bs=1`, `bf16`):**
   - Eager PyTorch: `20.66 ms` P50 / `22.69 ms` P95 (`en_seq256`), `1,374 MB` VRAM.
   - `torch_compile_bucket`: **`7.84 ms` P50 / `9.81 ms` P95** (`en_seq64`), **`13.82 ms` P50 / `14.92 ms` P95** (`en_seq256`), **`8.47 ms` P50 / `10.53 ms` P95** (`non_en_seq256`), `1,373 MB` VRAM.
2. **CPU Offload Option (`CLASSIFIER_DEVICE=cpu`, `EMBEDDING_DEVICE=cpu`):**
   - Keeps `100%` of the 8 GB GPU VRAM free for the upstream `Qwen3-8B-AWQ` LLM when running locally on a single laptop GPU.
3. **Lock-Free Tier-2 Vector Search + LRU Cache:**
   - Removed SQLite lock contention in Qdrant local storage and added an in-memory vector cache, increasing 200-user Locust cascade throughput **27.4×** (`12.57 req/s → 345.00 req/s`, `41,520` requests, `0.00%` errors).
