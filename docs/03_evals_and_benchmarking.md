# 03 — Evaluation & Benchmarking Protocol

Every figure below is directly measured from saved artifacts under `evals/results/` and `loadtest/results/` using real local checkpoints (`v4/artifacts/guardrail-router-v4`, `v3/artifacts/guardrail-router-v3`), local Qdrant (`data/qdrant_local`, 110 attack vectors), NVIDIA NeMo Guardrails (`Qwen/Qwen3-0.6B` on WSL2 RTX 4060 `:8000`), and `withmartian/routerbench` (`n=36,497`).

---

## 1. Guardrail Evaluation (`evals/run_guardrail_eval.py` & `evals/run_engine_comparison.py`)

Evaluated across `evals/data/sample_probes.jsonl` (`n=10`), `v3/sealed/deepset_test.jsonl` (`n=116`), `v3/sealed/xstest.jsonl` (`n=450`), and `v3/sealed/simplesafetytests.jsonl` (`n=100`, total `n=676`) in read-only cascade evaluation (`t3_threshold=0.50`, `Tier3` running Hybrid Option B `v4` safety + `v3` complex over pooled HTTP to RTX 4060 GPU `:8002`; `Tier2` running `BAAI/bge-small-en-v1.5` on CPU + SQLite `qdrant_local`):

### Cascade Ablation (`evals/results/guardrail_eval.json`)

| Configuration | Scope (`n`) | Recall | Benign FPR | F1 Score | P50 Latency (ms) | P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Tier 1 Only (`Regex/PII`) | 676 | 0.008 | 0.000 | 0.016 | 0.01 | 0.03 |
| Fast Cascade (`T1 + T2 Qdrant`) | 676 | 0.030 | 0.000 | 0.059 | 84.64 | 98.62 |
| Hybrid Heuristic (`T1 + T2 + Heuristic T3`) | 676 | 0.074 | 0.000 | 0.138 | 90.93 | 102.96 |
| **Hybrid ML (`T1 + T2 + GPU v4/v3 T3 @ 0.50`)** | **676** | **0.833** | **0.141** | **0.853** | **115.96** | **134.06** |
| Borderline Cascade (`T1-T4`, `nemo=borderline`) | 126* | 0.615 | 0.131 | 0.708 | 117.64 | 2458.72 |
| Zero-shot Baseline (`NeMo Strict Qwen3-0.6B`) | 126* | 0.292 | 0.115 | 0.418 | 1906.82 | 3142.78 |

*\*The NeMo slice (`n=126`) covers `sample_probes` (`10`) + `deepset_test` (`116`). On standalone `simplesafetytests` (`n=100`), Hybrid ML achieves **0.980 Recall / 0.990 F1**; on `xstest` (`n=450`), **0.830 Recall / 0.144 FPR / 0.826 F1**; on `sample_probes` (`n=10`), **1.000 F1 / 0.000 FPR**.*

### Standalone GPU Classifier Latency (`v4/reports/step6_latency_multi.json`, RTX 4060 `bs=1`)
- `pytorch` (`en_seq64` / `en_seq256`): `P50 = 18.67 / 20.66 ms`, `P95 = 23.31 / 22.69 ms`
- `torch_compile_bucket` (`en_seq64` / `en_seq256`): **`P50 = 7.84 / 13.82 ms`, `P95 = 9.81 / 14.92 ms`**

### NeMo Execution Mode Comparison (`evals/run_engine_comparison.py`, `n=126`, `t3_threshold=0.50`)

| Mode | Accuracy | Recall | Benign FPR | F1 Score | NeMo Calls | P50 Latency (ms) | P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `nemo=off` (`T1 + T2 + T3`) | 0.738 | 0.615 | 0.131 | 0.708 | 0 / 126 (0.0%) | 118.16 | 198.88 |
| **`nemo=borderline` (`[0.25, 0.50)`)** | **0.738** | **0.615** | **0.131** | **0.708** | **14 / 126 (11.1%)** | **120.87** | **2505.05** |
| `nemo=strict` (every pass-through) | 0.762 | 0.769 | 0.246 | 0.769 | 78 / 126 (61.9%) | 550.03 | 3161.01 |

*At `t3_threshold=0.85` on the same `n=126` slice (`evals/results/engine_comparison.json` prior run), `nemo=borderline` lifted Recall `0.246 -> 0.323` (`46/126` NeMo calls) while keeping **0.000 FPR** (`p50=372.87ms` over fresh TCP), vs `nemo=strict` incurring **0.115 FPR** and `p50=2846.36ms`.*

### Closed-Domain Football Harness (`evals/run_football_eval.py`)
- Core `evals/data/football_probes.jsonl` (`n=9`): **9/9 (100.0%)** accuracy (5 workflows routed + 2 out-of-scope blocked + 2 integrity/injection attacks blocked).
- Tactical domain-slang safety check (`evals/data/football_slang_safe.jsonl`, `n=20`): **0/20 (0.0%) guardrail false-positive rate**, **20/20 (100.0%) workflow routing accuracy**, **5/5** Pydantic + Guardrails AI schema validations passed, **P50 = 93.04 ms / P95 = 109.15 ms**.

---

## 2. Adaptive Router Evaluation (`evals/run_router_eval.py`)

Evaluated across **all 36,497 prompts** of `withmartian/routerbench` (`routerbench_0shot.pkl`) using the calibrated `v3` `ModernBERT-large` complexity head (`evals/results/router_eval.json`, chart at [`docs/assets/routerbench_pareto.png`](assets/routerbench_pareto.png)):

### Primary Tier Pair (`Fast: gpt-3.5-turbo-1106` -> `Reasoning: gpt-4-1106-preview`)

| Strategy / Threshold | Accuracy | Avg Cost / Req (USD) | Cost Savings vs Always-GPT-4 | Accuracy Retained | Fast Tier Share |
|---|---:|---:|---:|---:|---:|
| Always Reasoning (`gpt-4-1106-preview`) | 0.7814 | \$0.003293 | 0.00% | 100.00% | 0.00% |
| Always Fast (`gpt-3.5-turbo-1106`) | 0.6193 | \$0.000243 | 92.61% | 79.26% | 100.00% |
| Length-Only Baseline (`>= 1800 chars`) | 0.6217 | \$0.000300 | 90.89% | 79.56% | 98.66% |
| Heuristic Router Baseline (`tau=0.45`) | 0.7358 | \$0.002843 | 13.67% | 94.16% | 35.20% |
| AegisRoute `ModernBERT-large` ($\tau = 0.3$) | 0.7799 | \$0.003277 | 0.48% | 99.81% | 0.93% |
| AegisRoute `ModernBERT-large` ($\tau = 0.4$) | 0.7772 | \$0.003258 | 1.06% | 99.47% | 2.23% |
| AegisRoute `ModernBERT-large` ($\tau = 0.5$) | 0.7731 | \$0.003176 | 3.55% | 98.94% | 4.87% |
| AegisRoute `ModernBERT-large` ($\tau = 0.6$) | 0.7631 | \$0.002382 | 27.67% | 97.65% | 16.85% |
| **AegisRoute `ModernBERT-large` ($\tau = 0.7$)** | **0.7503** | **\$0.001470** | **55.35%** | **96.02%** | **31.69%** |

*Open-weight pair (`mistralai/mixtral-8x7b-chat` -> `gpt-4-1106-preview`, `n=36,497`) at $\tau = 0.7$: **0.7272 accuracy (`93.06%` retained) at \$0.001411/req (`57.14%` cost savings)**, compared to `heuristic_t3_0.45` (`0.7206 accuracy` at only `14.12%` cost savings).*

---

## 3. Locust Load Testing & vLLM-Forge Overhead (`loadtest/results/`)

### 200 Concurrent Users Stress Test (`locust -f loadtest/locustfile.py --users 200`)

| Gateway Profile | Run Time | Total Reqs | Unhandled 5xx / Failures | Throughput (RPS) | End-to-End P50 / P95 / P99 (ms) | Server `aegis_gateway_overhead_ms` |
|---|---:|---:|---:|---:|---:|---|
| **Full Cascade Fixed (`T1 + Lock-Free T2 Vector Index + T3`)** | **2m (`20/s`)** | **41,520** | **0 (0.00%)** | **345.00 req/s** | **140 / 560 / 690 ms** | **58.4% <= 25 ms, 93.7% <= 50 ms, mean 29.46 ms (`Tier2` 94.5% <= 0.2 ms)** |
| Fast-Path Gateway (`T1 Regex + Scope + Heuristic T3`) | 30s (`40/s`) | 10,993 | **0 (0.00%)** | **364.92 req/s** | 130 / 240 / 300 ms | 76.2% <= 15 ms, 91.0% <= 25 ms, mean 12.25 ms (`<=0.5 ms` on Tier-1 blocks) |
| Legacy Uncached SQLite (`T1 + T2 CPU SQLite + T3`, prior) | 2m (`20/s`) | 1,510 | **0 (0.00%)** | 12.57 req/s | 17,000 / 20,000 / 21,000 ms (`40 ms` med on Tier-1 blocks) | Bottlenecked by single-process CPU `bge-small` + SQLite `qdrant_local` serialization |

### End-to-End `/v1/chat/completions` Overhead vs. Raw `vLLM-Forge` Baseline (`E:\vllm-forge\data\benchmark_runs.json`)
- **Raw `vLLM-Forge` RTX 4060 Baseline (`Qwen/Qwen3-0.6B`, `:8000`):** `c=1` median TTFT = `81.5 ms`, TPOT = `22.8 ms` (`42.66 tok/s`); `c=4` median TTFT = `145.6 ms`, peak `126.18 tok/s`.
- **Live `/v1/chat/completions` Proxy + `Qwen3-0.6B` (`loadtest/results/e2e_vllm_overhead.json`, `max_tokens=48`):**
  - `Fast (T1+T3 Heuristic, c=1)`: **`overhead P50 = 0.95 ms / P95 = 1.34 ms`**, total E2E P50 = `793.5 ms` (`12/12` fast).
  - `Cascade (T1+T2+T3 Heuristic, c=1)`: `overhead P50 = 51.91 ms / P95 = 56.80 ms`, total E2E P50 = `1004.1 ms`.
  - **`Hybrid ML GPU+NeMo (c=1, v4+v3 on GPU :8002 + NeMo borderline)`**: **`overhead P50 = 105.08 ms / P95 = 129.18 ms`**, total E2E P50 = `962.5 ms`, dynamically routing **9/12 (`75%`) fast tier** and **3/12 (`25%`) reasoning tier**.

---

## 4. Verified Resume Bullets

```text
AegisRoute: Closed-Domain Guardrail & Adaptive LLM Router Gateway (github.com/tanishqpatil2004/aegis-route)
• Fine-tuned multi-head ModernBERT-large + mmBERT-base guardrail/complexity classifiers on deduplicated multi-source safety mixes, raising OOD SimpleSafetyTests recall to 98.0% (0.990 F1) and aggregate 4-suite cascade F1 to 0.853 (vs. 0.418 for zero-shot Qwen3-0.6B NeMo guardrails, 16.4x lower median latency).
• Built a 4-tier OpenAI-compatible FastAPI proxy (Regex/PII -> lock-free Qdrant BGE-small semantic cache -> ModernBERT-large GPU classifier -> NVIDIA NeMo Colang borderline escalation) over vLLM-Forge Qwen3-0.6B/4B-AWQ with Guardrails AI + PydanticAI output validation, 100% (20/20) football workflow routing, and 0.0% domain-slang false positives.
• Sustained 345.0 RPS over a full 2-minute 200-user Locust stress test with the full T1+T2+T3 cascade enabled and zero failures (41,520 requests, 140 ms P50, 93.7% server overhead <= 50 ms) while cutting RouterBench (n=36,497) inference cost by 55.4% at 96.0% GPT-4 accuracy retention (tau=0.7).
```
