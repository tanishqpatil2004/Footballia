# 01 — Architecture & 4-Week Execution Roadmap

## 1. Why This Project Maximizes Resume Impact
Your resume positions you around **LLM inference optimization, fine-tuning, RAG, and guardrails**. Right now:
- `vllm-forge` proves **deployment & inference benchmarking**.
- `harry-potter-rag` proves **hybrid RAG & LangGraph orchestration**.
- `Depression_Sentiment_Analysis` proves **ML evaluation & publication rigor**.

**AegisRoute** bridges the remaining public portfolio gaps in one cohesive system:
1. **Fine-Tuning & Alignment** (`Unsloth LoRA + DPO` and `ModernBERT` multi-task training).
2. **Production Guardrails** (cascaded regex + Qdrant semantic cache + fine-tuned classifier + streaming output checks).
3. **Adaptive Cost/Latency Routing** (routing easy queries to small vLLM models, hard queries to larger models, evaluated on `RouterBench`).
4. **Systems & Load Benchmarking** (Locust 200-user concurrency tests reporting P50/P95/P99 added gateway overhead).

---

## 2. System Design & Latency Budget

Target added proxy latency on safe requests: **<= 20 ms P95** (when Tier 1 + Tier 2 + ModernBERT Tier 3 run locally/in-process).

| Stage | Mechanism | Target Latency | Action |
|---|---|---:|---|
| **Tier 1** | Compiled Regex + PII Scanner | `< 0.5 ms` | Immediate block / PII redaction before touching embeddings |
| **Tier 2** | `bge-small-en-v1.5` + Qdrant ANN | `~ 5 ms` | Cosine >= `0.82` against adversarial attack bank $\rightarrow$ block |
| **Tier 3** | Fine-tuned `ModernBERT-base` OR `Qwen3-1.7B` | `~ 8–20 ms` | Outputs `(p_unsafe, p_complex, category)` in one forward pass |
| **Router** | Policy + Cost-aware selector | `< 0.2 ms` | Selects `fast` (3B/4B) vs `reasoning` (14B/32B) backend |
| **Upstream** | Async `httpx` streaming to vLLM/SGLang | Model-bound | Streams SSE chunks with rolling window output guard |

---

## 3. Single-Laptop 8 GB VRAM Budget (NVIDIA RTX 4060 Laptop GPU)

Under Windows 11, desktop/browser processes typically occupy ~1.5–1.8 GB VRAM, leaving **~6.2–6.5 GB usable VRAM** out of 8,188 MiB. Everything in this repo is sized to fit inside that envelope without OOMs:

### A. Inference / Serving VRAM Allocation (Simultaneous Dual-Tier Stack)

| Component | Model / Runtime | Device | Est. Memory Footprint |
|---|---|---|---:|
| **Tier 2 Embedder** | `BAAI/bge-small-en-v1.5` (33M) | `cpu` | `0.0 GB VRAM` (~130 MB RAM) |
| **Tier 3 Classifier** | `unsloth/ModernBERT-base` (149M) | `cpu` (or `cuda`) | `0.0 GB VRAM` (~0.35 GB if `cuda`) |
| **Fast Tier LLM** | `Qwen/Qwen3-0.6B` (FP16 / Q4) | `cuda` (port `8000`) | `~1.2 – 1.6 GB VRAM` |
| **Reasoning Tier LLM** | `Qwen/Qwen3-4B-AWQ` (4-bit AWQ) | `cuda` (port `8001`) | `~3.2 – 4.0 GB VRAM` |
| **Total GPU Peak** | **Full dual-tier + guardrails** | **RTX 4060 (8 GB)** | **~4.8 – 5.6 GB VRAM** |

### B. Training VRAM Budget (Run Before Starting Serving Servers)
- **`unsloth/ModernBERT-base`** (`batch_size=8`, `grad_accum=2`, `max_length=512`, `gradient_checkpointing=True`): **~2.2–2.8 GB VRAM**.
- **`unsloth/Qwen3-1.7B-unsloth-bnb-4bit`** (`batch_size=1`, `grad_accum=16`, `max_seq_length=512`, 4-bit QLoRA + `adamw_8bit`): **~3.8–4.5 GB VRAM**.

### C. Local Serving Options on Windows
1. **Recommended for real `vLLM` (WSL2 Ubuntu):** Run `bash scripts/launch_vllm_wsl_8gb.sh` inside WSL2 (`vllm` requires Linux/WSL2) to serve `Qwen/Qwen3-0.6B` (`--gpu-memory-utilization 0.20`) and `Qwen/Qwen3-4B-AWQ` (`--gpu-memory-utilization 0.50`) simultaneously.
2. **Easiest Native Windows Alternative (Ollama):** Install Ollama on Windows, pull `qwen3:0.6b` and `qwen3:4b`, set `OLLAMA_MAX_LOADED_MODELS=2`, and uncomment the Ollama URLs in `.env`. Both expose OpenAI-compatible `/v1/chat/completions` on `http://localhost:11434/v1`.

---

## 4. 4-Week Execution Roadmap

### Week 1 — Data & Tier 1/2/3 Baseline
- [ ] Run `training/prepare_datasets.py` to unify `allenai/wildguardmix`, `JailbreakBench/JBB-Behaviors`, and `withmartian/routerbench`.
- [ ] Seed Qdrant (`scripts/seed_qdrant.py`) with adversarial prompt embeddings.
- [ ] Verify Tier 1 + Tier 2 baseline metrics using `evals/run_guardrail_eval.py`.

### Week 2 — Fine-Tuning (ModernBERT + Unsloth Qwen3-1.7B)
- [ ] Train ultra-fast dual-head `ModernBERT-base` (`training/train_modernbert_classifier.py`) for `(safety, complexity)` joint prediction.
- [ ] Train `Qwen3-1.7B` with Unsloth LoRA + DPO (`training/train_guardrail_unsloth.py`) and compare F1 / FPR / latency against ModernBERT and zero-shot Llama-Guard/ShieldGemma baselines.
- [ ] Pick the Pareto-best Tier 3 model for production serving.

### Week 3 — Gateway, Streaming Output Guard & RouterBench Pareto
- [ ] Start local dual-tier serving (`scripts/launch_vllm_wsl_8gb.sh` in WSL2 or Ollama `qwen3:0.6b` + `qwen3:4b` on Windows) and connect `src/aegis_route/server.py`.
- [ ] Run `evals/run_router_eval.py` to tune `complex_score_threshold` and plot **Accuracy Retained vs. Cost Reduction (%)**.

### Week 4 — Load Testing, Docker & Polish
- [ ] Run `loadtest/locustfile.py` at `50 -> 100 -> 200` concurrent users.
- [ ] Capture P50/P95/P99 gateway overhead, RPS, and Prometheus/Grafana screenshots.
- [ ] Publish clean repo with reproducible tables, architecture diagram, and update your resume to replace ISL.
