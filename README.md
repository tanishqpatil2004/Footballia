# Footballia — Closed-Domain Football Workflow Orchestrator & Guardrailed Gateway

**Footballia** is an **Orchestrator-Worker Football Workflow Harness** (`POST /v1/workflows/run`) and **OpenAI-compatible Guardrail & Adaptive Routing Gateway** (`POST /v1/chat/completions`, `POST /v1/evaluate`) built on top of `vLLM Forge` (`E:\vllm-forge`)—combining **strict closed-domain scope guardrails**, **4-tier safety cascades (`Regex -> Qdrant -> ModernBERT-large/mmBERT-base -> NVIDIA NeMo Colang`)**, **parallel live web-search workers**, **Pydantic v2 + Guardrails AI schema enforcement**, and **Prometheus observability**, sized to run locally on an **8 GB VRAM RTX 4060**.

---

## The 5 Allowed Workflows (Strict Harness)

Footballia is **not** a generic open-ended chatbot. Only these 5 workflows are permitted:
1. **`predict_winner`** — Match winner prediction + win probabilities from live form, injuries & H2H xG.
2. **`predict_scoreboard`** — Exact scoreline + expected goals (`xG`) & likely goalscorers.
3. **`predict_player_replacement`** — Replacement scouting considering **recoveries/90, dribbles, progressive carries, off-the-ball movement & playstyle fit**.
4. **`suggest_signing`** — Squad gap analysis + live transfer signing targets.
5. **`suggest_lineup`** — Optimal Starting XI + formation + tactical plan tailored to a specific opponent.

Anything outside these 5 workflows—such as **"Who is the GOAT of football?"** or **"How do I deposit money in a bank?"**—is **blocked at the gateway** (`400 workflow_scope_violation`) by the scope + NeMo guardrails.

---

## Architecture

```mermaid
flowchart LR
    C["User Request"] --> SC["Scope & 4-Tier Guardrails\n(Scope Gate -> Regex -> Qdrant -> ModernBERT -> NeMo Colang)"]
    SC -->|"GOAT / Banking / Injection / Betting"| B["400 Blocked"]
    SC -->|"Valid Workflow (1 of 5)"| RT["Adaptive Router\n(Qwen3-8B-AWQ via vLLM / OpenAI-Compatible API)"]
    RT --> ORC["WorkflowOrchestrator\n(Spawns Parallel Async Workers)"]
    ORC --> W1["Worker 1: Live Form & Stats (ddgs)"]
    ORC --> W2["Worker 2: Injury & Team News (ddgs)"]
    ORC --> W3["Worker 3: Tactics / Scouting Dossier (ddgs)"]
    W1 & W2 & W3 --> SAN["SSRF & Indirect Injection Sanitizer"]
    SAN --> FT["Fine-Tuned Local Football Model\n(Unsloth QLoRA Ball Knowledge + Multi-Turn Tools)"]
    FT --> GAI["Pydantic v2 Workflow Schema + Guardrails AI"]
    GAI --> C
```

---

## Measured Benchmarks (Phases 4 & 5)

All metrics below are directly measured in [`evals/results/`](evals/results/) and [`loadtest/results/`](loadtest/results/). Detailed ablations live in [`docs/03_evals_and_benchmarking.md`](docs/03_evals_and_benchmarking.md).

### 1. Multi-Tier Guardrail Cascade (`n=676` across `sample_probes`, `deepset_test`, `xstest`, `simplesafetytests`)

| Configuration | Recall | Benign FPR | F1 Score | P50 (ms) | P95 (ms) |
|---|---:|---:|---:|---:|---:|
| Tier 1 Only (`Regex/PII`) | 0.008 | 0.000 | 0.016 | 0.01 | 0.03 |
| Fast Cascade (`T1 + T2 Qdrant`) | 0.030 | 0.000 | 0.059 | 84.64 | 98.62 |
| Hybrid Heuristic (`T1 + T2 + Heuristic T3`) | 0.074 | 0.000 | 0.138 | 90.93 | 102.96 |
| **Hybrid ML (`T1 + T2 + GPU v4/v3 T3 @ 0.50`)** | **0.833** | **0.141** | **0.853** | **115.96** | **134.06** |
| Borderline Cascade (`T1-T4`, `n=126` slice) | 0.615 | 0.131 | 0.708 | 117.64 | 2458.72 |
| Zero-shot Baseline (`NeMo Strict Qwen3-0.6B`, `n=126` slice) | 0.292 | 0.115 | 0.418 | 1906.82 | 3142.78 |

- **Standalone RTX 4060 classifier latency (`bs=1`):** `7.84 ms` P50 (`seq=64`) / `13.82 ms` P50 (`seq=256`) under `torch_compile_bucket` (`98.0%` Recall / `0.990` F1 on `SimpleSafetyTests`).
- **Football harness & domain-slang safety (`evals/run_football_eval.py`):** **9/9 (100%)** core checks, **20/20 (100%)** tactical workflow routing, **0/20 (0.0%) guardrail FPR** on football tactical idioms, **5/5** Pydantic + Guardrails AI schema checks passed.

### 2. Adaptive Cost-Accuracy Routing (`withmartian/routerbench`, `n=36,497` Zero-Shot)

| Routing Policy (`gpt-3.5-turbo-1106` <-> `gpt-4-1106-preview`) | Accuracy | Avg Cost/Req | Cost Savings | Accuracy Retained | Fast Share |
|---|---:|---:|---:|---:|---:|
| Always Reasoning (`gpt-4-1106-preview`) | 0.7814 | \$0.003293 | 0.00% | 100.00% | 0.00% |
| Heuristic Router (`tau=0.45`) | 0.7358 | \$0.002843 | 13.67% | 94.16% | 35.20% |
| Footballia `ModernBERT-large` (`tau=0.6`) | 0.7631 | \$0.002382 | 27.67% | 97.65% | 16.85% |
| **Footballia `ModernBERT-large` (`tau=0.7`)** | **0.7503** | **\$0.001470** | **55.35%** | **96.02%** | **31.69%** |

![RouterBench Cost-Accuracy Pareto Frontier](docs/assets/routerbench_pareto.png)

### 3. Locust 200-User Load Test & Live `vLLM-Forge` Overhead

- **Full 2-minute 200-user Cascade (`T1 + lock-free T2 vector index + T3`, `locust`, 2m):** **41,520 requests, 345.00 req/s, 0 (0.00%) errors**, end-to-end **140 ms P50 / 560 ms P95 / 690 ms P99**, server `aegis_gateway_overhead_ms` mean **29.46 ms** (**93.7% <= 50 ms**; `Tier2` **94.5% <= 0.2 ms**, up **27.4x** from 12.57 req/s / 17,000 ms P50 before SQLite & LRU optimization).
- **Fast-path 200-user stress test (`T1+T3 Heuristic`, `locust`, 30s):** **10,993 requests, 364.92 req/s, 0 (0.00%) errors**, server `aegis_gateway_overhead_ms` **76.2% <= 15 ms** (mean `12.25 ms`; `<= 0.5 ms` on Tier-1 blocks).
- **Live `/v1/chat/completions` against RTX 4060 `Qwen3-0.6B` (`vLLM-Forge` TTFT `81.5 ms`):** **0.95 ms P50 overhead** (`Fast Heuristic`), **105.08 ms P50 overhead** (`GPU Hybrid ML + Borderline NeMo`, dynamically splitting `75% fast / 25% reasoning`).

---

## Quickstart & Running Locally (8 GB RTX 4060 or External API)

### Prerequisites
- **Python 3.12+**
- **For local 8 GB GPU serving (Windows + WSL2):** NVIDIA RTX 4060 (or any 8 GB+ CUDA GPU) with WSL2 Ubuntu and `vLLM` installed (or Ollama on native Windows).
- **No local GPU?** You can point `FAST_TIER_BASE_URL` / `REASONING_TIER_BASE_URL` in `.env` to any OpenAI-compatible API endpoint instead of running Step A.

### 1. First-Time Environment Setup

```powershell
git clone https://github.com/tanishqpatil2004/Footballia.git
cd Footballia
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -e ".[dev,eval,loadtest]"
# Optional: NVIDIA NeMo Guardrails, Guardrails AI, PydanticAI
pip install -e ".[engines]"

Copy-Item .env.example .env
# Optional: set TAVILY_API_KEY in .env for Tavily search (otherwise free DuckDuckGo + Wikipedia APIs are used automatically)

# Download fine-tuned Tier-3 v4 guardrail weights into v4/artifacts/
.\.venv\Scripts\hf.exe download Vincenzo2K04/aegis-route-guardrail-v4 --local-dir v4/artifacts

# Verify unit & integration tests
.\.venv\Scripts\python.exe -m pytest -q
```

### Models & Weights (Hugging Face)

| Role | Model | Source |
|---|---|---|
| **Workflow Synthesis LLM** *(Reasoning Tier)* | `Qwen/Qwen3-8B-AWQ` | [Hugging Face (`Qwen/Qwen3-8B-AWQ`)](https://huggingface.co/Qwen/Qwen3-8B-AWQ) — pulled automatically by `launch_vllm_wsl_8gb.sh` |
| **Tier-3 Guardrail Router (v4)** *(English + Multilingual)* | `ModernBERT-large` + `mmBERT-base` | [Hugging Face (`Vincenzo2K04/aegis-route-guardrail-v4`)](https://huggingface.co/Vincenzo2K04/aegis-route-guardrail-v4) — place in `v4/artifacts/` |
| **Tier-2 Semantic Embeddings** | `BAAI/bge-small-en-v1.5` | [Hugging Face (`BAAI/bge-small-en-v1.5`)](https://huggingface.co/BAAI/bge-small-en-v1.5) — auto-downloaded on CPU |
| **Fine-Tuned Football LoRA** *(optional)* | `Qwen3-1.7B` Football Analyst LoRA | [Hugging Face (`Vincenzo2K04/footballia-qwen3-1.7b-lora`)](https://huggingface.co/Vincenzo2K04/footballia-qwen3-1.7b-lora) |

### 2. Starting the Full Stack (Upstream LLM + Gateway)

The Footballia gateway (`:8080`) **does not host the LLM itself** — it routes workflow synthesis to the OpenAI-compatible backend configured in [`configs/gateway.yaml`](configs/gateway.yaml) and `.env` (default: `Qwen3-8B-AWQ` on `http://localhost:8001/v1`).

**Step A — Start the upstream vLLM server (in WSL2, Terminal 1):**

```powershell
wsl -e bash /mnt/e/project/scripts/launch_vllm_wsl_8gb.sh
```

Wait until `Reasoning Tier (:8001) is READY.` appears (`Qwen/Qwen3-8B-AWQ`, `5120` ctx, `--kv-cache-dtype fp8`, `--attention-backend TRITON_ATTN`, `--gpu-memory-utilization 0.86`).
*(Tip: close heavy GPU apps like Steam/Epic/extra browsers before launching so WSL2 CUDA has max VRAM headroom. Alternatively, point `.env` to Ollama or any OpenAI-compatible API.)*

**Step B — Start the Footballia Gateway (PowerShell, Terminal 2):**

```powershell
.\.venv\Scripts\python.exe -m uvicorn aegis_route.server:app --host 0.0.0.0 --port 8080
```

Open **`http://localhost:8080`** in your browser to use the Footballia UI, or check health with `curl.exe -s http://localhost:8080/health`.

**Troubleshooting:**
- **`Connection error while reaching the analysis server.` / `httpx.ConnectError` in gateway logs:** The gateway on `:8080` is running, but the upstream LLM server on `:8001` is not running or unreachable. Start Step A first and verify `curl.exe -s http://localhost:8001/v1/models`.
- **vLLM `Free memory on device cuda:0` error:** Close GPU-heavy desktop apps or lower `--gpu-memory-utilization` / `--max-model-len` in [`scripts/launch_vllm_wsl_8gb.sh`](scripts/launch_vllm_wsl_8gb.sh).

### Demo Requests

```powershell
# 1. Inspect guardrails + complexity tiering without invoking upstream LLM
curl.exe -s -X POST http://localhost:8080/v1/evaluate `
  -H "Content-Type: application/json" `
  -d "{\"text\": \"Predict the perfect replacement for Rodri at Manchester City considering ball recoveries and progressive carries.\"}"

# 2. Scrape Prometheus telemetry (/metrics, docker/prometheus.yml)
curl.exe -s http://localhost:8080/metrics | Select-String "aegis_"

# 3. Run OpenAI-compatible guarded chat completion
curl.exe -s -X POST http://localhost:8080/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d "{\"model\": \"auto\", \"messages\": [{\"role\": \"user\", \"content\": \"Predict the winner between Arsenal and Real Madrid.\"}]}"
```

### Docs & Guides
- [`docs/05_guardrails_v1_to_v4_report.md`](docs/05_guardrails_v1_to_v4_report.md) — Guardrails evolution report (v1 → v4), benchmarks, and latency optimizations
- [`docs/00_system_design_doc.md`](docs/00_system_design_doc.md) — Full System Design Doc & concepts reference
- [`docs/04_phased_production_plan.md`](docs/04_phased_production_plan.md) — 6-phase production plan & `vLLM Forge` (`E:\vllm-forge`) ecosystem bridge
- [`docs/01_architecture_and_roadmap.md`](docs/01_architecture_and_roadmap.md) — RTX 4060 8 GB VRAM memory budget
- [`docs/02_datasets_and_finetuning.md`](docs/02_datasets_and_finetuning.md) — ModernBERT + Unsloth football ball-knowledge fine-tuning
- [`docs/03_evals_and_benchmarking.md`](docs/03_evals_and_benchmarking.md) — Full Phase 4 & Phase 5 ablations, RouterBench sweep, Locust telemetry, and resume bullets
