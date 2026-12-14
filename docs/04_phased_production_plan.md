# 04 — Phased Production Plan & `vLLM Forge` Ecosystem Integration

This plan breaks **AegisRoute** into **6 production phases**, each gated by concrete verification criteria, and connects it directly with **`vLLM Forge`** on `E:\` to form a two-project **LLM Serving + Guardrailed Agentic Gateway Ecosystem**.

---

## Ecosystem Architecture: `vLLM Forge` + `AegisRoute`

```mermaid
flowchart LR
    subgraph Forge["Project 1: vLLM Forge (Infra & Deployment Plane)"]
        VF1["Pre-Flight VRAM Estimator\n(Checks 8GB RTX 4060 / Remote GPU fit)"]
        VF2["One-Command SSH / WSL2 Launcher\n(Fast :8000 + Reasoning :8001 + Tool Parser)"]
        VF3["Raw Engine Benchmarker\n(Baseline TTFT, Tokens/s, $/1M tokens)"]
        VF1 --> VF2 --> VF3
    end

    subgraph Aegis["Project 2: AegisRoute (Security, Routing & Agentic Plane)"]
        AR1["4-Tier Guardrails\n(Regex -> Qdrant -> ModernBERT -> NeMo Colang)"]
        AR2["Adaptive Router\n(Simple -> :8000 | Tactical -> :8001)"]
        AR3["Football Tool Loop\n(ddgs Live Search + SSRF/Injection Sanitizer)"]
        AR4["PydanticAI + Guardrails AI\n(Typed Schema & Secret Validation)"]
        AR5["Locust + Prometheus\n(Added Proxy Overhead vs Forge Baseline)"]
        AR1 --> AR2 --> AR3 --> AR4 --> AR5
    end

    VF2 -->|"OpenAI Endpoints (:8000, :8001)"| AR2
    VF3 -->|"Tier Cost & Latency Profile"| AR2
```

### Why This Ecosystem Matters
- **`vLLM Forge`** answers: *"Can these models fit in VRAM, deploy reliably, and what is their raw serving speed/cost?"*
- **`AegisRoute`** answers: *"Now that `vLLM Forge` deployed them, how do we secure inputs/outputs, route dynamically between tiers, run live web-search tool calls safely, and prove `<20 ms` proxy overhead under 200 concurrent users?"*

---

## Phase-Wise Execution Plan

### Phase 0 — Local Environment, Ecosystem Layout & Baseline Verification
**Goal:** Establish a clean Python `.venv`, verify all existing unit/API tests pass with stubs, and connect `E:\project` with `E:\vllm-forge`.
- **Tasks:**
  1. Create & activate `.venv` in `E:\project` (`python -m venv .venv`, `pip install -e ".[dev,eval,loadtest]"`).
  2. Copy `.env.example` $\rightarrow$ `.env` and run `pytest -v` (confirm all unit tests in `tests/` pass).
  3. Run `scripts/smoke_test.ps1` against local `uvicorn aegis_route.server:app --port 8080`.
  4. Start `E:\vllm-forge` UI/API server on port `3000` (`cd E:\vllm-forge; python -m uvicorn backend.main:app --host 127.0.0.1 --port 3000`) and verify the bridge with `python scripts/forge_sync.py --preflight`.
- **Exit Criteria:**
  - `pytest -v` exits `0` with all tests passing.
  - `/health`, `/v1/evaluate`, and `/v1/ecosystem/forge` respond cleanly on `localhost:8080`.
  - `E:\vllm-forge` answers `/api/status` and `/api/estimate` for `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-4B-AWQ`.

---

### Phase 1 — `vLLM Forge` Deployment & 8 GB Dual-Tier Serving Bridge
**Goal:** Use `vLLM Forge` (`E:\vllm-forge`, in WSL2 Ubuntu or via Remote SSH) to serve **Fast (`Qwen3-0.6B`)** and **Reasoning (`Qwen3-4B-AWQ`)** with Qwen3's preset tool parser (`--tool-call-parser hermes --enable-auto-tool-choice`) enabled.
- **Tasks:**
  1. Notice `vLLM-Forge` (`backend/core/command_builder.py`) strips the HF org prefix into `--served-model-name` (`Qwen3-0.6B` and `Qwen3-4B-AWQ`). AegisRoute's [`configs/gateway.yaml`](../configs/gateway.yaml) and [`scripts/launch_vllm_wsl_8gb.sh`](../scripts/launch_vllm_wsl_8gb.sh) match that exact naming convention.
  2. Run `python scripts/forge_sync.py --preflight` to verify `GREEN`/`YELLOW` VRAM fit for:
     - Fast tier: `Qwen/Qwen3-0.6B` (`--served-model-name Qwen3-0.6B`, `--gpu-memory-utilization 0.20`, `--max-model-len 2048`).
     - Reasoning tier: `Qwen/Qwen3-4B-AWQ` (`--served-model-name Qwen3-4B-AWQ`, `--quantization awq`, `--gpu-memory-utilization 0.50`, `--max-model-len 2048`).
  3. Deploy via `vLLM-Forge` (UI at `http://127.0.0.1:3000` or `/api/deploy` for port `8000`) + [`scripts/launch_vllm_wsl_8gb.sh`](../scripts/launch_vllm_wsl_8gb.sh) for dual-tier concurrency.
  4. Run `vLLM-Forge`'s `/api/smoke` and `/api/benchmark` (`/api/benchmark/save`) and inspect synced baselines via `GET /v1/ecosystem/forge`.
  5. Verify live end-to-end tool calling on `/v1/football/copilot` with a live query triggering `search_live_football` (`ddgs`).
- **Exit Criteria:**
  - Both `:8000` (`Qwen3-0.6B`) and `:8001` (`Qwen3-4B-AWQ`) respond to `/v1/models` and emit valid `tool_calls` without CUDA OOM.
  - `/v1/football/copilot` returns real `ddgs`-grounded, Guardrails-AI-validated JSON.

---

### Phase 2 — Data Engineering, Qdrant Attack Bank & Fine-Tuning (Tier 2 + Tier 3)
**Goal:** Replace the `heuristic` Tier 3 mode with a genuinely fine-tuned safety + complexity classifier and populate Qdrant for Tier 2 semantic attack detection.
- **Tasks:**
  1. Run Qdrant (Docker or local Qdrant binary/service) and execute `python scripts/seed_qdrant.py --recreate` (expand seed bank with JailbreakBench + synthetic attack paraphrases).
  2. Run `python training/prepare_datasets.py` to build unified `train.jsonl` / `val.jsonl` from `allenai/wildguardmix`, `withmartian/routerbench`, and football slang hard-negatives (`evals/data/football_probes.jsonl`).
  3. **Track A (Production Default for 8 GB Laptop):** Train `unsloth/ModernBERT-base` via `python training/train_modernbert_classifier.py` (~2.2–2.8 GB VRAM). Switch `.env` to `CLASSIFIER_MODE=local_hf`.
  4. **Track B (Unsloth QLoRA Comparison):** Train `unsloth/Qwen3-1.7B-unsloth-bnb-4bit` in WSL2 via `python training/train_guardrail_unsloth.py` (~3.8–4.5 GB VRAM) to benchmark generative LoRA vs. ModernBERT encoder latency/F1.
- **Exit Criteria:**
  - Trained model saved in `artifacts/modernbert-guardrail-router`.
  - Tier 2 Qdrant lookup (`embedding_device=cpu`) + Tier 3 ModernBERT (`classifier_device=cpu`) execute in **< 20 ms P95** with `0 GB` VRAM contention against `vLLM`.

---

### Phase 3 — Full Guardrail Stack: NeMo Colang + PydanticAI + Guardrails AI
**Goal:** Activate all optional safety & schema-enforcement engines (`pip install -e ".[engines]"`) and verify policy compliance + output contracts.
- **Tasks:**
  1. Install optional engines: `pip install -e ".[engines]"`.
  2. Enable `NEMO_MODE=borderline`, `PYDANTIC_AI_ENABLED=true`, and `GUARDRAILS_AI_ENABLED=true` in `.env`.
  3. Test **NVIDIA NeMo Guardrails** Colang rules ([`configs/nemo_rails/rails.co`](../configs/nemo_rails/rails.co)) against sports-betting, match-fixing, and medical/financial prompts.
  4. Verify **PydanticAI** tool execution + **Guardrails AI** (`Guard.from_pydantic`) output validation on `/v1/structured/completions` and `/v1/football/copilot`.
  5. Test adversarial edge cases: SSRF URLs passed to `fetch_football_page` and indirect prompt injections hidden in web snippets.
- **Exit Criteria:**
  - Borderline uncertainty band (`0.35 <= p_unsafe < 0.65`) triggers NeMo Colang cleanly while clearly safe prompts bypass NeMo (`< 15 ms`).
  - Sports-integrity violations and secret leaks in outputs are blocked deterministically.

---

### Phase 4 — Comprehensive Evaluation & Ablation Suite
**Goal:** Generate reproducible, honest quantitative tables proving every architectural claim.
- **Tasks:**
  1. Run `python evals/run_guardrail_eval.py` across configurations (`T1 only`, `T1+T2`, `T1+T2+T3`, `T1-T4`).
  2. Run `python evals/run_engine_comparison.py` comparing `nemo=off` vs `nemo=borderline` vs `nemo=strict` (F1, Benign FPR, P50/P95 ms).
  3. Run `python evals/run_football_eval.py` to measure **Football Slang Benign FPR** (target: `0%` over-refusal on sports metaphors) and routing accuracy.
  4. Run `python evals/run_router_eval.py` on `withmartian/routerbench` to record the **Cost Reduction (%) vs. Accuracy Retained (%)** curve.
- **Exit Criteria:**
  - All benchmark tables in `README.md` and `docs/03_evals_and_benchmarking.md` are populated with real measured numbers (no placeholders).

---

### Phase 5 — Load Testing, Observability & Production Packaging
**Goal:** Stress-test the complete `vLLM Forge` + `AegisRoute` ecosystem under concurrent load and ship a portfolio-ready repo.
- **Tasks:**
  1. Run `locust -f loadtest/locustfile.py --host http://localhost:8080 --users 200 --spawn-rate 20 --run-time 2m --headless`.
  2. Scrape `/metrics` via Prometheus (`docker/prometheus.yml`) and record **P50/P95/P99 gateway overhead**, **RPS**, and **fast vs. reasoning tier split**.
  3. Compare end-to-end `AegisRoute -> vLLM Forge` latency against `vLLM Forge`'s Phase 1 raw baseline to isolate exact proxy overhead.
  4. Finalize `README.md` (with ecosystem diagram, benchmark charts, and demo curl/screenshots) and update your resume replacing the ISL project.
- **Exit Criteria:**
  - Zero unhandled 5xx errors at 200 concurrent users in Locust.
  - Clean public GitHub release + verified resume bullets backed 100% by measured artifacts.
