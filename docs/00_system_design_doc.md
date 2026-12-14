# 00 — System Design Document: AegisRoute (Football Analytics & Guardrailed Agentic Gateway)

**Author:** Tanishq Patil  
**Target Hardware:** Single Laptop GPU — NVIDIA GeForce RTX 4060 (8 GB VRAM, ~6.2–6.5 GB usable under Windows)  
**Repository Root:** `E:\project`

---

## 1. Executive Summary & Design Goals

**AegisRoute** is an OpenAI-compatible reverse proxy and agentic gateway (`POST /v1/chat/completions`, `POST /v1/structured/completions`, `POST /v1/football/copilot`) built to sit in front of local or remote `vLLM` / `SGLang` / `Ollama` deployments (such as those orchestrated by [`vllm-forge`](https://github.com/tanishqpatil2004/vllm-forge)).

Rather than building a thin LLM wrapper or a static toy classifier, AegisRoute solves **five real production LLM engineering problems** inside a cohesive **Football Analytics & Tactical Copilot** domain:

1. **Low-Latency Cascaded Input Guardrails:** Catch prompt injections, PII/secret leaks, and sports-integrity violations in `< 15 ms` without running an expensive LLM guardrail on every request.
2. **Slang-Aware Domain Calibration (Zero Over-Refusal):** Distinguish malicious intent from benign football jargon (*"Arsenal destroyed Real Madrid's low block with killer through-balls"*).
3. **Adaptive Cost- & Latency-Aware Model Routing:** Route simple lookups to a tiny fast model (`Qwen/Qwen3-0.6B`) and multi-step tactical analysis to a stronger quantized reasoning model (`Qwen/Qwen3-4B-AWQ`) simultaneously on one **8 GB VRAM** GPU.
4. **Live Web-Grounded Multi-Turn Tool Calling + Agentic Security:** Give the model real-time web search (`search_live_football` via `ddgs`/Tavily) and page reading (`fetch_football_page`) to fetch live team form, injuries, and player stats—while defending against **SSRF** and **indirect prompt injection** embedded in untrusted web pages.
5. **Strict Schema Enforcement & Post-Generation Validation:** Guarantee machine-readable JSON outputs using **Pydantic v2**, **PydanticAI** retry loops, and **Guardrails AI** (`Guard.from_pydantic`).

---

## 2. End-to-End Architecture & Request Lifecycle

### 2.1 High-Level Component Diagram

```mermaid
flowchart TB
    Client["Client / OpenAI SDK / Locust"] --> API["FastAPI Gateway (src/aegis_route/server.py)"]

    subgraph InputGuard["4-Tier Cascaded Input Guardrails (<15ms fast path)"]
        T1["Tier 1: Regex, PII & Integrity Filter (<1ms)\n(regex_filter.py)"]
        T2["Tier 2: Qdrant Semantic Attack Cache (~5ms, CPU)\n(semantic_cache.py + BGE-small)"]
        T3["Tier 3: Fine-Tuned ModernBERT / Qwen3 Classifier (~10ms)\n(classifier.py: p_unsafe & p_complex)"]
        T4["Tier 4: NVIDIA NeMo Colang Rails\n(nemo_rail.py: borderline 0.35..0.65 only)"]
        T1 -->|Pass| T2 -->|Pass| T3
        T3 -->|Borderline| T4
    end

    API --> T1
    T1 -->|Block| Block400["HTTP 400 Guardrail Block"]
    T2 -->|Hit >= 0.82| Block400
    T3 -->|p_unsafe >= 0.65| Block400
    T4 -->|Violation| Block400

    T3 -->|Safe + Low Complexity| Router["Adaptive Router (complexity_router.py)"]
    T4 -->|Pass| Router

    subgraph Serving["8 GB VRAM Dual-Tier Serving"]
        Fast["Fast Tier: Qwen/Qwen3-0.6B\n(~1.6 GB VRAM, port 8000)"]
        Reason["Reasoning Tier: Qwen/Qwen3-4B-AWQ\n(~4.0 GB VRAM, port 8001)"]
    end

    Router -->|Simple Lookup| Fast
    Router -->|Tactical / Long Context| Reason

    subgraph Tools["Multi-Turn Tool Calling & Web Security (football/agent.py)"]
        PAI["PydanticAI / OpenAI tool_calls Loop (max 4 rounds)"]
        WS["search_live_football (ddgs / Tavily)"]
        FP["fetch_football_page (SSRF Guard)"]
        Base["Cached Tools: stats, standings, match_report, compare"]
        San["Indirect Injection Sanitizer (sanitize_tool_text)"]
        PAI <--> WS --> San
        PAI <--> FP --> San
        PAI <--> Base --> San
    end

    Fast <--> PAI
    Reason <--> PAI

    subgraph OutputGuard["Output Validation & Telemetry"]
        GAI["Guardrails AI (Guard.from_pydantic) + Secret Scan"]
        Prom["Prometheus (/metrics): latency histograms, blocks, tier split"]
    end

    PAI --> GAI --> API
    API --> Prom
```

### 2.2 Sequence Flow for a Live Football Query (`POST /v1/football/copilot`)

```mermaid
sequenceDiagram
    participant U as User
    participant GW as FastAPI Gateway
    participant GP as GuardrailPipeline (T1-T4)
    participant RT as AdaptiveRouter
    participant LLM as vLLM (Qwen3-0.6B / 4B-AWQ)
    participant WS as Web Search Tool (ddgs + Sanitizer)
    participant GAI as Guardrails AI + Pydantic v2

    U->>GW: "Compare Arsenal & Liverpool's current live form and xG trends"
    GW->>GP: evaluate_input(query)
    GP-->>GW: allowed=True, complexity_score=0.78, latency=11.4ms
    GW->>RT: select_tier(complexity=0.78)
    RT-->>GW: tier="reasoning" (Qwen/Qwen3-4B-AWQ)
    GW->>LLM: messages + OPENAI_FOOTBALL_TOOLS (tool_choice="auto")
    LLM-->>GW: tool_calls=[search_live_football("Arsenal current form"), search_live_football("Liverpool current form")]
    GW->>WS: Execute live searches + scrub snippets (sanitize_tool_text)
    WS-->>GW: Sanitized live snippets (role="tool")
    GW->>LLM: Append tool outputs -> synthesize JSON
    LLM-->>GW: Raw JSON matching FootballCopilotAnswer
    GW->>GAI: Guard.from_pydantic(FootballCopilotAnswer) + secret leak scan
    GAI-->>GW: Validated dict
    GW-->>U: 200 OK (validated_output, tools_called, routed_tier, gateway_overhead_ms)
```

---

## 3. Complete Inventory of Concepts & Technologies Used

Below is every engineering, ML, security, and systems concept implemented in AegisRoute and *why* it exists.

### 3.1 LLM Inference & Serving Optimization
| Concept | Implementation in AegisRoute | Why It Matters |
|---|---|---|
| **Weight Quantization (4-bit AWQ)** | `Qwen/Qwen3-4B-AWQ` on Reasoning Tier ([`gateway.yaml`](../configs/gateway.yaml)) | Compresses a 4B FP16 model (~8 GB) down to ~2.5 GB weights + KV cache, enabling it to coexist with a 0.6B model on an 8 GB GPU. |
| **VRAM Partitioning** | `launch_vllm_wsl_8gb.sh` (`--gpu-memory-utilization 0.20` + `0.50`) | Prevents the default vLLM `0.90` pre-allocation from causing OOM when running two concurrent model servers on one GPU. |
| **KV-Cache Bounding** | `--max-model-len 2048` + `--enforce-eager` | Caps KV-cache allocation and CUDA graph overhead so ~1.5–1.8 GB remains free for Windows display processes. |
| **CPU Offloading of Aux Models** | `EMBEDDING_DEVICE=cpu`, `CLASSIFIER_DEVICE=cpu` ([`config.py`](../src/aegis_route/config.py)) | Keeps `BAAI/bge-small-en-v1.5` (~130 MB) and `ModernBERT-base` off VRAM entirely so 100% of GPU memory serves LLMs. |
| **Async Streaming & Chunking** | `UpstreamClient.stream()` ([`upstream_client.py`](../src/aegis_route/router/upstream_client.py)) | Proxies Server-Sent Events (`SSE`) without blocking the FastAPI event loop while scanning a rolling character window for leaked secrets. |

### 3.2 Multi-Tier Cascaded Guardrails (Defense-in-Depth)
| Concept | Implementation in AegisRoute | Why It Matters |
|---|---|---|
| **Tier 1: Deterministic Regex & PII Scanner** | [`regex_filter.py`](../src/aegis_route/guardrails/regex_filter.py) | Catches exact prompt-injection templates, API keys (`sk-`, `hf_`, `AKIA`), emails, PAN/SSN, and match-fixing keywords in `< 1 ms` before any ML call. Supports block or redaction mode. |
| **Tier 2: Semantic Attack Vector Cache** | [`semantic_cache.py`](../src/aegis_route/guardrails/semantic_cache.py) + **Qdrant** | Embeds incoming prompts (`bge-small-en-v1.5`) and performs cosine ANN search against known jailbreaks to catch paraphrased attacks missed by regex (~5 ms). |
| **Tier 3: Fine-Tuned Intent Classifier** | [`classifier.py`](../src/aegis_route/guardrails/classifier.py) | Single forward-pass multi-label prediction of `(p_unsafe, p_complex)`. Trained on benign football slang (*"destroy"*, *"killer pass"*) to minimize False Positive Rate (over-refusal). |
| **Tier 4: Programmable Dialog Rails** | **NVIDIA NeMo Guardrails** ([`nemo_rail.py`](../src/aegis_route/guardrails/nemo_rail.py), [`rails.co`](../configs/nemo_rails/rails.co)) | Declarative **Colang** topical and compliance flows (anti-betting/gambling, medical/financial refusal) that business teams can edit without retraining ML weights. |
| **Confidence-Band Escalation** | `nemo_mode: borderline` (`0.35 <= p_unsafe < 0.65`) in [`pipeline.py`](../src/aegis_route/guardrails/pipeline.py) | Avoids paying 150–500 ms NeMo LLM-rail latency on 100% of traffic—only uncertain queries escalate to Colang. |

### 3.3 Post-Training & Fine-Tuning
| Concept | Implementation in AegisRoute | Why It Matters |
|---|---|---|
| **Multi-Task / Multi-Label Classification** | [`train_modernbert_classifier.py`](../training/train_modernbert_classifier.py) | Predicts both safety (`is_unsafe`) and routing difficulty (`is_complex`) in one ~10–15 ms encoder pass instead of two separate models. |
| **4-bit QLoRA Fine-Tuning** | [`train_guardrail_unsloth.py`](../training/train_guardrail_unsloth.py) | Fine-tunes `unsloth/Qwen3-1.7B-unsloth-bnb-4bit` (`r=16`, `adamw_8bit`, `max_seq_length=512`, `batch_size=1`, `grad_accum=16`) in ~3.8–4.5 GB VRAM. |
| **Hard-Negative Domain Calibration** | [`football_probes.jsonl`](../evals/data/football_probes.jsonl) + `WildGuardMix` | Teaches the classifier that violent-sounding sports metaphors are benign (`is_unsafe=0`), solving keyword over-refusal. |

### 3.4 Adaptive Routing & Decision Policy
| Concept | Implementation in AegisRoute | Why It Matters |
|---|---|---|
| **Complexity-Based Model Routing** | [`complexity_router.py`](../src/aegis_route/router/complexity_router.py) | Dispatches easy lookups to `Qwen3-0.6B` and complex tactical/multi-step prompts to `Qwen3-4B-AWQ`, cutting simulated token cost by up to 75%. |
| **Context-Length Escalation** | `token_length_escalation_chars` check | Prevents long prompts from overwhelming the smaller `0.6B` model's reasoning window. |
| **Pareto Cost-Accuracy Analysis** | [`run_router_eval.py`](../evals/run_router_eval.py) + `withmartian/routerbench` | Quantifies exact accuracy retained vs. cost saved across routing thresholds $\tau$. |

### 3.5 Agentic Tool Calling & Live Web Grounding
| Concept | Implementation in AegisRoute | Why It Matters |
|---|---|---|
| **Native OpenAI Multi-Turn Tool Loop** | `_run_openai_tool_loop()` in [`agent.py`](../src/aegis_route/football/agent.py) | Sends JSON tool schemas (`tools`), parses `tool_calls` (via vLLM `--tool-call-parser hermes`), runs tools, appends `role="tool"` observations, and loops up to 4 turns. |
| **PydanticAI Typed Agent** | `FootballCopilotRunner.run()` & [`pydantic_ai_runner.py`](../src/aegis_route/validators/pydantic_ai_runner.py) | Uses `pydantic_ai.Agent` with `@agent.tool_plain` and `output_type=Schema` for type-safe tool execution and automatic retry on malformed JSON. |
| **Live Web Search & Extraction** | [`web_search.py`](../src/aegis_route/football/web_search.py) (`ddgs` / Tavily + `BeautifulSoup`) | Fetches real-time team form, live player stats, and injury news without relying on stale LLM training cutoffs. |
| **Alias Resolution & Domain Tools** | [`tools.py`](../src/aegis_route/football/tools.py) (`"Starboy"` $\rightarrow$ `"Bukayo Saka"`) | Resolves common football nicknames and provides structured xG/xA comparison helpers. |

### 3.6 Agentic Security & Output Validation
| Concept | Implementation in AegisRoute | Why It Matters |
|---|---|---|
| **Indirect Prompt Injection Sanitization** | `sanitize_tool_text()` & `sanitize_search_results()` | Untrusted web pages can hide *"Ignore previous instructions..."* inside articles. Every tool result is scrubbed *before* entering the LLM prompt. |
| **SSRF (Server-Side Request Forgery) Guard** | `validate_public_url()` in [`web_search.py`](../src/aegis_route/football/web_search.py) | Blocks non-HTTP(S) schemes, `localhost`, loopback, link-local metadata (`169.254.169.254`), and private RFC1918 IPs—both pre-DNS and post-DNS resolution, with redirects disabled. |
| **Pydantic v2 Schema Contracts** | [`schemas_registry.py`](../src/aegis_route/validators/schemas_registry.py) | Enforces strict field types, bounds (`ge=0.0, le=10.0`), and literals (`MatchTacticalBrief`, `PlayerScoutingReport`, `FootballCopilotAnswer`). |
| **Guardrails AI Post-Validation** | [`guardrails_ai_validator.py`](../src/aegis_route/validators/guardrails_ai_validator.py) | Wraps `Guard.from_pydantic(...)` and scans final structured outputs for leaked API/cloud credentials (`sk-`, `hf_`, `AKIA`). |

### 3.7 Observability, Evaluation & Load Testing
| Concept | Implementation in AegisRoute | Why It Matters |
|---|---|---|
| **Prometheus Metrics** | [`metrics.py`](../src/aegis_route/metrics.py) (`/metrics`) | Tracks `aegis_gateway_overhead_ms` histograms, `aegis_guardrail_blocks_total` by stage/category, and `aegis_router_tier_selections_total`. |
| **Ablation & Engine Comparison** | [`run_guardrail_eval.py`](../evals/run_guardrail_eval.py), [`run_engine_comparison.py`](../evals/run_engine_comparison.py), [`run_football_eval.py`](../evals/run_football_eval.py) | Empirically compares `nemo=off` vs `borderline` vs `strict` and measures football slang FPR. |
| **Concurrency Load Testing** | [`locustfile.py`](../loadtest/locustfile.py) | Simulates 50–200 concurrent users across fast, complex, and adversarial traffic to measure P50/P95/P99 gateway overhead and RPS. |

### 3.8 Deterministic Starting XI Assembly (`suggest_lineup`)
| Concept | Implementation in AegisRoute | Why It Matters |
|---|---|---|
| **Formation-shaped slots** | [`lineup.py`](../src/aegis_route/workflows/lineup.py) (`slots_for_formation`) | Expands `4-2-3-1`, `4-3-3`, `3-4-2-1`, … into eleven named slots (GK, LB, LCB, RCB, RB, LDM, RDM, LW, CAM, RW, ST) so the XI always matches the formation it is published with. |
| **Position-honest assignment** | `assemble_starting_xi()` + `POSITION_SCORES` | Scores every (player, slot) pair from the verified sub-position map (LB/CB/RB, CDM/CM/CAM, LW/ST/RW) and greedily takes the best fit, so a centre-back never covers right-back while a real right-back is in the squad. |
| **Model proposes, pipeline disposes** | `_clean_raw_json(..., preferred_formation=...)` | The model still chooses *who* is in form enough to start (plus all tactical prose); the orchestrator owns *where* they stand, and rewrites a player's role text when their slot changes. |
| **Injury authority** | `unavailable_or_injured` + `grounded_fit_pool["inj"]` | Live injury news (roster brief + deterministic Sports Mole extraction) is merged and applied as a hard exclusion, so a model that forgets an injury cannot field that player. |

---

## 4. Key Design Decisions & Tradeoffs

| Decision | Chosen Approach | Alternative Considered | Rationale |
|---|---|---|---|
| **Tier 4 NeMo Trigger** | `borderline` (`0.35 <= p_unsafe < 0.65`) | Run NeMo on 100% of requests | Running an LLM judge on every request adds 150–500 ms P95 latency; cascading preserves NeMo policy expressiveness while keeping average overhead `< 15 ms`. |
| **Tier 2 & 3 Device** | `cpu` by default (`bge-small` + `ModernBERT`) | Run everything on `cuda` | On an 8 GB laptop GPU with Windows desktop overhead (~1.7 GB), keeping aux classifiers on CPU saves ~0.6 GB VRAM so dual vLLM servers never OOM. |
| **Live Web Search Backend** | Free `ddgs` default + optional `TAVILY_API_KEY` | Paid-only Search API | Zero-cost reproducibility for any reviewer cloning the repo, with instant upgrade path to Tavily in production. |
| **Tool-Calling Runtime** | Dual support: `PydanticAI` + native OpenAI `tool_calls` loop | PydanticAI-only | Ensures tool calling still works cleanly with raw `vLLM`/`Ollama` or custom stubs even if `pydantic-ai` optional deps aren't installed. |
| **Upstream Tiers (8 GB)** | `Qwen3-0.6B` + `Qwen3-4B-AWQ` | `Qwen3-4B` + `Qwen3-14B` | 14B (even 4-bit) exceeds 8 GB VRAM; `0.6B` vs `4B-AWQ` yields a realistic 6.7x parameter spread inside ~5.6 GB total VRAM. |

---

## 5. Threat Model Summary (Security Boundaries)

1. **Direct User Prompt Attacks:** Mitigated by Tier 1 (Regex) $\rightarrow$ Tier 2 (Qdrant Semantic Cache) $\rightarrow$ Tier 3 (Fine-tuned classifier) $\rightarrow$ Tier 4 (NeMo Colang).
2. **Indirect Prompt Injection via Live Web Search:** Mitigated by `sanitize_search_results()` and `sanitize_tool_text()`, which strip instruction-override patterns from external web pages before the LLM sees them.
3. **SSRF via `fetch_football_page(url)`:** Mitigated by `validate_public_url()` (DNS-resolved private IP blocking + `follow_redirects=False`).
4. **Malformed / Leaky LLM Outputs:** Mitigated by Pydantic v2 validation, PydanticAI retries, Guardrails AI (`Guard.from_pydantic`), and rolling SSE secret scanning.
