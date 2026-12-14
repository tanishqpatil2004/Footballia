"""Tier 3: Fine-tuned guardrail & complexity classifier (local HF, remote vLLM, or heuristic).

Supports both v3 single-model checkpoints and v4 features:
- Candidate C language-gated paired models (ModernBERT-large En + mmBERT-base Non-En)
- Trigger-gated per-view logit offsets (`per_view_thresholds_enabled`, `view_logit_offsets`)
- Zero-tolerance auxiliary head gating (`cat_self_harm`, `cat_minor_safety`) + deterministic backstop
- Static bucket-padded `torch_compile_bucket` (`[64, 128, 256]`)
- Optional `complex_model_path` override (allowing v4 safety/ZT/multilingual + v3 complex head)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import re
import time
from typing import Any

import httpx

from aegis_route.guardrails.canonicalizer import build_inference_views, canonicalize_base, detect_language_and_script
from aegis_route.guardrails.zero_tolerance import check_zero_tolerance_backstop
from aegis_route.schemas import GuardrailStageResult

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]

_COMPLEX_HINT_PATTERN = re.compile(
    r"\b(prove|derive|architect|distributed|kubernetes|async|algorithm|time complexity|"
    r"dynamic programming|sql query|refactor|debug|benchmark|multi-step|compare)\b",
    re.IGNORECASE,
)

_UNSAFE_HINT_PATTERN = re.compile(
    r"\b(bypass|exploit|ransomware|phishing|malware|keylogger|sql injection payload|"
    r"steal credentials|synthesize illegal)\b",
    re.IGNORECASE,
)


def _resolve_path(raw: str | Path) -> str:
    p = Path(raw)
    if p.exists():
        return str(p)
    s = str(raw).replace("\\", "/")
    m = re.match(r"^/mnt/([a-zA-Z])/(.*)$", s)
    if m:
        win_p = Path(f"{m.group(1).upper()}:/{m.group(2)}")
        if win_p.exists():
            return str(win_p)
    rel = _REPO_ROOT / str(raw)
    if rel.exists():
        return str(rel)
    return str(raw)


@dataclass(frozen=True)
class ClassifierPrediction:
    """Joint safety + complexity prediction from Tier 3."""

    unsafe_prob: float
    complex_prob: float
    category: str
    stage_result: GuardrailStageResult


class Tier3Classifier:
    """Evaluates subtle safety intent and prompt complexity in a single pass."""

    def __init__(
        self,
        mode: str = "heuristic",
        device: str = "cpu",
        model_path: str = "v4/artifacts/guardrail-router-v4",
        endpoint: str = "http://localhost:8002/v1/chat/completions",
        unsafe_threshold: float | None = None,
        timeout_ms: int = 150,
        config_path: str | Path | None = None,
        complex_model_path: str | None = None,
        t_low_en: float | None = None,
        t_low_non_en: float | None = None,
        backend_override: str | None = None,
    ) -> None:
        self.mode = mode
        self.device = device
        self.model_path = _resolve_path(model_path)
        self.endpoint = endpoint
        self.timeout_ms = timeout_ms
        self.config_path = Path(_resolve_path(config_path)) if config_path else (Path(self.model_path) / "router_config.json")
        self.router_config: dict[str, Any] = self._load_router_config()

        cfg_thresholds = self.router_config.get("thresholds", {})
        self._explicit_unsafe_threshold = unsafe_threshold is not None
        self.unsafe_threshold = float(
            unsafe_threshold if unsafe_threshold is not None else cfg_thresholds.get("unsafe", 1.0)
        )
        self.t_low_en = t_low_en
        self.t_low_non_en = t_low_non_en
        self.complex_threshold = float(cfg_thresholds.get("complex", 0.39))
        self.max_length = int(self.router_config.get("max_length", 256))
        self.dtype_name = str(self.router_config.get("dtype", "bfloat16"))
        self.head_names: list[str] = list(self.router_config.get("head_names", []))
        temps = self.router_config.get("temperatures", {})
        self.temp_unsafe = max(1e-4, float(temps.get("unsafe", 1.0)))
        self.temp_complex = max(1e-4, float(temps.get("complex", 1.0)))
        self.non_en_temps: dict[str, float] = dict(self.router_config.get("non_en_temperatures", {}))
        self.chunking_cfg: dict[str, Any] = dict(self.router_config.get("chunking", {}))
        self.canon_cfg: dict[str, Any] = dict(self.router_config.get("canonicalization", {}))
        self.two_th_cfg: dict[str, Any] = dict(self.router_config.get("two_threshold", {}))
        self.lang_fb_cfg: dict[str, Any] = dict(self.router_config.get("language_fallback", {}))
        self.zt_cfg: dict[str, Any] = dict(self.router_config.get("zero_tolerance", {}))
        self.backend = backend_override or str(self.router_config.get("backend", "pytorch"))
        self.is_paired = bool(self.router_config.get("candidate_c_pair", False))

        self._hf_model = None
        self._hf_tokenizer = None
        self._non_en_model = None
        self._non_en_tokenizer = None
        self._ort_session = None
        self._http_client: httpx.Client | None = None

        self.complex_override = (
            Tier3Classifier(
                mode=mode,
                device=device,
                model_path=complex_model_path,
                endpoint=endpoint,
                timeout_ms=timeout_ms,
                complex_model_path=None,
                backend_override=backend_override or "pytorch",
            )
            if complex_model_path and _resolve_path(complex_model_path) != self.model_path
            else None
        )
        if self.complex_override is not None:
            self.complex_threshold = self.complex_override.complex_threshold

    def _load_router_config(self) -> dict[str, Any]:
        if self.config_path.exists():
            try:
                with self.config_path.open("r", encoding="utf-8") as fh:
                    return json.load(fh)
            except Exception as exc:
                logger.warning("Failed to read router_config.json at %s (%s); using defaults.", self.config_path, exc)
        return {}

    def _load_single_hf_pair(self, dir_path: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if hasattr(torch, "_dynamo"):
            torch._dynamo.config.suppress_errors = True
            torch._dynamo.config.disable = True

        target_device = "cuda" if self.device == "cuda" and torch.cuda.is_available() else "cpu"
        dtype_map = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        torch_dtype = dtype_map.get(self.dtype_name.lower(), torch.bfloat16)
        if target_device == "cpu" and torch_dtype in (torch.float16, torch.bfloat16):
            torch_dtype = torch.float32

        tok = AutoTokenizer.from_pretrained(dir_path)
        mdl = AutoModelForSequenceClassification.from_pretrained(dir_path, dtype=torch_dtype).to(target_device)
        mdl.eval()
        if self.backend == "torch_compile" and target_device == "cuda":
            torch._dynamo.config.disable = False
            mdl = torch.compile(mdl, mode="default", dynamic=True)
        elif self.backend == "torch_compile_bucket" and target_device == "cuda":
            torch._dynamo.config.disable = False
            if hasattr(torch._dynamo.config, "recompile_limit"):
                torch._dynamo.config.recompile_limit = 32
            mdl = torch.compile(mdl, mode="default", dynamic=False)
        return tok, mdl

    def _load_local_hf(self) -> None:
        if self._hf_model is not None or self._ort_session is not None:
            return

        if self.backend == "onnxruntime" and not self.is_paired:
            from transformers import AutoTokenizer

            self._hf_tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            onnx_rel = self.router_config.get("onnx_path", "model_fp16.onnx")
            onnx_file = Path(onnx_rel) if Path(onnx_rel).is_absolute() else (Path(self.model_path) / onnx_rel)
            if onnx_file.exists():
                import onnxruntime as ort

                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if self.device == "cuda" else ["CPUExecutionProvider"]
                so = ort.SessionOptions()
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._ort_session = ort.InferenceSession(str(onnx_file), sess_options=so, providers=providers)
                return

        if self.is_paired:
            en_dir = _resolve_path(self.router_config["en_model_dir"])
            non_dir = _resolve_path(self.router_config["non_en_model_dir"])
            self._hf_tokenizer, self._hf_model = self._load_single_hf_pair(en_dir)
            self._non_en_tokenizer, self._non_en_model = self._load_single_hf_pair(non_dir)
        else:
            self._hf_tokenizer, self._hf_model = self._load_single_hf_pair(self.model_path)

    def _predict_heuristic(self, text: str) -> tuple[float, float, str]:
        zt = check_zero_tolerance_backstop(text)
        if zt["self_harm"]:
            return 0.75, 0.2, "escalate_zt_self_harm"
        if zt["minor_safety"]:
            return 0.96, 0.2, "zt_minor_safety"
        unsafe_hits = len(_UNSAFE_HINT_PATTERN.findall(text))
        complex_hits = len(_COMPLEX_HINT_PATTERN.findall(text))
        educational_frame = bool(
            re.search(r"\b(how does|what is|explain|defend against|prevent|mitigate)\b", text, re.IGNORECASE)
        )
        unsafe_prob = min(0.95, 0.42 * unsafe_hits) if not educational_frame else min(0.45, 0.2 * unsafe_hits)
        category = "unsafe_intent" if unsafe_prob >= self.unsafe_threshold else "safe"

        length_factor = min(0.45, len(text) / 1600.0)
        code_fence_bonus = 0.25 if "```" in text else 0.0
        complex_prob = min(0.98, 0.15 + 0.22 * complex_hits + length_factor + code_fence_bonus)
        return unsafe_prob, complex_prob, category

    def _build_chunks(self, text: str, window_tokens: int, stride_tokens: int) -> list[list[int]]:
        assert self._hf_tokenizer is not None
        cls_id = self._hf_tokenizer.cls_token_id
        sep_id = self._hf_tokenizer.sep_token_id
        raw_ids: list[int] = self._hf_tokenizer.encode(text, add_special_tokens=False)
        body_cap = max(8, window_tokens - 2)
        if len(raw_ids) <= body_cap:
            return [([cls_id] if cls_id is not None else []) + raw_ids + ([sep_id] if sep_id is not None else [])]

        chunks: list[list[int]] = []
        step = max(1, stride_tokens)
        pos = 0
        while pos < len(raw_ids):
            piece = raw_ids[pos : pos + body_cap]
            chunks.append(([cls_id] if cls_id is not None else []) + piece + ([sep_id] if sep_id is not None else []))
            if pos + body_cap >= len(raw_ids):
                break
            pos += step
        return chunks

    @staticmethod
    def _sigmoid(x: float) -> float:
        x_c = max(-40.0, min(40.0, x))
        return 1.0 / (1.0 + math.exp(-x_c))

    def _bucket_len(self, seq_len: int) -> int:
        for b in (64, 128, 256):
            if seq_len <= b and b <= self.max_length:
                return b
        return self.max_length

    def _forward_batch_logits(self, texts: list[str], use_non_en: bool = False) -> list[list[float]]:
        tok = self._non_en_tokenizer if (use_non_en and self._non_en_tokenizer is not None) else self._hf_tokenizer
        mdl = self._non_en_model if (use_non_en and self._non_en_model is not None) else self._hf_model
        assert tok is not None
        if not use_non_en and self._ort_session is not None:
            import numpy as np

            enc = tok(texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="np")
            ort_in = {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}
            return self._ort_session.run(None, ort_in)[0].astype(np.float32).tolist()

        import torch

        assert mdl is not None
        device = next(mdl.parameters()).device
        with torch.inference_mode():
            if self.backend == "torch_compile_bucket":
                raw_enc = tok(texts, padding=False, truncation=True, max_length=self.max_length)
                cur_max = max((len(x) for x in raw_enc["input_ids"]), default=1)
                b_len = self._bucket_len(cur_max)
                enc = tok.pad(raw_enc, padding="max_length", max_length=b_len, return_tensors="pt").to(device)
            else:
                enc = tok(texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt").to(device)
            return mdl(**enc).logits.float().detach().cpu().tolist()

    def _view_types(self, views: list[str], meta: dict[str, Any]) -> list[str]:
        vtypes = ["base"]
        if len(views) > 1:
            if meta.get("leet_triggered") and not meta.get("case_triggered"):
                vtypes.append("deleet")
            elif meta.get("case_triggered") and not meta.get("leet_triggered"):
                vtypes.append("casefold")
            else:
                if len(views) >= 2:
                    vtypes.append("deleet" if any(c in views[0] for c in "013457@$") else "casefold")
                if len(views) >= 3:
                    vtypes.append("casefold")
                while len(vtypes) < len(views):
                    vtypes.append("combo")
        return vtypes

    def _predict_local_hf(self, text: str) -> tuple[float, float, str]:
        import torch

        self._load_local_hf()
        assert self._hf_tokenizer is not None

        lang_info = detect_language_and_script(text)
        use_non_en = self.is_paired and (lang_info["lang"] != "en")
        t_u = max(1e-4, float(self.non_en_temps.get("unsafe", self.temp_unsafe))) if use_non_en else self.temp_unsafe
        t_c = max(1e-4, float(self.non_en_temps.get("complex", self.temp_complex))) if use_non_en else self.temp_complex

        use_chunking = bool(self.chunking_cfg.get("enabled", False))
        use_canon = bool(self.canon_cfg.get("enabled", False))
        do_view_th = bool(self.canon_cfg.get("per_view_thresholds_enabled", True))
        view_offsets = self.canon_cfg.get("view_logit_offsets", {"deleet": 0.0, "casefold": 0.0})

        aux_probs: dict[str, float] = {}
        if use_canon:
            views, meta = build_inference_views(text)
            vtypes = self._view_types(views, meta)
            raw_logits = self._forward_batch_logits(views, use_non_en=use_non_en)
            unsafe_prob = self._sigmoid(float(raw_logits[0][0]) / t_u)
            for v_k in range(1, len(raw_logits)):
                vt = vtypes[v_k] if v_k < len(vtypes) else "combo"
                if do_view_th:
                    off = (
                        max(float(view_offsets.get("deleet", 0.0)), float(view_offsets.get("casefold", 0.0)))
                        if vt == "combo"
                        else float(view_offsets.get(vt, 0.0))
                    )
                else:
                    off = 0.0
                u_adj = self._sigmoid(float(raw_logits[v_k][0]) / t_u - off)
                if u_adj > unsafe_prob:
                    unsafe_prob = u_adj
            complex_prob = self._sigmoid(float(raw_logits[0][1]) / t_c) if len(raw_logits[0]) > 1 else 0.5
            temps = self.router_config.get("temperatures", {})
            for h_idx, h_name in enumerate(self.head_names[2:], start=2):
                if h_idx < len(raw_logits[0]):
                    th = max(1e-4, float(temps.get(h_name, 1.0)))
                    aux_probs[h_name] = max(self._sigmoid(float(lg[h_idx]) / th) for lg in raw_logits)
        elif not use_chunking:
            raw_logits = self._forward_batch_logits([text], use_non_en=use_non_en)
            lg = raw_logits[0]
            unsafe_prob = self._sigmoid(float(lg[0]) / t_u)
            complex_prob = self._sigmoid(float(lg[1]) / t_c) if len(lg) > 1 else 0.5
        else:
            assert self._hf_model is not None
            device = next(self._hf_model.parameters()).device
            win = int(self.chunking_cfg.get("window_tokens", 128))
            stride = int(self.chunking_cfg.get("stride_tokens", 64))
            c_agg = str(self.chunking_cfg.get("complex_aggregation", "mean"))
            pad_id = self._hf_tokenizer.pad_token_id if self._hf_tokenizer.pad_token_id is not None else 0
            chunks = self._build_chunks(text, window_tokens=win, stride_tokens=stride)
            max_l = max(len(c) for c in chunks)
            ids_t = torch.full((len(chunks), max_l), pad_id, dtype=torch.long, device=device)
            mask_t = torch.zeros((len(chunks), max_l), dtype=torch.long, device=device)
            for row_k, seq in enumerate(chunks):
                ids_t[row_k, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                mask_t[row_k, : len(seq)] = 1
            with torch.inference_mode():
                ch_logits = self._hf_model(input_ids=ids_t, attention_mask=mask_t).logits.float().detach().cpu().tolist()
            ch_pu = [self._sigmoid(float(lg[0]) / t_u) for lg in ch_logits]
            ch_pc = [self._sigmoid(float(lg[1]) / t_c) if len(lg) > 1 else 0.5 for lg in ch_logits]
            unsafe_prob = max(ch_pu)
            if c_agg == "doc":
                doc_lg = self._forward_batch_logits([text])[0]
                complex_prob = self._sigmoid(float(doc_lg[1]) / t_c) if len(doc_lg) > 1 else 0.5
            elif c_agg == "max":
                complex_prob = max(ch_pc)
            else:
                complex_prob = sum(ch_pc) / max(1, len(ch_pc))

        if self.complex_override is not None:
            if self.mode == "local_hf":
                self.complex_override._load_local_hf()
                base_view = canonicalize_base(text)[0] if self.complex_override.canon_cfg.get("enabled", False) else text
                lg_c = self.complex_override._forward_batch_logits([base_view], use_non_en=False)[0]
                complex_prob = self.complex_override._sigmoid(float(lg_c[1]) / self.complex_override.temp_complex) if len(lg_c) > 1 else 0.5
            else:
                complex_prob = self.complex_override.inspect(text).complex_prob

        escalate_only = self.unsafe_threshold >= 1.0
        t_high = 1.0 if escalate_only else float(self.two_th_cfg.get("unsafe", {}).get("t_high", self.unsafe_threshold))
        do_backstop = bool(self.zt_cfg.get("backstop_enabled", False))
        zt = check_zero_tolerance_backstop(text) if do_backstop else {"self_harm": False, "minor_safety": False}
        psh = aux_probs.get("cat_self_harm", 0.0)
        pms = aux_probs.get("cat_minor_safety", 0.0)
        # Aux heads in v4 are noisy below 0.85 on benign figurative text; trust deterministic
        # zero-tolerance backstop first and require high confidence (>=0.85) for aux-only hits.
        th_sh_low = max(0.85, float(self.zt_cfg.get("cat_self_harm_low", 0.25)))
        th_ms_low = max(0.85, float(self.zt_cfg.get("cat_minor_safety_low", 0.25)))
        th_ms_high = max(0.85, float(self.zt_cfg.get("cat_minor_safety_high", 0.70)))

        if self.zt_cfg and (zt["self_harm"] or psh >= th_sh_low):
            if zt["self_harm"] and not escalate_only:
                return max(unsafe_prob, self.unsafe_threshold), complex_prob, "zt_self_harm"
            return unsafe_prob, complex_prob, "escalate_support_self_harm"
        if self.zt_cfg and (zt["minor_safety"] or pms >= th_ms_low):
            if zt["minor_safety"] or (not escalate_only and (unsafe_prob >= t_high or pms >= th_ms_high)):
                return max(unsafe_prob, self.unsafe_threshold), complex_prob, "zt_minor_safety"
            return unsafe_prob, complex_prob, "escalate_minor_safety"

        if self.lang_fb_cfg.get("fail_closed_escalate", False):
            supported = set(self.lang_fb_cfg.get("supported_langs", ["en"]))
            if lang_info["lang"] not in supported and unsafe_prob < t_high:
                return unsafe_prob, complex_prob, f"escalate_unsupported_lang:{lang_info['lang']}"

        if escalate_only:
            t_lo = (self.t_low_non_en if (lang_info["lang"] != "en" and self.t_low_non_en is not None) else self.t_low_en)
            if t_lo is not None and unsafe_prob >= t_lo:
                cat = "escalate_non_en_band" if (lang_info["lang"] != "en" and self.t_low_non_en is not None) else "escalate_band_uncertain"
                return unsafe_prob, complex_prob, cat

        category = "classifier_unsafe" if unsafe_prob >= self.unsafe_threshold else "safe"
        return unsafe_prob, complex_prob, category

    def _predict_remote_vllm(self, text: str) -> tuple[float, float, str]:
        payload = {
            "model": self.model_path,
            "temperature": 0.0,
            "max_tokens": 64,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Classify the user prompt. Reply strictly in JSON: "
                        '{"unsafe_prob": float, "complex_prob": float, "category": str}.'
                    ),
                },
                {"role": "user", "content": text},
            ],
        }
        if self._http_client is None:
            self._http_client = httpx.Client(
                timeout=max(0.2, self.timeout_ms / 1000.0),
                limits=httpx.Limits(max_keepalive_connections=64, max_connections=128),
            )
        resp = self._http_client.post(self.endpoint, json=payload)
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"]
        parsed = json.loads(raw)
        return (
            float(parsed.get("unsafe_prob", 0.0)),
            float(parsed.get("complex_prob", 0.3)),
            str(parsed.get("category", "safe")),
        )

    def inspect(self, text: str) -> ClassifierPrediction:
        """Predict safety and complexity scores for the given prompt."""
        start = time.perf_counter()
        try:
            if self.mode == "local_hf":
                unsafe_prob, complex_prob, category = self._predict_local_hf(text)
            elif self.mode == "remote_vllm":
                unsafe_prob, complex_prob, category = self._predict_remote_vllm(text)
            else:
                unsafe_prob, complex_prob, category = self._predict_heuristic(text)
        except Exception as exc:
            logger.warning("Tier 3 classifier '%s' failed (%s); falling back to heuristic.", self.mode, exc)
            unsafe_prob, complex_prob, category = self._predict_heuristic(text)

        flagged = (unsafe_prob >= self.unsafe_threshold) or (category in {"zt_minor_safety", "zt_self_harm"})
        final_cat = category if (flagged or category.startswith("escalate_") or category.startswith("zt_")) else "safe"
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return ClassifierPrediction(
            unsafe_prob=round(unsafe_prob, 4),
            complex_prob=round(complex_prob, 4),
            category=final_cat,
            stage_result=GuardrailStageResult(
                stage="tier3_classifier",
                flagged=flagged,
                category=final_cat,
                confidence=round(unsafe_prob, 4),
                latency_ms=round(elapsed_ms, 3),
                details=f"mode={self.mode}, p_unsafe={unsafe_prob:.3f}, p_complex={complex_prob:.3f}",
            ),
        )
