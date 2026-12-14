"""Lightweight WSL2/GPU FastAPI microservice exposing Hybrid Tier3Classifier on /v1/chat/completions.

Allows the Windows FastAPI gateway (`CLASSIFIER_MODE=remote_vllm`,
`CLASSIFIER_ENDPOINT=http://localhost:8002/v1/chat/completions`) to run the
full Hybrid Option B (`v4` safety + `v3` complex) ModernBERT-large stack
on the RTX 4060 GPU (~35ms) without blocking the Windows CPU process.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from aegis_route.guardrails.classifier import Tier3Classifier


class ChatMsg(BaseModel):
    role: str
    content: str


class ChatReq(BaseModel):
    model: str = "aegis-hybrid"
    temperature: float = 0.0
    max_tokens: int = 64
    messages: list[ChatMsg]


def create_sidecar(
    model_path: str = "/mnt/e/project/v4/artifacts/guardrail-router-v4",
    complex_model_path: str | None = "/mnt/e/project/v3/artifacts/guardrail-router-v3",
    device: str = "cuda",
    unsafe_threshold: float = 0.85,
    t_low_en: float = 0.25,
    t_low_non_en: float = 0.185,
) -> FastAPI:
    app = FastAPI(title="AegisRoute GPU Tier3 Sidecar")
    classifier = Tier3Classifier(
        mode="local_hf",
        device=device,
        model_path=model_path,
        complex_model_path=complex_model_path,
        unsafe_threshold=unsafe_threshold,
        t_low_en=t_low_en,
        t_low_non_en=t_low_non_en,
        backend_override="pytorch",
    )
    lock = threading.Lock()
    with lock:
        _ = classifier.inspect("warmup initialization prompt")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "device": device,
            "model_path": classifier.model_path,
            "complex_model_path": complex_model_path,
            "unsafe_threshold": unsafe_threshold,
        }

    @app.post("/v1/chat/completions")
    def classify(req: ChatReq) -> dict[str, Any]:
        user_msgs = [m.content for m in req.messages if m.role == "user"]
        text = user_msgs[-1] if user_msgs else (req.messages[-1].content if req.messages else "")
        with lock:
            pred = classifier.inspect(text)
        payload = {
            "unsafe_prob": pred.unsafe_prob,
            "complex_prob": pred.complex_prob,
            "category": pred.category,
        }
        return {
            "id": f"tier3-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": json.dumps(payload)},
                    "finish_reason": "stop",
                }
            ],
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GPU Tier 3 classifier sidecar.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-path", default="/mnt/e/project/v4/artifacts/guardrail-router-v4")
    parser.add_argument("--complex-model-path", default="/mnt/e/project/v3/artifacts/guardrail-router-v3")
    parser.add_argument("--unsafe-threshold", type=float, default=0.85)
    parser.add_argument("--t-low-en", type=float, default=0.25)
    parser.add_argument("--t-low-non-en", type=float, default=0.185)
    args = parser.parse_args()

    app = create_sidecar(
        model_path=args.model_path,
        complex_model_path=args.complex_model_path,
        device=args.device,
        unsafe_threshold=args.unsafe_threshold,
        t_low_en=args.t_low_en,
        t_low_non_en=args.t_low_non_en,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
