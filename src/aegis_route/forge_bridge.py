"""Ecosystem bridge integrating AegisRoute with a running vLLM-Forge instance."""

from __future__ import annotations

from typing import Any

import httpx


def served_model_name(repo_id: str) -> str:
    """Match vLLM-Forge's `_served_name()` convention (strip Hugging Face org prefix)."""
    name = repo_id.strip().split("/")[-1]
    return name or "model"


class VllmForgeClient:
    """Async/sync REST client for vLLM-Forge (`http://127.0.0.1:3000`)."""

    def __init__(self, base_url: str = "http://127.0.0.1:3000", timeout_s: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _build_forge_config(
        self,
        model_id: str,
        gpu_memory_utilization: float = 0.68,
        max_model_len: int = 8192,
        quantization: str = "Auto-Detect from Config",
        local_submode: str = "wsl2",
    ) -> dict[str, Any]:
        return {
            "model": {
                "hf_model_id": model_id,
                "family": "Auto-Detect",
                "enable_reasoning": True,
                "enable_tool_calling": True,
            },
            "context": {
                "max_model_len": max_model_len,
                "target_concurrency": 4,
                "gpu_memory_utilization": gpu_memory_utilization,
                "enable_prefix_caching": True,
                "enable_chunked_prefill": True,
                "enforce_eager": True,
            },
            "quantization": {
                "quantization": quantization,
                "dtype": "auto",
            },
            "execution": {
                "mode": "local",
                "local_submode": local_submode,
            },
        }

    async def get_status(self) -> dict[str, Any]:
        """Query vLLM-Forge `/api/status` and normalize active deployment metadata."""
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.get(f"{self.base_url}/api/status")
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            return {"reachable": False, "base_url": self.base_url, "error": str(exc)}

        cfg_model = (data.get("config") or {}).get("model") or {}
        hf_model_id = str(cfg_model.get("hf_model_id", ""))
        return {
            "reachable": True,
            "base_url": self.base_url,
            "status": data.get("status", "idle"),
            "deployed": bool(data.get("deployed", False)),
            "endpoint_url": data.get("endpoint_url", "http://localhost:8000/v1"),
            "hf_model_id": hf_model_id,
            "served_model_name": served_model_name(hf_model_id) if hf_model_id else None,
            "tool_calling_enabled": bool(cfg_model.get("enable_tool_calling", False)),
        }

    async def preflight_estimate(
        self,
        model_id: str,
        gpu_memory_utilization: float = 0.68,
        max_model_len: int = 8192,
        quantization: str = "Auto-Detect from Config",
    ) -> dict[str, Any]:
        """Run zero-download HF inspect + pre-flight VRAM estimation via vLLM-Forge."""
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            inspect_resp = await client.post(
                f"{self.base_url}/api/inspect",
                json={"model_id": model_id},
            )
            inspect_resp.raise_for_status()
            metadata = inspect_resp.json()

            forge_cfg = self._build_forge_config(
                model_id=model_id,
                gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=max_model_len,
                quantization=quantization,
            )
            est_resp = await client.post(
                f"{self.base_url}/api/estimate",
                json={"config": forge_cfg, "metadata": metadata},
            )
            est_resp.raise_for_status()
            vram = est_resp.json()
            return {
                "model_id": model_id,
                "served_model_name": served_model_name(model_id),
                "vram_status": vram.get("status"),
                "weights_gb": vram.get("weights_gb"),
                "kv_cache_gb": vram.get("kv_cache_gb"),
                "total_gb": vram.get("total_gb"),
                "headroom_gb": vram.get("headroom_gb"),
                "warnings": vram.get("warnings", []),
                "recommendations": vram.get("recommendations", []),
            }

    async def list_benchmark_runs(self) -> list[dict[str, Any]]:
        """Fetch saved raw engine benchmark runs from vLLM-Forge."""
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.get(f"{self.base_url}/api/benchmark/runs")
                resp.raise_for_status()
                return list(resp.json())
        except Exception:
            return []
