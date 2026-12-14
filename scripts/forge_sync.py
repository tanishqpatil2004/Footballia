"""Sync AegisRoute with a running vLLM-Forge server (`http://127.0.0.1:3000`)."""

from __future__ import annotations

import argparse
import asyncio
import json

from aegis_route.config import Settings
from aegis_route.forge_bridge import VllmForgeClient


async def run_sync(forge_url: str, run_preflight: bool) -> None:
    client = VllmForgeClient(base_url=forge_url)
    status = await client.get_status()
    print("=== vLLM-Forge Status ===")
    print(json.dumps(status, indent=2))

    if not status.get("reachable"):
        print(
            "\nTip: Start vLLM-Forge from E:\\vllm-forge via:\n"
            "  python -m uvicorn backend.main:app --host 127.0.0.1 --port 3000"
        )
        return

    if run_preflight:
        print("\n=== Pre-Flight VRAM Check (8GB RTX 4060 Dual-Tier Budget) ===")
        for model_id, util, quant in (
            ("Qwen/Qwen3-0.6B", 0.20, "Auto-Detect from Config"),
            ("Qwen/Qwen3-4B-AWQ", 0.50, "awq"),
        ):
            try:
                est = await client.preflight_estimate(
                    model_id=model_id,
                    gpu_memory_utilization=util,
                    max_model_len=2048,
                    quantization=quant,
                )
                print(json.dumps(est, indent=2))
            except Exception as exc:
                print(f"[WARN] Pre-flight check failed for {model_id}: {exc}")

    runs = await client.list_benchmark_runs()
    print(f"\n=== Saved vLLM-Forge Benchmark Runs ({len(runs)}) ===")
    for run in runs[:5]:
        res = run.get("result", {})
        print(
            f"- {run.get('model_id')} | GPU={run.get('gpu_name')} | "
            f"Peak={res.get('peak_throughput_tok_s')} tok/s | "
            f"Cost=${res.get('cost_per_1m_tokens_usd')}/1M tok"
        )


def main() -> None:
    cfg = Settings()
    parser = argparse.ArgumentParser(description="Check & sync vLLM-Forge status and pre-flight VRAM.")
    parser.add_argument("--forge-url", default=cfg.vllm_forge_url)
    parser.add_argument("--preflight", action="store_true", help="Run /api/inspect + /api/estimate for 0.6B and 4B-AWQ.")
    args = parser.parse_args()
    asyncio.run(run_sync(args.forge_url, args.preflight))


if __name__ == "__main__":
    main()
