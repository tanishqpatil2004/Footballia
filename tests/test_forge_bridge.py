"""Unit tests for the vLLM-Forge ecosystem bridge."""

from aegis_route.forge_bridge import VllmForgeClient, served_model_name


def test_served_model_name_matches_vllm_forge_convention() -> None:
    assert served_model_name("Qwen/Qwen3-0.6B") == "Qwen3-0.6B"
    assert served_model_name("Qwen/Qwen3-4B-AWQ") == "Qwen3-4B-AWQ"
    assert served_model_name("Qwen3-0.6B") == "Qwen3-0.6B"


def test_forge_config_payload_enables_tool_calling_and_8gb_flags() -> None:
    client = VllmForgeClient(base_url="http://127.0.0.1:3000")
    cfg = client._build_forge_config(
        model_id="Qwen/Qwen3-4B-AWQ",
        gpu_memory_utilization=0.50,
        max_model_len=2048,
        quantization="awq",
    )
    assert cfg["model"]["hf_model_id"] == "Qwen/Qwen3-4B-AWQ"
    assert cfg["model"]["enable_tool_calling"] is True
    assert cfg["context"]["gpu_memory_utilization"] == 0.50
    assert cfg["context"]["max_model_len"] == 2048
    assert cfg["quantization"]["quantization"] == "awq"
