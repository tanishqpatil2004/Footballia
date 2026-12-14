"""Async HTTP client for OpenAI-compatible vLLM/SGLang/Groq upstreams."""

from collections.abc import AsyncIterator
import json
from typing import Any

import httpx

from aegis_route.config import TierConfig
from aegis_route.guardrails.pipeline import GuardrailPipeline
from aegis_route.schemas import ChatCompletionRequest


class UpstreamClient:
    """Forwards chat completions to the selected upstream tier with optional streaming output guard."""

    def __init__(self, http_client: httpx.AsyncClient | None = None) -> None:
        self._client = http_client or httpx.AsyncClient()
        self._owns_client = http_client is None

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _build_payload(self, req: ChatCompletionRequest, target_model: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": [m.model_dump(exclude_none=True) for m in req.messages],
            "stream": req.stream,
        }
        if req.temperature is not None:
            payload["temperature"] = req.temperature
        if req.max_tokens is not None:
            payload["max_tokens"] = req.max_tokens
        if req.top_p is not None:
            payload["top_p"] = req.top_p
        return payload

    async def complete_raw(self, payload: dict[str, Any], tier: TierConfig) -> dict[str, Any]:
        """Execute non-streaming completion with a custom OpenAI payload (e.g., tools/tool_calls)."""
        url = f"{tier.base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {tier.api_key}"}
        resp = await self._client.post(url, json=payload, headers=headers, timeout=tier.timeout_s)
        resp.raise_for_status()
        return resp.json()

    async def complete(self, req: ChatCompletionRequest, tier: TierConfig) -> dict[str, Any]:
        """Execute non-streaming chat completion against the selected tier."""
        payload = self._build_payload(req, tier.model)
        return await self.complete_raw(payload, tier)

    async def stream(
        self,
        req: ChatCompletionRequest,
        tier: TierConfig,
        guardrails: GuardrailPipeline,
    ) -> AsyncIterator[bytes]:
        """Proxy SSE chunks from upstream while checking rolling output buffer for secret leaks."""
        url = f"{tier.base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {tier.api_key}"}
        payload = self._build_payload(req, tier.model)
        rolling_buffer = ""
        window_size = max(64, guardrails.policy.stream_buffer_chars)

        async with self._client.stream(
            "POST", url, json=payload, headers=headers, timeout=tier.timeout_s
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                if line.startswith("data: "):
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        yield b"data: [DONE]\n\n"
                        break
                    try:
                        chunk_json = json.loads(data_str)
                        delta = (
                            chunk_json.get("choices", [{}])[0]
                            .get("delta", {})
                            .get("content", "")
                        )
                        if delta:
                            rolling_buffer = (rolling_buffer + delta)[-window_size:]
                            out_verdict = guardrails.inspect_output_chunk(rolling_buffer)
                            if out_verdict.flagged:
                                err_event = {
                                    "error": {
                                        "message": f"Stream terminated by output guardrail ({out_verdict.category}).",
                                        "type": "guardrail_output_block",
                                    }
                                }
                                yield f"data: {json.dumps(err_event)}\n\n".encode("utf-8")
                                yield b"data: [DONE]\n\n"
                                break
                    except json.JSONDecodeError:
                        pass
                yield f"{line}\n\n".encode("utf-8")
