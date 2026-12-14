"""PydanticAI typed agent runner targeting the routed vLLM / Ollama OpenAI endpoint."""

from __future__ import annotations

import json
import logging

from pydantic import BaseModel

from aegis_route.config import TierConfig
from aegis_route.router.upstream_client import UpstreamClient
from aegis_route.schemas import ChatCompletionRequest, ChatMessage

logger = logging.getLogger(__name__)


class PydanticAIStructuredRunner:
    """Executes schema-enforced completions using `pydantic_ai.Agent` with retry fallback."""

    def __init__(self, enabled: bool = True, max_retries: int = 2) -> None:
        self.enabled = enabled
        self.max_retries = max_retries

    async def run(
        self,
        prompt: str,
        schema_cls: type[BaseModel],
        tier: TierConfig,
        upstream: UpstreamClient,
        temperature: float = 0.1,
    ) -> tuple[str, str]:
        """Run structured extraction via PydanticAI Agent, returning (raw_json_str, engine_used)."""
        if self.enabled:
            try:
                from pydantic_ai import Agent
                import pydantic_ai.models.openai as pai_openai
                from pydantic_ai.providers.openai import OpenAIProvider

                model_cls = getattr(pai_openai, "OpenAIChatModel", None) or getattr(pai_openai, "OpenAIModel")
                model = model_cls(
                    tier.model,
                    provider=OpenAIProvider(base_url=tier.base_url, api_key=tier.api_key),
                )
                agent = Agent(
                    model,
                    output_type=schema_cls,
                    retries=self.max_retries,
                    system_prompt=(
                        "Return ONLY valid JSON matching the requested schema. "
                        "Do not include markdown fences or commentary."
                    ),
                )
                result = await agent.run(prompt)
                return result.output.model_dump_json(), "pydantic_ai"
            except ImportError:
                logger.debug("pydantic-ai not installed; using direct JSON-schema prompt fallback.")
            except Exception as exc:
                logger.warning("PydanticAI runner error (%s); falling back to direct upstream call.", exc)

        schema_json = json.dumps(schema_cls.model_json_schema())
        fallback_req = ChatCompletionRequest(
            model=tier.model,
            temperature=temperature,
            messages=[
                ChatMessage(
                    role="system",
                    content=(
                        "You must respond strictly with raw JSON conforming to this JSON Schema: "
                        f"{schema_json}"
                    ),
                ),
                ChatMessage(role="user", content=prompt),
            ],
        )
        raw_resp = await upstream.complete(fallback_req, tier)
        content = raw_resp["choices"][0]["message"]["content"]
        return content, "upstream_json_fallback"
