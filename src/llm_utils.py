from __future__ import annotations

import json
import re
from typing import Any, Optional, Type, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel

from src.config import get_config, get_groq_api_key, get_safe_logger

logger = get_safe_logger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)


def get_groq_llm(
    model: Optional[str] = None,
    temperature: float = 0.2,
    api_key: Optional[str] = None,
    max_tokens: int = 2048,
) -> ChatGroq:
    """Create a ChatGroq instance from session override or environment variable."""
    cfg = get_config()
    resolved_key = get_groq_api_key(api_key)
    if not resolved_key:
        raise ValueError(
            "GROQ_API_KEY not found. Set it in .env or enter a session key in Settings."
        )
    return ChatGroq(
        model=model or cfg.default_model,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=resolved_key,
    )


def extract_json_payload(raw_text: str) -> Any:
    """Extract a JSON object or array from an LLM string response."""
    cleaned = (raw_text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    obj_match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
    if obj_match:
        return json.loads(obj_match.group(1))
    raise ValueError("LLM response did not contain valid JSON.")


def invoke_structured_json(
    llm: ChatGroq,
    system_prompt: str,
    user_prompt: str,
    schema_cls: Type[TModel],
) -> TModel:
    """Invoke ChatGroq and parse output into a Pydantic schema with JSON fallback."""
    try:
        structured = llm.with_structured_output(schema_cls)
        result = structured.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        if isinstance(result, schema_cls):
            return result
        if isinstance(result, dict):
            return schema_cls.model_validate(result)
    except Exception as exc:
        logger.info(
            "Structured output fallback for %s (%s)",
            schema_cls.__name__,
            type(exc).__name__,
        )

    schema_hint = json.dumps(schema_cls.model_json_schema(), indent=2)
    fallback_prompt = (
        f"{user_prompt}\n\n"
        "Return ONLY valid JSON matching this JSON schema (no markdown commentary):\n"
        f"{schema_hint}"
    )
    response = llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=fallback_prompt)]
    )
    content = response.content if hasattr(response, "content") else str(response)
    parsed = extract_json_payload(str(content))
    return schema_cls.model_validate(parsed)
