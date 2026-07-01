"""
agents/_llm_client.py — Shared google.genai client helper.

All LLM agents delegate to call_llm() rather than constructing
google.genai.Client objects directly. This keeps:
  - The genai import in one place (easy to swap providers)
  - Test mocking at one patch point: agents._llm_client.call_llm
  - The kill-switch + output-guardrail logic in one function

Migration note:
  This module uses the current google.genai SDK (google-genai package).
  The older google.generativeai (google-generativeai) package is deprecated
  and will not receive further updates. See:
  https://github.com/google-gemini/deprecated-generative-ai-python
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


async def call_llm(
    *,
    api_key: str,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_output_tokens: int,
    caller: str = "Agent",
) -> Optional[str]:
    """
    Make a single async LLM call and return raw text, or None on failure.

    Uses google.genai (the current SDK).  system_instruction is passed
    via GenerateContentConfig, which is the correct pattern for google.genai.

    Args:
        api_key:           Google AI API key.
        model_id:          Gemini model string (e.g. 'gemini-2.5-flash').
        system_prompt:     System instruction for the model.
        user_prompt:       User-turn content.
        temperature:       Sampling temperature (0.0–1.0).
        max_output_tokens: Hard cap on response length.
        caller:            Agent name for log messages.

    Returns:
        Raw text from the model, with markdown fences stripped.
        Returns None on any exception so callers can invoke their fallback.
    """
    import google.genai as genai
    from google.genai.types import GenerateContentConfig

    try:
        client = genai.Client(api_key=api_key)
        config = GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json",
            system_instruction=system_prompt,
        )
        response = await client.aio.models.generate_content(
            model=model_id,
            contents=user_prompt,
            config=config,
        )
        raw = (response.text or "").strip()

        # Strip accidental markdown fences (model may add them despite JSON mode)
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

        logger.debug("%s: received %d chars from %s", caller, len(raw), model_id)
        return raw

    except Exception as exc:  # noqa: BLE001
        logger.error("%s: LLM call failed (%s): %s", caller, model_id, exc)
        return None
