"""Unified LLM client — delegates to the hybrid router.

This module is the ONLY entry point for LLM calls from jarvis.py.
It abstracts away whether Gemini (cloud) or Qwen (local) is handling
the request. The router makes the routing decision transparently.

Public API:
  - check_backends()     → probe and log backend status
  - chat_with_tools()    → tool-enabled chat (routed automatically)
  - get_active_backend() → which backend is currently active
"""

from loguru import logger

from jarvis.llm.router import (
    initialize as _router_init,
    chat_with_tools as _router_chat,
    get_active_backend,
)


async def check_backends() -> bool:
    """Initialize the LLM router and check backend availability.

    Probes Gemini (cloud) and Qwen (local) concurrently.
    Returns True if at least one backend is available.

    Call this once during startup.
    """
    logger.info("  🔍 Checking LLM backends...")
    available = await _router_init()
    if not available:
        logger.error("  ❌ No LLM backend available")
    return available


async def chat_with_tools(messages: list[dict]) -> str:
    """Send messages to the best available LLM with tool support.

    Automatically routes to Gemini (cloud) or Qwen (local).
    Falls back seamlessly on any failure.

    Args:
        messages: Conversation in OpenAI format.

    Returns:
        Final text response from the LLM.
    """
    return await _router_chat(messages)
