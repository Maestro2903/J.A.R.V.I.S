"""Hybrid LLM router — Gemini Flash (cloud) with Qwen (local) fallback.

Connectivity-aware routing:
  1. On startup, probe both backends and cache their status.
  2. Each request tries Gemini first (if available).
  3. On ANY Gemini failure (network, timeout, API error) → instant
     fallback to local Qwen. No user-visible break.
  4. Connectivity is re-checked periodically (not per-request) to
     avoid latency spikes from blocking network probes.

The router exposes the same interface as the old client.py so
jarvis.py doesn't need to know which backend is active.
"""

import asyncio
import time

from loguru import logger

from jarvis.llm import gemini, ollama


# ── Connectivity State ──────────────────────────────────────────────
# Cached so we don't probe the network on every single request.

_gemini_available: bool = False
_ollama_available: bool = False
_last_connectivity_check: float = 0.0
_CONNECTIVITY_CHECK_INTERVAL = 60.0  # Re-check every 60 seconds

# Track consecutive Gemini failures to avoid hammering a dead endpoint
_gemini_fail_count: int = 0
_GEMINI_BACKOFF_THRESHOLD = 3  # After 3 failures, skip Gemini until next check


async def _check_connectivity() -> None:
    """Probe both backends and cache their status.

    Called on startup and periodically (every 60s). The probes
    run concurrently to minimize startup delay.
    """
    global _gemini_available, _ollama_available, _last_connectivity_check
    global _gemini_fail_count

    gemini_ok, ollama_ok = await asyncio.gather(
        gemini.check_available(),
        ollama.check_available(),
    )

    _gemini_available = gemini_ok
    _ollama_available = ollama_ok
    _last_connectivity_check = time.monotonic()

    if gemini_ok:
        _gemini_fail_count = 0  # Reset on successful probe

    # Log status
    g_status = "ONLINE" if gemini_ok else "OFFLINE"
    q_status = "ONLINE" if ollama_ok else "OFFLINE"
    logger.info(f"  🌐 Gemini Flash: {g_status}")
    logger.info(f"  💻 Qwen (local): {q_status}")

    if gemini_ok:
        logger.info("  📡 Primary: Gemini Flash (cloud)")
    elif ollama_ok:
        logger.info("  📡 Primary: Qwen (local fallback)")
    else:
        logger.error("  ❌ No LLM backend available")


async def _maybe_refresh_connectivity() -> None:
    """Re-check connectivity if enough time has passed since last check."""
    elapsed = time.monotonic() - _last_connectivity_check
    if elapsed > _CONNECTIVITY_CHECK_INTERVAL:
        await _check_connectivity()


def _should_try_gemini() -> bool:
    """Decide whether to attempt Gemini based on cached state."""
    if not _gemini_available:
        return False
    if _gemini_fail_count >= _GEMINI_BACKOFF_THRESHOLD:
        return False
    return True


# ── Public API ──────────────────────────────────────────────────────

async def initialize() -> bool:
    """Initialize the router. Call once at startup.

    Probes both backends and returns True if at least one is available.
    """
    await _check_connectivity()
    return _gemini_available or _ollama_available


async def chat_with_tools(messages: list[dict]) -> str:
    """Route a tool-enabled chat to the best available backend.

    Tries Gemini first (cloud, faster, smarter). On any failure,
    instantly falls back to Qwen (local). The switch is invisible
    to the caller.

    Args:
        messages: Conversation in OpenAI format.

    Returns:
        Final text response from whichever backend succeeded.
    """
    global _gemini_fail_count

    await _maybe_refresh_connectivity()

    # ── Try Gemini (cloud) ──
    if _should_try_gemini():
        try:
            logger.debug("📡 Routing to Gemini Flash")
            result = await gemini.chat_with_tools(messages)
            _gemini_fail_count = 0  # Reset on success
            logger.debug("📡 Gemini responded successfully")
            return result
        except Exception as e:
            _gemini_fail_count += 1
            logger.warning(
                f"⚠️ Gemini failed (attempt {_gemini_fail_count}): {e}. "
                f"Falling back to Qwen."
            )

    # ── Fallback to Qwen (local) ──
    if _ollama_available:
        try:
            logger.debug("💻 Routing to Qwen (local)")
            result = await ollama.chat_with_tools(messages)
            return result
        except Exception as e:
            logger.error(f"❌ Qwen also failed: {e}")
            return "Both systems are offline, Boss. Working on finding out why."

    return "All backends offline, Boss. Check Ollama and network status."


def get_active_backend() -> str:
    """Return which backend would be used for the next request."""
    if _should_try_gemini():
        return "gemini"
    if _ollama_available:
        return "qwen"
    return "none"
