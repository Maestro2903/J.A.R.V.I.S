"""Ollama (Qwen) local LLM backend.

Handles chat completions and tool calling via Ollama's REST API.
This is the LOCAL fallback — always available, no internet required.

Used directly by the router when Gemini is unavailable.
"""

import json
from typing import Any, AsyncGenerator

import aiohttp
from loguru import logger

from jarvis.tools.registry import execute_tool, get_tool_definitions


OLLAMA_BASE = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:3b"


async def check_available() -> bool:
    """Check if Ollama is running and the model is loaded."""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"{OLLAMA_BASE}/api/tags",
                timeout=aiohttp.ClientTimeout(total=3),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    models = [m["name"] for m in data.get("models", [])]
                    if DEFAULT_MODEL in models:
                        return True
                    logger.error(f"Qwen model {DEFAULT_MODEL} not found. Available: {models}")
                    return False
    except Exception as e:
        logger.error(f"Ollama not reachable: {e}")
        return False


async def chat_with_tools(
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    max_tool_rounds: int = 3,
) -> str:
    """Send messages to Ollama with tool definitions, handle tool calls.

    Non-streaming. Handles the full tool-call -> execute -> re-prompt loop.

    Returns the final text response after any tool executions.
    """
    tools = get_tool_definitions()

    content = ""
    for round_num in range(max_tool_rounds):
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "tools": tools,
            "options": {
                "temperature": 0.3,
                "top_p": 0.9,
                "num_predict": 300,
            },
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{OLLAMA_BASE}/api/chat",
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as resp:
                    data = await resp.json()
        except Exception as e:
            logger.error(f"Ollama request error: {e}")
            raise  # Let the router handle fallback

        message = data.get("message", {})
        content = message.get("content", "")
        tool_calls = message.get("tool_calls")

        if not tool_calls:
            if content:
                return content.strip()
            return "Insufficient data to respond, Boss."

        # Tool call detected — execute and loop
        messages.append(message)

        for tc in tool_calls:
            func = tc.get("function", {})
            tool_name = func.get("name", "unknown")
            try:
                arguments = func.get("arguments", {})
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
            except (json.JSONDecodeError, TypeError):
                arguments = {}

            logger.info(f"🔧 Qwen tool call: {tool_name}({arguments})")
            result = await execute_tool(tool_name, arguments)
            logger.info(f"🔧 Tool result: {result}")

            messages.append({"role": "tool", "content": result})

    logger.warning(f"Hit max tool rounds ({max_tool_rounds})")
    return content.strip() if content else "Actions executed, Boss."


async def chat_stream(
    messages: list[dict],
    model: str = DEFAULT_MODEL,
) -> AsyncGenerator[str, None]:
    """Stream chat completions from Ollama."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": 0.7,
            "top_p": 0.9,
            "num_predict": 200,
        },
    }

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{OLLAMA_BASE}/api/chat",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                async for line in resp.content:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        chunk = data.get("message", {}).get("content", "")
                        if chunk:
                            yield chunk
                        if data.get("done", False):
                            return
                    except json.JSONDecodeError:
                        continue
    except Exception as e:
        logger.error(f"Ollama stream error: {e}")
        raise
