"""Gemini Flash cloud LLM backend.

Handles chat completions and tool calling via Google's Generative
Language REST API. This is the PRIMARY model — faster and smarter
than the local Qwen fallback.

API: POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent
Auth: x-goog-api-key header

Tool calling uses Gemini's native functionDeclarations format.
Messages are converted from OpenAI format to Gemini format on the fly.
"""

import json
import os
from typing import Any

import aiohttp
from loguru import logger

from jarvis.tools.registry import execute_tool, get_tool_definitions


GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_MODEL = "gemini-2.0-flash"


def _get_api_key() -> str | None:
    """Get Gemini API key from environment."""
    return os.environ.get("GEMINI_API_KEY")


# ── Format Conversion ───────────────────────────────────────────────
# Ollama/OpenAI format uses {"role": "user", "content": "..."}
# Gemini format uses {"role": "user", "parts": [{"text": "..."}]}

def _to_gemini_messages(messages: list[dict]) -> tuple[list[dict], dict | None]:
    """Convert OpenAI-format messages to Gemini format.

    Extracts the system prompt separately (Gemini uses systemInstruction).
    Converts user/assistant/tool messages to Gemini's parts format.

    Returns:
        Tuple of (contents list, system_instruction dict or None)
    """
    system_instruction = None
    contents = []

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")

        if role == "system":
            system_instruction = {"parts": [{"text": content}]}
            continue

        if role == "assistant":
            gemini_role = "model"
        elif role == "tool":
            # Tool results go back as user messages with functionResponse
            # For simplicity in non-tool-call mode, we embed as user context
            contents.append({
                "role": "user",
                "parts": [{"text": f"[Tool result]: {content}"}],
            })
            continue
        else:
            gemini_role = "user"

        if content:
            contents.append({
                "role": gemini_role,
                "parts": [{"text": content}],
            })

    return contents, system_instruction


def _to_gemini_tools() -> list[dict]:
    """Convert OpenAI-format tool definitions to Gemini's functionDeclarations.

    OpenAI format:
        {"type": "function", "function": {"name": ..., "parameters": ...}}

    Gemini format:
        {"functionDeclarations": [{"name": ..., "parameters": ...}]}

    Gemini requires parameter types in UPPERCASE (STRING, OBJECT, etc.)
    """
    openai_tools = get_tool_definitions()
    declarations = []

    for tool in openai_tools:
        func = tool.get("function", {})
        params = func.get("parameters", {})

        # Convert types to uppercase for Gemini
        gemini_params = _uppercase_types(params)

        declarations.append({
            "name": func["name"],
            "description": func.get("description", ""),
            "parameters": gemini_params,
        })

    return [{"functionDeclarations": declarations}]


def _uppercase_types(schema: dict) -> dict:
    """Recursively convert JSON Schema type fields to UPPERCASE for Gemini."""
    result = {}
    for key, value in schema.items():
        if key == "type" and isinstance(value, str):
            result[key] = value.upper()
        elif isinstance(value, dict):
            result[key] = _uppercase_types(value)
        elif isinstance(value, list):
            result[key] = [
                _uppercase_types(item) if isinstance(item, dict) else item
                for item in value
            ]
        else:
            result[key] = value
    return result


# ── API Calls ────────────────────────────────────────────────────────

async def check_available() -> bool:
    """Quick connectivity check to Gemini API.

    Sends a minimal request to verify the API key works and the
    endpoint is reachable. Times out after 3 seconds.
    """
    api_key = _get_api_key()
    if not api_key:
        logger.debug("No GEMINI_API_KEY set")
        return False

    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"{GEMINI_BASE}/models/{GEMINI_MODEL}",
                headers={"x-goog-api-key": api_key},
                timeout=aiohttp.ClientTimeout(total=3),
            ) as resp:
                return resp.status == 200
    except Exception:
        return False


async def chat_with_tools(
    messages: list[dict],
    max_tool_rounds: int = 3,
) -> str:
    """Send messages to Gemini with tool definitions, handle tool calls.

    Converts from OpenAI message format to Gemini format internally.
    Handles the tool-call -> execute -> re-prompt loop.

    Raises on any failure so the router can fallback to Qwen.
    """
    api_key = _get_api_key()
    if not api_key:
        raise ConnectionError("No GEMINI_API_KEY configured")

    contents, system_instruction = _to_gemini_messages(messages)
    gemini_tools = _to_gemini_tools()

    content = ""
    for round_num in range(max_tool_rounds):
        payload: dict[str, Any] = {
            "contents": contents,
            "tools": gemini_tools,
            "generationConfig": {
                "temperature": 0.3,
                "maxOutputTokens": 300,
            },
        }
        if system_instruction:
            payload["systemInstruction"] = system_instruction

        url = f"{GEMINI_BASE}/models/{GEMINI_MODEL}:generateContent"

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    url,
                    headers={
                        "x-goog-api-key": api_key,
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=15),
                ) as resp:
                    if resp.status != 200:
                        error_text = await resp.text()
                        raise ConnectionError(
                            f"Gemini API returned {resp.status}: {error_text[:200]}"
                        )
                    data = await resp.json()

        except aiohttp.ClientError as e:
            raise ConnectionError(f"Gemini network error: {e}")
        except TimeoutError:
            raise ConnectionError("Gemini API timeout")

        # Parse response
        candidates = data.get("candidates", [])
        if not candidates:
            raise ValueError("Gemini returned no candidates")

        parts = candidates[0].get("content", {}).get("parts", [])
        if not parts:
            raise ValueError("Gemini returned empty parts")

        # Check for function calls
        function_calls = [p for p in parts if "functionCall" in p]
        text_parts = [p.get("text", "") for p in parts if "text" in p]

        if not function_calls:
            # Pure text response
            content = " ".join(text_parts).strip()
            if content:
                return content
            return "Insufficient data to respond, Boss."

        # Function call detected — execute and loop
        # Add model response to contents
        contents.append({
            "role": "model",
            "parts": parts,
        })

        function_responses = []
        for fc_part in function_calls:
            fc = fc_part["functionCall"]
            tool_name = fc.get("name", "unknown")
            arguments = fc.get("args", {})

            logger.info(f"🔧 Gemini tool call: {tool_name}({arguments})")
            result = await execute_tool(tool_name, arguments)
            logger.info(f"🔧 Tool result: {result}")

            function_responses.append({
                "functionResponse": {
                    "name": tool_name,
                    "response": {"result": result},
                }
            })

        # Send function responses back
        contents.append({
            "role": "user",
            "parts": function_responses,
        })

    logger.warning(f"Hit max tool rounds ({max_tool_rounds})")
    return content.strip() if content else "Actions executed, Boss."
