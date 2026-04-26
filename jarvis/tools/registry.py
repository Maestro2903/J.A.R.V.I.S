"""Tool registry and executor for JARVIS.

Central registry that maps tool names to:
  1. Their async handler function
  2. Their JSON schema (for LLM function calling)

The executor validates arguments, runs the tool, and returns results.
This is the only entry point for tool execution — no tool runs without
going through this layer.
"""

import json
from typing import Any, Callable, Awaitable

from loguru import logger

from jarvis.tools.apps import close_app, focus_app, open_app
from jarvis.tools.filesystem import (
    create_file,
    create_folder,
    list_directory,
    write_file,
)


# ── Tool Schema Definitions ─────────────────────────────────────────
# These schemas tell the LLM what tools are available and what
# arguments they accept. They follow the OpenAI function calling
# format which Ollama also supports.

TOOL_DEFINITIONS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "open_app",
            "description": (
                "Open an application on macOS. Use this when the user asks "
                "to open, launch, or start an application."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "app_name": {
                        "type": "string",
                        "description": (
                            "The name of the application to open. "
                            "Use the display name (e.g., 'Spotify', 'Visual Studio Code', "
                            "'Google Chrome', 'Safari', 'Terminal')."
                        ),
                    },
                },
                "required": ["app_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "close_app",
            "description": (
                "Close/quit an application on macOS. Use this when the user "
                "asks to close, quit, or stop an application."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "app_name": {
                        "type": "string",
                        "description": "The name of the application to close.",
                    },
                },
                "required": ["app_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "focus_app",
            "description": (
                "Bring an application to the foreground. Use this when the "
                "user asks to switch to, focus, or show an application."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "app_name": {
                        "type": "string",
                        "description": "The name of the application to bring to front.",
                    },
                },
                "required": ["app_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_folder",
            "description": (
                "Create a new folder/directory. Use this when the user asks to "
                "create, make, or set up a folder or directory. If the user "
                "doesn't specify a full path, ask where they want it created."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Full path for the new folder. Use ~ for home directory. "
                            "Example: '~/Documents/Projects' or '~/Desktop/NewFolder'"
                        ),
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_file",
            "description": (
                "Create a new file with optional content. Use this when the "
                "user asks to create a file. If they don't specify a full path "
                "or filename, ask for clarification."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Full path for the new file including extension. "
                            "Example: '~/Documents/notes.txt' or '~/Desktop/script.py'"
                        ),
                    },
                    "content": {
                        "type": "string",
                        "description": (
                            "Optional text content to write into the file. "
                            "Leave empty for an empty file."
                        ),
                        "default": "",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Write/overwrite content to an existing file. Use this when "
                "the user asks to update, edit, or write to a file that "
                "already exists."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Full path to the existing file.",
                    },
                    "content": {
                        "type": "string",
                        "description": "The text content to write to the file.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": (
                "List the contents of a directory. Use this when the user "
                "asks what's in a folder, to show files, or to browse a "
                "directory."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Path to the directory to list. "
                            "Example: '~/Documents' or '~/Desktop'"
                        ),
                    },
                },
                "required": ["path"],
            },
        },
    },
]


# ── Handler Registry ────────────────────────────────────────────────
# Maps tool names to their async handler functions.
# All handlers have the signature: async def handler(**kwargs) -> str

_TOOL_HANDLERS: dict[str, Callable[..., Awaitable[str]]] = {
    "open_app": open_app,
    "close_app": close_app,
    "focus_app": focus_app,
    "create_folder": create_folder,
    "create_file": create_file,
    "write_file": write_file,
    "list_directory": list_directory,
}


def get_tool_names() -> list[str]:
    """Return list of all registered tool names."""
    return list(_TOOL_HANDLERS.keys())


def get_tool_definitions() -> list[dict]:
    """Return tool schemas for LLM function calling."""
    return TOOL_DEFINITIONS


async def execute_tool(tool_name: str, arguments: dict[str, Any]) -> str:
    """Execute a tool by name with the given arguments.

    This is the ONLY entry point for tool execution. It:
    1. Validates the tool name exists in the registry
    2. Calls the handler with the arguments
    3. Returns the result string (or error message)

    Args:
        tool_name: Name of the tool to execute.
        arguments: Dictionary of arguments for the tool.

    Returns:
        Human-readable result string (ready for TTS).
    """
    handler = _TOOL_HANDLERS.get(tool_name)
    if not handler:
        logger.warning(f"⚠️ Unknown tool requested: {tool_name}")
        return f"No tool called {tool_name} in the system, Boss."

    try:
        logger.info(f"🔧 Executing tool: {tool_name}({arguments})")
        result = await handler(**arguments)
        return result
    except TypeError as e:
        # Wrong arguments passed to the handler
        logger.error(f"❌ Tool {tool_name} argument error: {e}")
        return f"Parameter mismatch on that tool call. Rephrase, Boss."
    except Exception as e:
        logger.error(f"❌ Tool {tool_name} execution error: {e}")
        return f"Tool execution failed, Boss."
