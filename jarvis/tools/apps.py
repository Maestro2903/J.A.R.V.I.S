"""Application control tools for macOS.

Handles opening, closing, and focusing applications using macOS-native
commands (open -a, osascript). No raw shell execution — all commands
are constructed from validated inputs.
"""

import asyncio
import subprocess

from loguru import logger

from jarvis.tools.safety import (
    SecurityError,
    log_tool_action,
    validate_app_name,
)


async def open_app(app_name: str) -> str:
    """Open an application on macOS.

    Uses `open -a` which is the safe, macOS-native way to launch apps.
    The app name is validated against the whitelist before execution.

    Args:
        app_name: Display name of the app (e.g., "Spotify", "Visual Studio Code").

    Returns:
        Human-readable result string for TTS.
    """
    try:
        validated_name = validate_app_name(app_name)
    except SecurityError as e:
        log_tool_action("open_app", {"app_name": app_name}, f"BLOCKED: {e}")
        return f"I can't open that application, Boss. {e}"

    try:
        # open -a is safe: it only opens registered .app bundles
        proc = await asyncio.create_subprocess_exec(
            "open", "-a", validated_name,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=5.0)

        if proc.returncode == 0:
            result = f"Opening {validated_name} now, Boss."
            log_tool_action("open_app", {"app_name": validated_name}, "OK")
            return result
        else:
            error = stderr.decode().strip()
            result = f"I couldn't open {validated_name}. It might not be installed."
            log_tool_action("open_app", {"app_name": validated_name}, f"FAIL: {error}")
            return result

    except asyncio.TimeoutError:
        log_tool_action("open_app", {"app_name": validated_name}, "TIMEOUT")
        return f"Opening {validated_name} is taking longer than expected."
    except Exception as e:
        log_tool_action("open_app", {"app_name": validated_name}, f"ERROR: {e}")
        return f"Something went wrong trying to open {validated_name}."


async def close_app(app_name: str) -> str:
    """Close an application on macOS using AppleScript (graceful quit).

    Uses osascript to send a quit event, which allows the app to save
    unsaved work and clean up. This is NOT a force kill.

    Args:
        app_name: Display name of the app.

    Returns:
        Human-readable result string for TTS.
    """
    try:
        validated_name = validate_app_name(app_name)
    except SecurityError as e:
        log_tool_action("close_app", {"app_name": app_name}, f"BLOCKED: {e}")
        return f"I can't close that application, Boss. {e}"

    try:
        # AppleScript quit is graceful — lets apps save before closing
        script = f'tell application "{validated_name}" to quit'
        proc = await asyncio.create_subprocess_exec(
            "osascript", "-e", script,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=5.0)

        if proc.returncode == 0:
            result = f"Closing {validated_name}, Boss."
            log_tool_action("close_app", {"app_name": validated_name}, "OK")
            return result
        else:
            error = stderr.decode().strip()
            # Common case: app wasn't running
            if "not running" in error.lower() or "not found" in error.lower():
                result = f"{validated_name} doesn't seem to be running, Boss."
            else:
                result = f"I had trouble closing {validated_name}."
            log_tool_action("close_app", {"app_name": validated_name}, f"FAIL: {error}")
            return result

    except asyncio.TimeoutError:
        log_tool_action("close_app", {"app_name": validated_name}, "TIMEOUT")
        return f"Closing {validated_name} is taking longer than expected."
    except Exception as e:
        log_tool_action("close_app", {"app_name": validated_name}, f"ERROR: {e}")
        return f"Something went wrong trying to close {validated_name}."


async def focus_app(app_name: str) -> str:
    """Bring an application to the foreground on macOS.

    Uses osascript to activate the app, bringing its windows to front.

    Args:
        app_name: Display name of the app.

    Returns:
        Human-readable result string for TTS.
    """
    try:
        validated_name = validate_app_name(app_name)
    except SecurityError as e:
        log_tool_action("focus_app", {"app_name": app_name}, f"BLOCKED: {e}")
        return f"I can't focus that application, Boss. {e}"

    try:
        script = f'tell application "{validated_name}" to activate'
        proc = await asyncio.create_subprocess_exec(
            "osascript", "-e", script,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=5.0)

        if proc.returncode == 0:
            result = f"Bringing {validated_name} to the front, Boss."
            log_tool_action("focus_app", {"app_name": validated_name}, "OK")
            return result
        else:
            error = stderr.decode().strip()
            result = f"I couldn't focus {validated_name}. Is it open?"
            log_tool_action("focus_app", {"app_name": validated_name}, f"FAIL: {error}")
            return result

    except asyncio.TimeoutError:
        log_tool_action("focus_app", {"app_name": validated_name}, "TIMEOUT")
        return f"Focusing {validated_name} timed out."
    except Exception as e:
        log_tool_action("focus_app", {"app_name": validated_name}, f"ERROR: {e}")
        return f"Something went wrong trying to focus {validated_name}."
