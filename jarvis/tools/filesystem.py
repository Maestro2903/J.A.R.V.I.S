"""File system tools for JARVIS.

Handles folder creation, file creation, and file writing with full
path validation and security enforcement. All operations go through
the safety layer — no raw os.system() or subprocess calls.
"""

import os
from pathlib import Path

from loguru import logger

from jarvis.tools.safety import (
    SecurityError,
    log_tool_action,
    resolve_path,
    validate_content_size,
    validate_file_extension,
    validate_path,
)


async def create_folder(path: str) -> str:
    """Create a folder (and any parent directories) at the given path.

    Args:
        path: Absolute or ~-relative path for the new folder.
              e.g., "~/Documents/Projects" or "/Users/shreeshanthr/Desktop/test"

    Returns:
        Human-readable result string for TTS.
    """
    try:
        resolved = resolve_path(path)
        validate_path(resolved)
    except SecurityError as e:
        log_tool_action("create_folder", {"path": path}, f"BLOCKED: {e}")
        return f"I can't create a folder there, Boss. {e}"

    try:
        if resolved.exists():
            if resolved.is_dir():
                result = f"That folder already exists, Boss. {resolved.name} is ready to use."
                log_tool_action("create_folder", {"path": str(resolved)}, "ALREADY_EXISTS")
                return result
            else:
                result = f"A file already exists at that path, Boss. I can't create a folder there."
                log_tool_action("create_folder", {"path": str(resolved)}, "FILE_CONFLICT")
                return result

        resolved.mkdir(parents=True, exist_ok=True)
        result = f"Done, Boss. Created folder {resolved.name} at {resolved.parent}."
        log_tool_action("create_folder", {"path": str(resolved)}, "OK")
        return result

    except PermissionError:
        log_tool_action("create_folder", {"path": str(resolved)}, "PERMISSION_DENIED")
        return f"I don't have permission to create folders there, Boss."
    except Exception as e:
        log_tool_action("create_folder", {"path": str(resolved)}, f"ERROR: {e}")
        return f"Something went wrong creating that folder, Boss."


async def create_file(path: str, content: str = "") -> str:
    """Create a new file with optional content.

    The file extension is validated against the allowed list.
    Parent directories are created automatically if they don't exist.

    Args:
        path: Absolute or ~-relative path for the new file.
        content: Optional text content to write into the file.

    Returns:
        Human-readable result string for TTS.
    """
    try:
        resolved = resolve_path(path)
        validate_path(resolved)
        validate_file_extension(resolved)
        if content:
            validate_content_size(content)
    except SecurityError as e:
        log_tool_action("create_file", {"path": path}, f"BLOCKED: {e}")
        return f"I can't create that file, Boss. {e}"

    try:
        if resolved.exists():
            result = f"A file named {resolved.name} already exists there, Boss. Should I overwrite it?"
            log_tool_action("create_file", {"path": str(resolved)}, "ALREADY_EXISTS")
            return result

        # Create parent directories if needed
        resolved.parent.mkdir(parents=True, exist_ok=True)

        # Write file
        resolved.write_text(content, encoding="utf-8")

        if content:
            size = len(content.encode("utf-8"))
            result = f"Created {resolved.name} with {size} bytes at {resolved.parent}."
        else:
            result = f"Created empty file {resolved.name} at {resolved.parent}."
        log_tool_action("create_file", {"path": str(resolved)}, "OK")
        return result

    except PermissionError:
        log_tool_action("create_file", {"path": str(resolved)}, "PERMISSION_DENIED")
        return f"I don't have permission to create files there, Boss."
    except Exception as e:
        log_tool_action("create_file", {"path": str(resolved)}, f"ERROR: {e}")
        return f"Something went wrong creating that file, Boss."


async def write_file(path: str, content: str) -> str:
    """Write content to an existing file (overwrite).

    Args:
        path: Path to the file to write.
        content: Text content to write.

    Returns:
        Human-readable result string for TTS.
    """
    try:
        resolved = resolve_path(path)
        validate_path(resolved, must_exist=True)
        validate_file_extension(resolved)
        validate_content_size(content)
    except SecurityError as e:
        log_tool_action("write_file", {"path": path}, f"BLOCKED: {e}")
        return f"I can't write to that file, Boss. {e}"

    try:
        if not resolved.is_file():
            result = f"That path isn't a file, Boss."
            log_tool_action("write_file", {"path": str(resolved)}, "NOT_A_FILE")
            return result

        resolved.write_text(content, encoding="utf-8")
        size = len(content.encode("utf-8"))
        result = f"Updated {resolved.name} with {size} bytes, Boss."
        log_tool_action("write_file", {"path": str(resolved)}, "OK")
        return result

    except PermissionError:
        log_tool_action("write_file", {"path": str(resolved)}, "PERMISSION_DENIED")
        return f"I don't have permission to write there, Boss."
    except Exception as e:
        log_tool_action("write_file", {"path": str(resolved)}, f"ERROR: {e}")
        return f"Something went wrong writing that file, Boss."


async def list_directory(path: str) -> str:
    """List the contents of a directory.

    Args:
        path: Path to the directory to list.

    Returns:
        Human-readable result string for TTS.
    """
    try:
        resolved = resolve_path(path)
        validate_path(resolved, must_exist=True)
    except SecurityError as e:
        log_tool_action("list_directory", {"path": path}, f"BLOCKED: {e}")
        return f"I can't access that directory, Boss. {e}"

    try:
        if not resolved.is_dir():
            result = f"That's not a directory, Boss."
            log_tool_action("list_directory", {"path": str(resolved)}, "NOT_A_DIR")
            return result

        items = sorted(resolved.iterdir())
        if not items:
            result = f"The folder {resolved.name} is empty, Boss."
            log_tool_action("list_directory", {"path": str(resolved)}, "OK (empty)")
            return result

        dirs = [i.name for i in items if i.is_dir()]
        files = [i.name for i in items if i.is_file()]

        parts = []
        if dirs:
            dir_list = ", ".join(dirs[:10])
            parts.append(f"{len(dirs)} folders: {dir_list}")
            if len(dirs) > 10:
                parts[-1] += f" and {len(dirs) - 10} more"
        if files:
            file_list = ", ".join(files[:10])
            parts.append(f"{len(files)} files: {file_list}")
            if len(files) > 10:
                parts[-1] += f" and {len(files) - 10} more"

        result = f"In {resolved.name}: {'. '.join(parts)}."
        log_tool_action("list_directory", {"path": str(resolved)}, "OK")
        return result

    except PermissionError:
        log_tool_action("list_directory", {"path": str(resolved)}, "PERMISSION_DENIED")
        return f"I don't have permission to read that directory, Boss."
    except Exception as e:
        log_tool_action("list_directory", {"path": str(resolved)}, f"ERROR: {e}")
        return f"Something went wrong listing that directory, Boss."
