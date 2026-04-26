"""Security layer for JARVIS tool execution.

Enforces path whitelisting, blocks dangerous operations, and validates
all inputs before any system-level action is performed.

Design principles:
  - Deny by default. Only explicitly whitelisted paths/operations are allowed.
  - No arbitrary shell execution. Tools use Python APIs, not os.system().
  - All path operations are resolved to absolute paths before validation.
  - Symlink traversal is blocked (resolve symlinks, then re-check whitelist).
"""

import os
from pathlib import Path

from loguru import logger


# ── Whitelisted directories ─────────────────────────────────────────
# Tools can ONLY create/modify files within these directories.
# All paths are resolved to absolute form before checking.
ALLOWED_DIRECTORIES: list[Path] = [
    Path.home() / "Documents",
    Path.home() / "Desktop",
    Path.home() / "Downloads",
    Path.home() / "Projects",
    Path.home() / "Developer",
    Path.home() / "Code",
    Path.home() / "J.A.R.V.I.S",
]

# Applications that FRIDAY is allowed to open/close.
# Maps natural-language aliases (lowercase) → macOS app bundle name.
# The bundle name is what `open -a` actually needs.
APP_ALIASES: dict[str, str] = {
    # Browsers
    "safari": "Safari",
    "google chrome": "Google Chrome",
    "chrome": "Google Chrome",
    "firefox": "Firefox",
    "arc": "Arc",
    # Music
    "spotify": "Spotify",
    "music": "Music",
    "apple music": "Music",
    # Productivity
    "notes": "Notes",
    "apple notes": "Notes",
    "reminders": "Reminders",
    "calendar": "Calendar",
    # Dev tools
    "visual studio code": "Visual Studio Code",
    "vs code": "Visual Studio Code",
    "vscode": "Visual Studio Code",
    "code": "Visual Studio Code",
    "terminal": "Terminal",
    "iterm": "iTerm",
    "iterm2": "iTerm",
    "warp": "Warp",
    "xcode": "Xcode",
    "postman": "Postman",
    # System
    "finder": "Finder",
    "preview": "Preview",
    "quicktime player": "QuickTime Player",
    "quicktime": "QuickTime Player",
    "activity monitor": "Activity Monitor",
    "system preferences": "System Preferences",
    "system settings": "System Settings",
    "settings": "System Settings",
    # Communication
    "messages": "Messages",
    "imessage": "Messages",
    "facetime": "FaceTime",
    "mail": "Mail",
    "slack": "Slack",
    "discord": "Discord",
    "telegram": "Telegram",
    "whatsapp": "WhatsApp",
    # Notes / Knowledge
    "notion": "Notion",
    "obsidian": "Obsidian",
    # Design
    "figma": "Figma",
}

# Flat set for quick membership checks
ALLOWED_APPS: set[str] = set(APP_ALIASES.keys())

# File extensions that are allowed to be created
ALLOWED_EXTENSIONS: set[str] = {
    ".txt", ".md", ".py", ".js", ".ts", ".html", ".css",
    ".json", ".yaml", ".yml", ".toml", ".xml", ".csv",
    ".sh", ".zsh", ".bash",
    ".c", ".cpp", ".h", ".hpp", ".java", ".go", ".rs",
    ".sql", ".graphql",
    ".env", ".gitignore", ".dockerignore",
    ".swift", ".kt",
    "",  # Allow extensionless files (Makefile, Dockerfile, etc.)
}

# Maximum file content size (prevent accidentally writing huge files)
MAX_FILE_CONTENT_BYTES = 100_000  # 100KB


class SecurityError(Exception):
    """Raised when a tool operation violates security constraints."""
    pass


def resolve_path(path_str: str) -> Path:
    """Resolve a path string to an absolute Path, expanding ~ and env vars.

    Args:
        path_str: Raw path from user/LLM (e.g., "~/Documents/test")

    Returns:
        Absolute, resolved Path object.
    """
    expanded = os.path.expanduser(os.path.expandvars(path_str))
    return Path(expanded).resolve()


def validate_path(path: Path, must_exist: bool = False) -> Path:
    """Validate that a path is within whitelisted directories.

    Args:
        path: Absolute path to validate.
        must_exist: If True, raises SecurityError if path doesn't exist.

    Returns:
        The validated path.

    Raises:
        SecurityError: If path is outside whitelisted directories.
    """
    # Check against whitelist
    allowed = False
    for allowed_dir in ALLOWED_DIRECTORIES:
        try:
            path.relative_to(allowed_dir.resolve())
            allowed = True
            break
        except ValueError:
            continue

    if not allowed:
        allowed_str = ", ".join(str(d) for d in ALLOWED_DIRECTORIES)
        raise SecurityError(
            f"Path '{path}' is outside allowed directories. "
            f"Allowed: {allowed_str}"
        )

    if must_exist and not path.exists():
        raise SecurityError(f"Path '{path}' does not exist.")

    return path


def validate_app_name(app_name: str) -> str:
    """Validate and resolve an application name to its macOS bundle name.

    Looks up the app name (case-insensitive) in APP_ALIASES and returns
    the canonical macOS bundle name that `open -a` expects.

    Args:
        app_name: Application name from user/LLM (e.g., "Apple Notes", "Chrome").

    Returns:
        The canonical macOS app name (e.g., "Notes", "Google Chrome").

    Raises:
        SecurityError: If app is not whitelisted.
    """
    normalized = app_name.strip().lower()
    canonical = APP_ALIASES.get(normalized)
    if canonical is None:
        raise SecurityError(
            f"Application '{app_name}' is not in the allowed list. "
            f"Ask Boss to add it to the whitelist if needed."
        )
    return canonical


def validate_file_extension(path: Path) -> None:
    """Validate that a file has an allowed extension.

    Raises:
        SecurityError: If extension is not whitelisted.
    """
    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise SecurityError(
            f"File extension '{ext}' is not allowed. "
            f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )


def validate_content_size(content: str) -> None:
    """Validate that file content doesn't exceed size limits.

    Raises:
        SecurityError: If content exceeds MAX_FILE_CONTENT_BYTES.
    """
    size = len(content.encode("utf-8"))
    if size > MAX_FILE_CONTENT_BYTES:
        raise SecurityError(
            f"Content size ({size} bytes) exceeds limit "
            f"({MAX_FILE_CONTENT_BYTES} bytes)."
        )


def log_tool_action(tool_name: str, args: dict, result: str) -> None:
    """Log a tool execution for audit trail."""
    logger.info(
        f"🔧 TOOL [{tool_name}] args={args} → {result}"
    )
