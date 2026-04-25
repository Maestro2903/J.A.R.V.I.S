"""Application state management for Jarvis.

Tracks global state like speaking/listening status and provides
thread-safe access to shared pipeline state.
"""

from dataclasses import dataclass, field
from enum import Enum, auto


class AssistantState(Enum):
    """Current state of the assistant."""
    IDLE = auto()
    LISTENING = auto()
    THINKING = auto()
    SPEAKING = auto()


@dataclass
class AppState:
    """Shared application state, accessible across the pipeline."""
    state: AssistantState = AssistantState.IDLE
    is_speaking: bool = False
    is_listening: bool = False
    current_transcript: str = ""
    conversation_id: str = ""
