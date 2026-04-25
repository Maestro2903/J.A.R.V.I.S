"""Configuration loading and validation for Jarvis.

Loads settings from config.yaml and environment variables.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class AudioConfig:
    """Audio pipeline configuration."""
    sample_rate: int = 16000
    channels: int = 1
    input_device_index: Optional[int] = None
    output_device_index: Optional[int] = None


@dataclass
class STTConfig:
    """Speech-to-text configuration."""
    # Using faster-whisper on M3 (CPU via CTranslate2)
    model: str = "base"
    device: str = "auto"
    compute_type: str = "default"
    language: str = "en"


@dataclass
class TTSConfig:
    """Text-to-speech configuration."""
    voice: str = "af_heart"
    language: str = "en-us"


@dataclass
class LLMConfig:
    """LLM configuration for Ollama."""
    model: str = "qwen2.5:8b"
    base_url: str = "http://localhost:11434"


@dataclass
class PersonaConfig:
    """Jarvis personality configuration."""
    name: str = "Jarvis"
    system_prompt: str = (
        "You are Jarvis, a highly capable AI assistant. "
        "You are direct, concise, and helpful. "
        "Keep responses brief and conversational — you are being spoken aloud. "
        "Avoid markdown, bullet points, or long-form text. "
        "Respond as if speaking naturally to a person."
    )


@dataclass
class JarvisConfig:
    """Root configuration object."""
    audio: AudioConfig = field(default_factory=AudioConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    persona: PersonaConfig = field(default_factory=PersonaConfig)


def load_config(config_path: str = "config.yaml") -> JarvisConfig:
    """Load configuration from YAML file, falling back to defaults.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        JarvisConfig with values from file merged over defaults.
    """
    config = JarvisConfig()
    path = Path(config_path)

    if path.exists():
        with open(path) as f:
            data = yaml.safe_load(f) or {}

        if "audio" in data:
            for k, v in data["audio"].items():
                if hasattr(config.audio, k):
                    setattr(config.audio, k, v)
        if "stt" in data:
            for k, v in data["stt"].items():
                if hasattr(config.stt, k):
                    setattr(config.stt, k, v)
        if "tts" in data:
            for k, v in data["tts"].items():
                if hasattr(config.tts, k):
                    setattr(config.tts, k, v)
        if "llm" in data:
            for k, v in data["llm"].items():
                if hasattr(config.llm, k):
                    setattr(config.llm, k, v)
        if "persona" in data:
            for k, v in data["persona"].items():
                if hasattr(config.persona, k):
                    setattr(config.persona, k, v)

    return config
