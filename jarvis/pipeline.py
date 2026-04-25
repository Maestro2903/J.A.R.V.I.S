"""Pipecat pipeline assembly for Jarvis.

Builds the voice pipeline: Mic → Gain → VAD → STT → [LLM] → TTS → Speaker.
Phase 1: Echo bot (STT → TTS, no LLM).
Phase 2+: Full conversational pipeline with LLM.
"""

from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineTask
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transports.local.audio import LocalAudioTransportParams

from jarvis.audio.echo_processor import EchoProcessor
from jarvis.audio.transport import GainLocalAudioTransport
from jarvis.utils.config import JarvisConfig


def build_echo_pipeline(config: JarvisConfig) -> tuple[PipelineTask, GainLocalAudioTransport]:
    """Build the Phase 1 echo bot pipeline.

    Pipeline: Mic(+Gain) → VAD → STT → Echo → TTS → Speaker
    Speaks back exactly what you said — for latency testing.

    Args:
        config: Jarvis configuration object.

    Returns:
        Tuple of (PipelineTask, GainLocalAudioTransport) to run and cleanup.
    """
    logger.info("🔧 Building echo pipeline...")

    # --- Audio Transport (with gain + resampling) ---
    # Our custom transport opens mic at 48kHz (macOS native), applies
    # 10x gain, and resamples to 16kHz for Silero VAD + Whisper STT.
    # Output stays at 48kHz for MacBook Air speakers.
    transport = GainLocalAudioTransport(
        params=LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=48000,
            input_device_index=config.audio.input_device_index,
            output_device_index=config.audio.output_device_index,
            vad_enabled=True,
            vad_analyzer=SileroVADAnalyzer(
                params=VADParams(
                    confidence=0.5,
                    start_secs=0.2,
                    stop_secs=0.8,
                    min_volume=0.0,
                )
            ),
            vad_audio_passthrough=True,
        ),
        gain=10.0,
    )

    # --- STT (faster-whisper) ---
    stt = WhisperSTTService(
        settings=WhisperSTTService.Settings(
            model=config.stt.model,
        ),
        device=config.stt.device,
        compute_type=config.stt.compute_type,
    )

    # --- TTS (Kokoro) ---
    tts = KokoroTTSService(
        settings=KokoroTTSService.Settings(
            voice=config.tts.voice,
        ),
    )

    # --- Echo Processor (Phase 1 only) ---
    # Bridges TranscriptionFrame from STT → TTSSpeakFrame for TTS
    echo = EchoProcessor()

    # --- Pipeline Assembly ---
    # Echo bot: mic(+gain) → VAD → transcribe → echo → speak back
    pipeline = Pipeline([
        transport.input(),   # Mic audio + gain boost (with VAD)
        stt,                 # Audio → TranscriptionFrame
        echo,                # TranscriptionFrame → TTSSpeakFrame
        tts,                 # TTSSpeakFrame → audio
        transport.output(),  # Audio → speaker
    ])

    task = PipelineTask(pipeline)

    logger.info("✅ Echo pipeline ready")
    return task, transport
