"""Standalone echo bot — direct components, RMS-based voice detection.

Pipeline: PyAudio(48kHz) → Gain → Resample(16kHz) → RMS VAD → Whisper STT → Kokoro TTS → PyAudio

Usage (run from Terminal.app):
    cd /Users/shreeshanthr/J.A.R.V.I.S
    uv run python -m jarvis.echo
"""

import asyncio
import sys
import time

import numpy as np
import pyaudio
import soxr
from loguru import logger

# ── Logging ─────────────────────────────────────────────────────────
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - <level>{message}</level>",
    level="DEBUG",
)

# ── Constants ───────────────────────────────────────────────────────
DEVICE_RATE = 48000       # macOS native mic rate
PIPELINE_RATE = 16000     # Whisper expected rate
CHANNELS = 1
CHUNK_MS = 30             # Audio chunk in ms
CHUNK_SAMPLES = int(DEVICE_RATE * CHUNK_MS / 1000)  # 1440 samples
GAIN = 10.0               # +20dB software gain

# Voice detection (RMS-based)
# Measured: idle ~0.003, speaking ~0.04-0.8 (after 10x gain)
SPEECH_THRESHOLD = 0.06   # RMS above this = speech (raised to filter mic bumps)
SILENCE_LIMIT = 0.8       # Seconds of silence to end utterance (faster cutoff)
MIN_SPEECH_SEC = 0.3      # Minimum speech duration to transcribe


# ── Audio Processing ────────────────────────────────────────────────
def process_chunk(raw_data: bytes) -> tuple[np.ndarray, float]:
    """Apply gain, resample 48kHz→16kHz, return (audio_float32, rms)."""
    audio = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32)
    audio *= GAIN
    audio = np.clip(audio, -32768, 32767)
    # Resample to 16kHz
    audio_16k = soxr.resample(audio, DEVICE_RATE, PIPELINE_RATE)
    # Normalize to [-1, 1]
    audio_norm = audio_16k / 32768.0
    rms = float(np.sqrt(np.mean(audio_norm ** 2)))
    return audio_norm, rms


# ── Main Loop ───────────────────────────────────────────────────────
async def main():
    logger.info("=" * 50)
    logger.info("🤖 J.A.R.V.I.S — Echo Bot")
    logger.info("=" * 50)
    logger.info("Speak into your mic. I'll repeat what you say.")
    logger.info("Press Ctrl+C to exit.\n")

    # ── Load Models ──
    logger.info("Loading models...")

    from faster_whisper import WhisperModel
    whisper = WhisperModel("base", device="auto", compute_type="default")
    logger.info("  ✅ Whisper STT (base)")

    from kokoro_onnx import Kokoro
    import os
    from pathlib import Path
    cache = Path(os.path.expanduser("~/.cache/kokoro-onnx"))
    kokoro = Kokoro(str(cache / "kokoro-v1.0.onnx"), str(cache / "voices-v1.0.bin"))
    logger.info("  ✅ Kokoro TTS")

    # ── Open Mic ──
    pa = pyaudio.PyAudio()
    mic = pa.open(
        format=pyaudio.paInt16,
        channels=CHANNELS,
        rate=DEVICE_RATE,
        input=True,
        frames_per_buffer=CHUNK_SAMPLES,
    )
    logger.info(f"\n🎤 Listening (gain={GAIN}x, threshold={SPEECH_THRESHOLD})...\n")

    # ── State ──
    speech_buffer: list[np.ndarray] = []
    is_speaking = False
    silence_start = None
    speech_start = None
    frame_count = 0

    try:
        while True:
            # Read chunk from mic
            raw = mic.read(CHUNK_SAMPLES, exception_on_overflow=False)
            audio_16k, rms = process_chunk(raw)
            frame_count += 1

            # Debug: show levels every ~500ms
            if frame_count % 17 == 0:
                bar = "█" * min(int(rms * 60), 50)
                status = "SPEECH" if rms >= SPEECH_THRESHOLD else "quiet"
                logger.debug(f"RMS:{rms:.4f} [{status}] {bar}")

            if rms >= SPEECH_THRESHOLD:
                # ── Speech detected ──
                if not is_speaking:
                    is_speaking = True
                    speech_start = time.time()
                    speech_buffer = []
                    logger.info("🟢 Speech started")
                silence_start = None
                speech_buffer.append(audio_16k)

            elif is_speaking:
                # ── Was speaking, now silent ──
                speech_buffer.append(audio_16k)
                if silence_start is None:
                    silence_start = time.time()
                elif time.time() - silence_start > SILENCE_LIMIT:
                    # ── Utterance complete ──
                    is_speaking = False
                    duration = time.time() - speech_start - SILENCE_LIMIT
                    logger.info(f"🔴 Speech ended ({duration:.1f}s)")

                    if duration >= MIN_SPEECH_SEC and speech_buffer:
                        full_audio = np.concatenate(speech_buffer).astype(np.float32)

                        # ── Transcribe ──
                        t0 = time.time()
                        segments, _ = whisper.transcribe(
                            full_audio, language="en", vad_filter=True
                        )
                        text = " ".join(s.text for s in segments).strip()
                        stt_ms = (time.time() - t0) * 1000

                        if text and len(text) > 1:
                            logger.info(f"🎤 Heard ({stt_ms:.0f}ms): \"{text}\"")

                            # ── Speak it back ──
                            t1 = time.time()
                            out_stream = pa.open(
                                format=pyaudio.paInt16,
                                channels=1,
                                rate=DEVICE_RATE,
                                output=True,
                            )
                            try:
                                stream = kokoro.create_stream(
                                    text, voice="af_heart", lang="en-us", speed=1.0
                                )
                                async for samples, sr in stream:
                                    if sr != DEVICE_RATE:
                                        samples = soxr.resample(
                                            samples, sr, DEVICE_RATE
                                        )
                                    pcm = (samples * 32767).astype(np.int16).tobytes()
                                    out_stream.write(pcm)
                            finally:
                                out_stream.stop_stream()
                                out_stream.close()

                            tts_ms = (time.time() - t1) * 1000
                            logger.info(f"🔊 Spoke ({tts_ms:.0f}ms)")
                            logger.info("🎤 Listening...\n")
                        else:
                            logger.debug(f"(empty transcription)")
                    else:
                        logger.debug("(too short, skipping)")

                    speech_buffer = []
                    silence_start = None

            # Yield to event loop
            await asyncio.sleep(0)

    except KeyboardInterrupt:
        logger.info("\n🛑 Shutting down...")
    finally:
        mic.stop_stream()
        mic.close()
        pa.terminate()
        logger.info("👋 Goodbye.")


if __name__ == "__main__":
    asyncio.run(main())
