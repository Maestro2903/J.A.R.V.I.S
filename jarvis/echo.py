"""Standalone echo bot — direct components, RMS-based voice detection.

Pipeline: PyAudio(48kHz) -> Gain -> Resample(16kHz) -> RMS VAD -> Whisper STT -> Kokoro TTS -> PyAudio

STT accuracy fixes applied (same as jarvis.py):
  - Whisper "small" with int8 quantization
  - Peak normalization to 0.9 before Whisper
  - Pre-roll buffer captures 200ms before speech onset
  - Beam search (beam_size=5) for robust decoding
  - Disabled Whisper internal VAD
  - Tuned RMS threshold (0.03) and silence limit (1.2s)

Usage (run from Terminal.app):
    cd /Users/shreeshanthr/J.A.R.V.I.S
    uv run python -m jarvis.echo
"""

import asyncio
import collections
import sys
import time

import numpy as np
import pyaudio
import soxr
from loguru import logger

logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - <level>{message}</level>",
    level="DEBUG",
)

DEVICE_RATE = 48000
PIPELINE_RATE = 16000
CHANNELS = 1
CHUNK_MS = 30
CHUNK_SAMPLES = int(DEVICE_RATE * CHUNK_MS / 1000)
GAIN = 10.0

SPEECH_THRESHOLD = 0.03
SILENCE_LIMIT = 1.2
MIN_SPEECH_SEC = 0.4
PRE_ROLL_CHUNKS = 7

WHISPER_PEAK_TARGET = 0.9
WHISPER_BEAM_SIZE = 5
WHISPER_INITIAL_PROMPT = (
    "This is a conversation with an AI assistant. "
    "The speaker uses conversational English."
)


def process_chunk(raw_data: bytes) -> tuple[np.ndarray, float]:
    """Apply gain, resample 48kHz->16kHz, return (audio_float32, rms)."""
    audio = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32)
    audio *= GAIN
    audio = np.clip(audio, -32768, 32767)
    audio_16k = soxr.resample(audio, DEVICE_RATE, PIPELINE_RATE)
    audio_norm = audio_16k / 32768.0
    rms = float(np.sqrt(np.mean(audio_norm ** 2)))
    return audio_norm, rms


def normalize_for_whisper(audio: np.ndarray) -> np.ndarray:
    """Peak-normalize audio to match Whisper's expected amplitude range."""
    peak = np.max(np.abs(audio))
    if peak < 1e-6:
        return audio
    return audio * (WHISPER_PEAK_TARGET / peak)


async def main():
    logger.info("=" * 50)
    logger.info("J.A.R.V.I.S Echo Bot")
    logger.info("=" * 50)
    logger.info("Speak into your mic. I'll repeat what you say.")
    logger.info("Press Ctrl+C to exit.\n")

    logger.info("Loading models...")

    from faster_whisper import WhisperModel
    logger.info("  Loading Whisper small/int8...")
    whisper = WhisperModel("small", device="cpu", compute_type="int8")
    logger.info("  Whisper STT (small, int8, CPU) ready")

    from kokoro_onnx import Kokoro
    import os
    from pathlib import Path
    cache = Path(os.path.expanduser("~/.cache/kokoro-onnx"))
    kokoro = Kokoro(str(cache / "kokoro-v1.0.onnx"), str(cache / "voices-v1.0.bin"))
    logger.info("  Kokoro TTS ready")

    pa = pyaudio.PyAudio()
    mic = pa.open(
        format=pyaudio.paInt16, channels=CHANNELS, rate=DEVICE_RATE,
        input=True, frames_per_buffer=CHUNK_SAMPLES,
    )
    logger.info(f"\nListening (gain={GAIN}x, threshold={SPEECH_THRESHOLD}, "
                f"silence={SILENCE_LIMIT}s, beam={WHISPER_BEAM_SIZE})...\n")

    speech_buffer: list[np.ndarray] = []
    is_speaking = False
    silence_start = None
    speech_start = None
    frame_count = 0
    pre_roll = collections.deque(maxlen=PRE_ROLL_CHUNKS)

    try:
        while True:
            raw = mic.read(CHUNK_SAMPLES, exception_on_overflow=False)
            audio_16k, rms = process_chunk(raw)
            frame_count += 1

            if frame_count % 17 == 0:
                bar = "X" * min(int(rms * 60), 50)
                status = "SPEECH" if rms >= SPEECH_THRESHOLD else "quiet"
                logger.debug(f"RMS:{rms:.4f} [{status}] {bar}")

            if rms >= SPEECH_THRESHOLD:
                if not is_speaking:
                    is_speaking = True
                    speech_start = time.time()
                    speech_buffer = list(pre_roll)
                    logger.info(f"Speech started (pre-roll: {len(speech_buffer) * CHUNK_MS}ms)")
                silence_start = None
                speech_buffer.append(audio_16k)

            elif is_speaking:
                speech_buffer.append(audio_16k)
                if silence_start is None:
                    silence_start = time.time()
                elif time.time() - silence_start > SILENCE_LIMIT:
                    is_speaking = False
                    duration = time.time() - speech_start - SILENCE_LIMIT
                    logger.info(f"Speech ended ({duration:.1f}s)")

                    if duration >= MIN_SPEECH_SEC and speech_buffer:
                        full_audio = np.concatenate(speech_buffer).astype(np.float32)
                        raw_peak = float(np.max(np.abs(full_audio)))
                        raw_rms_val = float(np.sqrt(np.mean(full_audio ** 2)))
                        full_audio = normalize_for_whisper(full_audio)
                        logger.debug(f"Audio: dur={duration:.1f}s, raw_peak={raw_peak:.4f}, raw_rms={raw_rms_val:.4f}")

                        t0 = time.time()
                        segments, info = whisper.transcribe(
                            full_audio, language="en", vad_filter=False,
                            beam_size=WHISPER_BEAM_SIZE, best_of=WHISPER_BEAM_SIZE,
                            initial_prompt=WHISPER_INITIAL_PROMPT,
                            condition_on_previous_text=False,
                            no_speech_threshold=0.6, log_prob_threshold=-1.0,
                            compression_ratio_threshold=2.4,
                        )
                        text = " ".join(s.text for s in segments).strip()
                        stt_ms = (time.time() - t0) * 1000
                        logger.debug(f"Whisper: \"{text}\" ({stt_ms:.0f}ms, lang={info.language}, prob={info.language_probability:.2f})")

                        if text and len(text) > 1:
                            logger.info(f"Heard ({stt_ms:.0f}ms): \"{text}\"")
                            t1 = time.time()
                            out_stream = pa.open(format=pyaudio.paInt16, channels=1, rate=DEVICE_RATE, output=True)
                            try:
                                stream = kokoro.create_stream(text, voice="af_heart", lang="en-us", speed=1.0)
                                async for samples, sr in stream:
                                    if sr != DEVICE_RATE:
                                        samples = soxr.resample(samples, sr, DEVICE_RATE)
                                    pcm = (samples * 32767).astype(np.int16).tobytes()
                                    out_stream.write(pcm)
                            finally:
                                out_stream.stop_stream()
                                out_stream.close()
                            tts_ms = (time.time() - t1) * 1000
                            logger.info(f"Spoke ({tts_ms:.0f}ms)")
                            logger.info("Listening...\n")
                        else:
                            logger.debug(f"(empty transcription: \"{text}\")")
                    else:
                        logger.debug(f"(too short: {duration:.1f}s < {MIN_SPEECH_SEC}s)")

                    speech_buffer = []
                    silence_start = None
            else:
                pre_roll.append(audio_16k)

            await asyncio.sleep(0)

    except KeyboardInterrupt:
        logger.info("\nShutting down...")
    finally:
        mic.stop_stream()
        mic.close()
        pa.terminate()
        logger.info("Goodbye.")


if __name__ == "__main__":
    asyncio.run(main())
