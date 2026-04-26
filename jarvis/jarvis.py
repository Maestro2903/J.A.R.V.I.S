"""J.A.R.V.I.S — Full Conversational Voice Assistant.

Pipeline: Mic → Gain → RMS VAD → Whisper STT → Ollama LLM (streaming) → Kokoro TTS → Speaker

The key innovation: LLM tokens are accumulated into sentence chunks and
streamed to TTS as they arrive, so the user hears the response while the
LLM is still generating. This dramatically reduces perceived latency.

STT accuracy fixes applied:
  - Whisper "small" with int8 quantization (optimal CPU accuracy/speed)
  - Peak normalization to 0.9 before Whisper (matches training distribution)
  - Pre-roll buffer captures 200ms before speech onset (no clipped words)
  - Beam search (beam_size=5) for robust decoding
  - Disabled Whisper internal VAD (already handled by RMS detector)
  - Tuned RMS threshold (0.03) and silence limit (1.2s)
  - Initial prompt conditioning for conversational English

Usage (run from Terminal.app):
    cd /Users/shreeshanthr/J.A.R.V.I.S
    uv run python -m jarvis.jarvis
"""

import asyncio
import collections
import os
import re
import sys
import time

from dotenv import load_dotenv
load_dotenv()  # Load .env before any module reads env vars

import numpy as np
import pyaudio
import soxr
from loguru import logger

from jarvis.llm.client import chat_with_tools, check_backends, get_active_backend
from jarvis.llm.prompts import FRIDAY_SYSTEM_PROMPT

# ── Logging ─────────────────────────────────────────────────────────
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - <level>{message}</level>",
    level="DEBUG",
)

# ── Audio Constants ─────────────────────────────────────────────────
DEVICE_RATE = 48000
PIPELINE_RATE = 16000
CHANNELS = 1
CHUNK_MS = 30
CHUNK_SAMPLES = int(DEVICE_RATE * CHUNK_MS / 1000)
GAIN = 10.0

# Voice detection — tuned for quiet MacBook mic with 10x gain
SPEECH_THRESHOLD = 0.03       # Lower to catch soft speech & consonant onsets
SILENCE_LIMIT = 1.2           # Wait longer before finalizing (natural pauses)
MIN_SPEECH_SEC = 0.4          # Filter short noise bursts more aggressively

# Pre-roll: number of chunks to keep before speech detection
# 200ms @ 30ms/chunk = ~7 chunks → captures word onsets
PRE_ROLL_CHUNKS = 7

# Peak normalization target for Whisper
WHISPER_PEAK_TARGET = 0.9

# Whisper decoding parameters
WHISPER_BEAM_SIZE = 5
WHISPER_INITIAL_PROMPT = (
    "This is a conversation with an AI assistant. "
    "The speaker uses conversational English."
)

# Sentence boundary regex for streaming TTS
SENTENCE_END = re.compile(r'[.!?;:]\s*$|[.!?;:]$')


# ── Audio Processing ────────────────────────────────────────────────
def process_chunk(raw_data: bytes) -> tuple[np.ndarray, float]:
    """Apply gain, resample 48kHz→16kHz, return (audio_float32, rms)."""
    audio = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32)
    audio *= GAIN
    audio = np.clip(audio, -32768, 32767)
    audio_16k = soxr.resample(audio, DEVICE_RATE, PIPELINE_RATE)
    audio_norm = audio_16k / 32768.0
    rms = float(np.sqrt(np.mean(audio_norm ** 2)))
    return audio_norm, rms


def normalize_for_whisper(audio: np.ndarray) -> np.ndarray:
    """Peak-normalize audio to match Whisper's expected amplitude range.

    Whisper was trained on audio with peaks near 1.0. Quiet mic audio
    (peaks at 0.03-0.1) produces very faint spectrograms, causing the
    model to hallucinate or produce garbage. This rescales the signal
    so the loudest sample hits WHISPER_PEAK_TARGET (0.9).
    """
    peak = np.max(np.abs(audio))
    if peak < 1e-6:
        # Silence — don't amplify noise
        return audio
    scale = WHISPER_PEAK_TARGET / peak
    normalized = audio * scale
    return normalized


async def speak_streaming(kokoro, text: str, pa: pyaudio.PyAudio):
    """Synthesize and play text through speakers."""
    if not text.strip():
        return

    out_stream = pa.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=DEVICE_RATE,
        output=True,
    )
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


async def process_with_llm(
    user_text: str,
    conversation: list[dict],
    kokoro,
    pa: pyaudio.PyAudio,
):
    """Send user text to LLM with tool support, speak the response.

    Two-path pipeline:
    1. Tool path (non-streaming): LLM decides to call a tool → tool executes
       → LLM generates a natural response about the result → TTS speaks it.
    2. Conversation path (streaming): LLM generates text tokens → accumulated
       into sentences → streamed to TTS for low-latency playback.

    The tool path uses chat_with_tools() which handles the full
    tool-call → execute → re-prompt loop internally.

    Returns the full LLM response text.
    """
    # Add user message to conversation
    conversation.append({"role": "user", "content": user_text})

    logger.info("🧠 Thinking...")
    t0 = time.time()

    # ── Try tool-enabled path first ──
    # chat_with_tools sends tool schemas to Ollama. If the LLM decides
    # to call a tool, it handles execution and returns the final response.
    # If no tool is called, it returns the conversational response directly.
    full_response = await chat_with_tools(conversation)

    total_time = (time.time() - t0) * 1000
    logger.info(f"⚡ Response ({total_time:.0f}ms): \"{full_response[:80]}...\"")

    # ── Speak the response ──
    # For tool responses we get the full text at once (non-streaming),
    # so we split into sentences for natural TTS pacing.
    sentences = _split_sentences(full_response)
    for i, sentence in enumerate(sentences):
        if sentence.strip():
            if i == 0:
                logger.info(f"🗣️  \"{sentence}\"")
            else:
                logger.info(f"    \"{sentence}\"")
            await speak_streaming(kokoro, sentence, pa)

    logger.info(f"✅ Response complete ({total_time:.0f}ms total)")

    # Add assistant response to conversation history
    conversation.append({"role": "assistant", "content": full_response})

    # Keep conversation manageable (last 20 turns)
    if len(conversation) > 22:  # system + 20 turns + buffer
        conversation[:] = [conversation[0]] + conversation[-20:]

    return full_response


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences for natural TTS pacing."""
    # Split on sentence-ending punctuation followed by space or end-of-string
    parts = re.split(r'(?<=[.!?;:])[\s]+', text.strip())
    return [p.strip() for p in parts if p.strip()]


# ── Main Loop ───────────────────────────────────────────────────────
async def main():
    logger.info("=" * 50)
    logger.info("🤖 F.R.I.D.A.Y. — Conversational AI")
    logger.info("=" * 50)
    logger.info("Speak naturally. I'll listen, think, and respond.")
    logger.info("Press Ctrl+C to exit.\n")

    # ── Load Models ──
    logger.info("Loading models...")

    # Check LLM backends (Gemini cloud + Qwen local)
    if not await check_backends():
        logger.error("❌ No LLM backend available.")
        logger.error("   For local: ollama serve → ollama pull qwen2.5:3b")
        logger.error("   For cloud: set GEMINI_API_KEY in .env")
        return

    from faster_whisper import WhisperModel

    # Whisper "small" + int8 quantization = optimal CPU accuracy/speed tradeoff
    # - 244M params vs base's 74M → ~30% lower word error rate
    # - int8 quantization: 2-3x faster than float32, negligible accuracy loss
    # - First load downloads ~500MB model; subsequent loads use cache
    logger.info("  ⏳ Loading Whisper small/int8 (first run downloads ~500MB)...")
    whisper = WhisperModel("small", device="cpu", compute_type="int8")
    logger.info("  ✅ Whisper STT (small, int8, CPU)")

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

    # ── Conversation State ──
    conversation = [{"role": "system", "content": FRIDAY_SYSTEM_PROMPT}]

    backend = get_active_backend()
    logger.info(f"\n🎤 FRIDAY is ready. (backend={backend}, threshold={SPEECH_THRESHOLD}, "
                f"silence={SILENCE_LIMIT}s, beam={WHISPER_BEAM_SIZE})")
    logger.info("   Speak now.\n")

    # Greeting
    await speak_streaming(kokoro, "Systems online, Boss. Friday is operational. What do you need?", pa)

    # ── State ──
    speech_buffer: list[np.ndarray] = []
    is_speaking = False
    silence_start = None
    speech_start = None
    frame_count = 0

    # Pre-roll ring buffer: keeps the last N chunks so we never lose
    # the first syllable of speech (RMS detection has inherent latency)
    pre_roll = collections.deque(maxlen=PRE_ROLL_CHUNKS)

    try:
        while True:
            raw = mic.read(CHUNK_SAMPLES, exception_on_overflow=False)
            audio_16k, rms = process_chunk(raw)
            frame_count += 1

            # Debug: show audio levels every ~500ms
            if frame_count % 17 == 0:
                bar = "█" * min(int(rms * 60), 50)
                status = "SPEECH" if rms >= SPEECH_THRESHOLD else "quiet"
                logger.debug(f"RMS:{rms:.4f} [{status}] {bar}")

            if rms >= SPEECH_THRESHOLD:
                if not is_speaking:
                    is_speaking = True
                    speech_start = time.time()
                    # Flush pre-roll into speech buffer (captures word onset)
                    speech_buffer = list(pre_roll)
                    pre_roll_ms = len(speech_buffer) * CHUNK_MS
                    logger.info(f"🟢 Speech started (pre-roll: {pre_roll_ms}ms)")
                silence_start = None
                speech_buffer.append(audio_16k)

            elif is_speaking:
                speech_buffer.append(audio_16k)
                if silence_start is None:
                    silence_start = time.time()
                elif time.time() - silence_start > SILENCE_LIMIT:
                    is_speaking = False
                    duration = time.time() - speech_start - SILENCE_LIMIT

                    if duration >= MIN_SPEECH_SEC and speech_buffer:
                        full_audio = np.concatenate(speech_buffer).astype(np.float32)

                        # ── Peak normalize for Whisper ──
                        raw_peak = float(np.max(np.abs(full_audio)))
                        raw_rms = float(np.sqrt(np.mean(full_audio ** 2)))
                        full_audio = normalize_for_whisper(full_audio)
                        norm_peak = float(np.max(np.abs(full_audio)))
                        logger.debug(
                            f"📊 Audio stats: duration={duration:.1f}s, "
                            f"raw_peak={raw_peak:.4f}, raw_rms={raw_rms:.4f}, "
                            f"norm_peak={norm_peak:.4f}, samples={len(full_audio)}"
                        )

                        # ── Transcribe ──
                        t0 = time.time()
                        segments, info = whisper.transcribe(
                            full_audio,
                            language="en",          # Force English (no auto-detect)
                            vad_filter=False,        # Already VAD-segmented
                            beam_size=WHISPER_BEAM_SIZE,
                            best_of=WHISPER_BEAM_SIZE,
                            initial_prompt=WHISPER_INITIAL_PROMPT,
                            condition_on_previous_text=False,
                            no_speech_threshold=0.6,
                            log_prob_threshold=-1.0,
                            compression_ratio_threshold=2.4,
                        )
                        text = " ".join(s.text for s in segments).strip()
                        stt_ms = (time.time() - t0) * 1000

                        logger.debug(
                            f"🔤 Whisper result: \"{text}\" "
                            f"({stt_ms:.0f}ms, lang={info.language}, "
                            f"prob={info.language_probability:.2f})"
                        )

                        if text and len(text) > 1:
                            logger.info(f"🎤 You ({stt_ms:.0f}ms): \"{text}\"")

                            # Process with LLM + streaming TTS
                            await process_with_llm(text, conversation, kokoro, pa)
                            logger.info("🎤 Listening...\n")
                        else:
                            logger.debug(f"(empty or trivial transcription: \"{text}\")")

                    else:
                        logger.debug(
                            f"(utterance too short: {duration:.1f}s < {MIN_SPEECH_SEC}s)"
                        )

                    speech_buffer = []
                    silence_start = None
            else:
                # Not speaking — accumulate in pre-roll ring buffer
                pre_roll.append(audio_16k)

            await asyncio.sleep(0)

    except KeyboardInterrupt:
        logger.info("\n🛑 Shutting down...")
        await speak_streaming(kokoro, "Shutting down, Boss. Systems going offline.", pa)
    finally:
        mic.stop_stream()
        mic.close()
        pa.terminate()
        logger.info("👋 FRIDAY offline.")


if __name__ == "__main__":
    asyncio.run(main())
