"""Gain-boosted local audio transport for quiet microphones.

Subclasses Pipecat's LocalAudioTransport to apply software gain and
resampling to incoming audio BEFORE it reaches the VAD analyzer.

Why this exists:
1. MacBook Air mic produces very quiet audio (~0.03 peak RMS)
2. Pipecat's VAD uses EBU R128 loudness which normalizes quiet signals to 0.0
3. Silero VAD only accepts 16kHz/8kHz, but macOS devices run at 48kHz
4. PyAudio can't reliably open at 16kHz on macOS (returns silence)

Solution: Open mic at 48kHz (native), apply gain, resample to 16kHz,
then feed to Pipecat's VAD and STT pipeline.
"""

import asyncio
from typing import Optional

import numpy as np
import pyaudio
import soxr
from loguru import logger

from pipecat.frames.frames import InputAudioRawFrame
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.local.audio import (
    LocalAudioInputTransport,
    LocalAudioOutputTransport,
    LocalAudioTransportParams,
)
from pipecat.transports.base_transport import BaseTransport


# Native macOS audio device sample rate
_DEVICE_RATE = 48000
# Target rate for Silero VAD + Whisper STT
_PIPELINE_RATE = 16000


class GainAudioInputTransport(LocalAudioInputTransport):
    """LocalAudioInputTransport with gain + resampling before VAD.

    Opens the mic at the device's native rate (48kHz), applies gain,
    resamples to 16kHz, and pushes the result through Pipecat's normal
    audio pipeline (VAD → STT).

    Args:
        py_audio: PyAudio instance.
        params: Transport configuration params.
        gain: Linear gain multiplier (e.g., 10.0 = +20dB).
    """

    def __init__(
        self,
        py_audio: pyaudio.PyAudio,
        params: LocalAudioTransportParams,
        gain: float = 10.0,
    ):
        super().__init__(py_audio, params)
        self._gain = gain
        self._frame_count = 0
        logger.info(f"🔊 Audio input gain: {gain}x ({20 * np.log10(gain):.1f} dB)")

    async def start(self, frame):
        """Override start to open mic at 48kHz regardless of pipeline rate."""
        await super().start(frame)

        # The parent already opened the stream, but at the pipeline rate (16kHz).
        # Close it and reopen at the device's native rate (48kHz).
        if self._in_stream:
            self._in_stream.stop_stream()
            self._in_stream.close()

        num_frames = int(_DEVICE_RATE / 100) * 2  # 20ms of audio at 48kHz
        self._device_rate = _DEVICE_RATE
        self._in_stream = self._py_audio.open(
            format=self._py_audio.get_format_from_width(2),
            channels=self._params.audio_in_channels,
            rate=_DEVICE_RATE,
            frames_per_buffer=num_frames,
            stream_callback=self._audio_in_callback,
            input=True,
            input_device_index=self._params.input_device_index,
        )
        self._in_stream.start_stream()
        logger.info(f"🎤 Mic opened at {_DEVICE_RATE}Hz (resampling to {_PIPELINE_RATE}Hz)")

    def _audio_in_callback(self, in_data, frame_count, time_info, status):
        """PyAudio callback: gain → resample → push to pipeline."""
        # 1. Apply gain to raw 16-bit PCM at 48kHz
        audio = np.frombuffer(in_data, dtype=np.int16).astype(np.float32)
        audio *= self._gain
        audio = np.clip(audio, -32768, 32767)

        # 2. Resample 48kHz → 16kHz for Silero VAD + Whisper
        audio_16k = soxr.resample(audio, _DEVICE_RATE, _PIPELINE_RATE).astype(np.int16)
        resampled_data = audio_16k.tobytes()

        # 3. Debug logging every ~2 seconds
        self._frame_count += 1
        if self._frame_count % 100 == 0:
            rms = np.sqrt(np.mean(audio_16k.astype(np.float32) ** 2)) / 32768.0
            peak = np.max(np.abs(audio_16k)) / 32768.0
            if rms > 0.005:
                logger.debug(f"🎙️  Audio RMS: {rms:.4f} | Peak: {peak:.4f}")

        # 4. Push resampled audio at 16kHz through Pipecat pipeline
        frame = InputAudioRawFrame(
            audio=resampled_data,
            sample_rate=_PIPELINE_RATE,
            num_channels=self._params.audio_in_channels,
        )
        asyncio.run_coroutine_threadsafe(self.push_audio_frame(frame), self.get_event_loop())
        return (None, pyaudio.paContinue)


class GainLocalAudioTransport(BaseTransport):
    """Local audio transport with input gain + resampling.

    Drop-in replacement for LocalAudioTransport. Applies software gain
    and 48kHz→16kHz resampling to mic input before VAD/STT processing.
    Output goes directly to speakers at 48kHz.

    Args:
        params: Transport configuration.
        gain: Linear gain multiplier for input audio. Default 10.0 (+20dB).
    """

    def __init__(self, params: LocalAudioTransportParams, gain: float = 10.0):
        super().__init__()
        self._params = params
        self._gain = gain
        self._pyaudio = pyaudio.PyAudio()
        self._input: Optional[GainAudioInputTransport] = None
        self._output: Optional[LocalAudioOutputTransport] = None

    def input(self) -> FrameProcessor:
        """Get the gain-boosted, resampled input transport."""
        if not self._input:
            self._input = GainAudioInputTransport(
                self._pyaudio, self._params, self._gain
            )
        return self._input

    def output(self) -> FrameProcessor:
        """Get the output transport."""
        if not self._output:
            self._output = LocalAudioOutputTransport(self._pyaudio, self._params)
        return self._output
