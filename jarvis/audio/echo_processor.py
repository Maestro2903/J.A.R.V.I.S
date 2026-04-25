"""Echo processor — converts STT transcriptions into TTS speak commands.

Bridges the gap between WhisperSTTService (outputs TranscriptionFrame)
and KokoroTTSService (expects TTSSpeakFrame). Used for Phase 1 echo testing.
"""

from loguru import logger

from pipecat.frames.frames import Frame, TranscriptionFrame, TTSSpeakFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class EchoProcessor(FrameProcessor):
    """Converts TranscriptionFrame → TTSSpeakFrame for echo bot testing.

    When it receives a transcription from STT, it logs the text and
    pushes a TTSSpeakFrame so the TTS engine speaks it back.
    """

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames, converting transcriptions to TTS commands."""
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            text = frame.text.strip()
            if text:
                logger.info(f"🎤 Heard: \"{text}\"")
                # Convert transcription to a TTS speak command
                tts_frame = TTSSpeakFrame(text=text)
                await self.push_frame(tts_frame, direction)
        else:
            # Pass all other frames through unchanged
            await self.push_frame(frame, direction)
