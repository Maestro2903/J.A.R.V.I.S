import asyncio
import signal
import sys

from loguru import logger


# Configure loguru for clean output
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - <level>{message}</level>",
    level="DEBUG",
)


async def main():
    """Main entry point — starts the Jarvis echo pipeline."""
    from jarvis.utils.config import load_config
    from jarvis.pipeline import build_echo_pipeline
    from pipecat.pipeline.base_task import PipelineTaskParams

    logger.info("=" * 50)
    logger.info("🤖 J.A.R.V.I.S — Phase 1: Echo Bot")
    logger.info("=" * 50)
    logger.info("Speak into your microphone. I'll repeat what you say.")
    logger.info("Press Ctrl+C to exit.")
    logger.info("")

    # Load configuration
    config = load_config()
    logger.info(f"STT model: {config.stt.model} | TTS voice: {config.tts.voice}")

    # Build the pipeline
    task, transport = build_echo_pipeline(config)

    # Handle graceful shutdown
    loop = asyncio.get_running_loop()

    def signal_handler():
        logger.info("🛑 Shutting down...")
        loop.create_task(task.cancel())

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, signal_handler)

    # Run the pipeline with event loop params
    try:
        await task.run(PipelineTaskParams(loop=loop))
    except asyncio.CancelledError:
        pass
    finally:
        logger.info("👋 Jarvis shutting down. Goodbye.")


if __name__ == "__main__":
    asyncio.run(main())
