# J.A.R.V.I.S

A local voice assistant for macOS, built on [Pipecat](https://github.com/pipecat-ai/pipecat). It listens through the microphone, transcribes speech on the CPU with Whisper and talks back with Kokoro TTS. Gemini Flash is the main model, with Qwen 2.5 running locally through Ollama as the fallback.

**Status: work in progress.** The part that runs today is the Phase 1 echo pipeline, which hears you, transcribes you and says it back. It tests the whole audio loop end to end. The LLM router and the tool layer below are written and are the next pieces to wire into the pipeline.

## How it works

```
Mic (48 kHz, 10x gain) -> Silero VAD -> Whisper small (int8, CPU) -> [LLM] -> Kokoro TTS -> Speaker
```

- **Audio.** A custom transport opens the mic at 48 kHz (the macOS native rate), boosts it 10x and resamples to 16 kHz for Silero VAD and Whisper.
- **Speech to text.** Whisper `small` with int8 quantization on the CPU. In `config.yaml`, `base` was too inaccurate for live mic audio and `medium` too slow without a GPU.
- **Text to speech.** Kokoro, with the `af_heart` voice by default.
- **LLM router** (`jarvis/llm/router.py`). Gemini Flash is the primary model. Any Gemini failure (network, timeout or API error) falls back to the local Qwen model without a break, and with no `GEMINI_API_KEY` set it runs fully local.
- **Tools** (`jarvis/tools/`). Open, close and focus apps, create folders and files, write files and list directories.
- **Safety layer** (`jarvis/tools/safety.py`). Deny by default. Paths are resolved, symlinks included, and must sit inside a whitelist (Documents, Desktop, Downloads, Projects, Developer, Code and the project folder). Apps and file extensions come from allow lists, and nothing runs through a shell.

## Run it

You need macOS, Python 3.13 and [uv](https://docs.astral.sh/uv/). For the local fallback, install [Ollama](https://ollama.com) and pull the model named in `config.yaml`.

```bash
cp .env.example .env    # add GEMINI_API_KEY, or leave it empty to run fully local
uv sync
uv run python -m jarvis.main
```

Speak into the mic and it repeats what you said. Press Ctrl+C to stop.

## Configuration

`config.yaml` holds the audio settings, the Whisper model, the Kokoro voice, the local LLM and the persona prompt. `persona.md` has the assistant's character notes, and `RESEARCH.MD` has the architecture research behind the design.

## Stack

Python, Pipecat, Whisper, Silero VAD, Kokoro, Gemini, Ollama (Qwen 2.5).
