# OmniHermit

> Local unified AI inference platform — LLM, Image Generation, Video Generation, TTS Voice Cloning in one place.

> 本地统一 AI 推理平台 — LLM 对话、文生图、视频生成、TTS 语音克隆，一站集成。

---

## Overview

OmniHermit is a self-hosted AI workstation that runs entirely on your local machine. It provides a clean web interface for four distinct AI modalities, all sharing a single GPU through an exclusive memory scheduler — only one model occupies VRAM at any given time.

- **LLM Chat** — GGUF (llama-cpp-python) and Safetensors (transformers) dual backends, streaming output, document attachment, vision multimodal, controllable thinking mode
- **Image Generation** — Stable Diffusion 1.5 / XL with automatic architecture fallback, streaming denoise preview, configurable sampler/CFG/seed
- **Video Generation** — Diffusers-based pipeline supporting CogVideoX, SVD, AnimateDiff, Wan2.1 and more
- **TTS Voice Cloning** — Qwen3-TTS with custom voice support

## Architecture

```
Client (React + TypeScript + Vite)
  |
  v
FastAPI Server (:8087)
  |
  v
ModelScheduler (exclusive VRAM state machine)
  |
  +-- LLMEngine      (GGUF / Transformers)
  +-- ImageEngine     (Diffusers, SD1.5/XL)
  +-- VideoEngine     (Diffusers, model-agnostic)
  +-- TTSEngine       (Qwen3-TTS)
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.10 + FastAPI + uvicorn |
| Frontend | React 19 + TypeScript + Vite + Tailwind CSS v4 + shadcn/ui |
| LLM Engine | llama-cpp-python (GGUF), transformers (Safetensors) |
| Image Engine | diffusers (Stable Diffusion) |
| Video Engine | diffusers (CogVideoX / SVD / AnimateDiff / Wan) |
| TTS Engine | qwen-tts (Qwen3-TTS) |

## Project Structure

```
OmniHermit/
├── main.py                  # Entry point (--mode api|gradio)
├── server.py                # FastAPI backend (port 8087)
├── webui.py                 # Gradio WebUI (optional, mountable at /webui)
├── core/
│   ├── scanner.py           # ModelScanner — discovers models in models/
│   ├── scheduler.py         # ModelScheduler — VRAM exclusive state machine
│   ├── updater.py           # llama-cpp-python upgrade helper
│   ├── image_describer.py   # Image-to-text bridge for pure LLM
│   └── database.py          # SQLite persistence layer
├── engines/
│   ├── base_engine.py       # Abstract base class
│   ├── llm_engine.py        # LLM inference (GGUF + Transformers)
│   ├── image_engine.py      # Image generation (SD1.5/XL)
│   ├── video_engine.py      # Video generation (diffusers)
│   └── tts_engine.py        # TTS (Qwen3-TTS)
├── api/
│   └── auth_history.py      # Auth & conversation history API
├── models/
│   ├── llm/                 # LLM models (GGUF or Safetensors)
│   ├── image/               # Image models (.safetensors)
│   ├── video/               # Video models (diffusers format)
│   └── tts/                 # TTS models (qwen-tts format)
├── desktop_app/
│   └── frontend/            # React frontend application
│       ├── src/
│       │   ├── App.tsx
│       │   ├── components/
│       │   ├── hooks/
│       │   ├── lib/
│       │   └── types/
│       ├── package.json
│       └── vite.config.ts
├── bin/sox/                 # SoX audio processing binary
├── requirements.txt
└── setup_env.py             # Environment installation script
```

## Quick Start

### Prerequisites

- Python 3.10+
- Node.js 18+
- CUDA-capable GPU (8GB+ VRAM recommended)
- Visual Studio Build Tools (Windows, for llama-cpp-python compilation)

### JWT Signing Secret

The backend uses `OMNIHERMIT_JWT_SECRET` when it is set. For zero-configuration local use, the first backend start generates a cryptographically secure random secret in `data/.jwt_secret` and reuses it across restarts. This file is ignored by Git and must not be shared or committed.

For external deployments, set `OMNIHERMIT_JWT_SECRET` to a unique random value of at least 32 bytes. Changing the signing secret invalidates all existing login tokens.

### Backend

```bash
# Install Python dependencies
pip install -r requirements.txt

# Install llama-cpp-python with CUDA support
python setup_env.py

# Start the server
python server.py
# Server runs at http://0.0.0.0:8087
```

### Frontend

```bash
cd desktop_app/frontend
npm install
npm run dev
# Frontend runs at http://localhost:5173 (proxies API to :8087)
```

### Model Placement

Each model occupies a subdirectory under `models/{modality}/`:

```
models/llm/Qwen3.5-0.8B/          # GGUF format
models/llm/Qwen3.5-4B/            # Safetensors format
models/image/majicmixRealistic_v7/ # Stable Diffusion checkpoint
models/video/CogVideoX-2b/         # Diffusers pipeline
models/tts/Qwen3-TTS-12Hz-0.6B-Base/  # Qwen3-TTS
```

The `ModelScanner` auto-detects format by scanning for `config.json` (Transformers), `*.gguf`, `*.safetensors`, or `*.pt` files.

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/models/list` | List all available models |
| GET | `/api/models/list/{modality}` | List models by modality |
| GET | `/api/status` | System status |
| POST | `/api/chat/completions` | LLM chat (SSE streaming) |
| POST | `/api/upload` | File upload (images + documents) |
| POST | `/api/image/describe` | Image-to-text description |
| POST | `/api/generate/image` | Text-to-image generation |
| POST | `/api/generate/image/stream` | Text-to-image (SSE streaming preview) |
| POST | `/api/generate/video` | Video generation |
| POST | `/api/generate/tts` | Text-to-speech |
| POST | `/api/models/refresh` | Refresh model list |
| POST | `/api/engine/upgrade` | Upgrade llama-cpp-python |

## Design System

The frontend follows a "Liquid Crystal" design language:

- Glass-morphism panels with `backdrop-blur`
- Slate cold-gray palette, no saturated purple
- Flex-based centering (not `max-w + mx-auto`)
- Capsule-shaped user bubbles, plain-text AI messages
- 5px ultra-thin scrollbars

## License

This project will be released under the MIT License. Currently private for copyright registration purposes.

---

OmniHermit is a local-first AI workstation. No data leaves your machine.
