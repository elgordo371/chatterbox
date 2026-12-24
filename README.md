# Chatterbox Turbo TTS Server for SkyrimNet

A self-hosted **FastAPI** text-to-speech backend built on **Resemble AI's Chatterbox-Turbo (350M)** architecture, tailored for real-time dialogue synthesis in **SkyrimNet**.

This server provides both **Gradio-compatible polling endpoints** (`/gradio_api/...`) and an **OpenAI-style speech endpoint** (`/v1/audio/speech`), supporting either single-PC play or dedicated secondary-PC TTS offloading over a local network.

---

## Key Features & Architecture

* **Chatterbox-Turbo Engine (`350M`):** Single-step speech-token-to-mel decoding with native paralinguistic tags (`[laugh]`, `[chuckle]`, `[cough]`) and zero-shot voice cloning.
* **SkyrimNet Heartbeat & Short-Phrase Protection:**
  * Intercepts `ping` and `empty_100ms.wav` health checks with zero GPU overhead.
  * Automatically pads short incoming phrases (`< 2` characters) and loops short reference voice clips (`< 5.2s` up to `~5.5s`) to satisfy Chatterbox's minimum audio prompt length.
* **Intelligent Caching Engine:**
  * **MD5 Audio Deduplication & LRU Cache:** Hashes `(reference_voice_filename + input_text)` to generate a deterministic filename (`cached_<hash>_<voice>.wav`) in `GLOBAL_CACHE_DIR`. Repeated lines bypass the GPU completely and serve in near-zero latency.
  * **No Calendar Expiration (Access-Frequency Based):** Cached files do not expire by calendar age. Instead, every cache hit updates the file's access timestamp (`os.utime`), keeping frequently heard NPC lines alive indefinitely.
  * **Startup Directory Cap & LRU Sweep:** At server startup, `server.py` recursively scans `GLOBAL_CACHE_DIR` for `.wav` files. If total size exceeds `max_cache_size_mb` (default `10240` MB / 10 GB), it sorts files by oldest last-access time (`st_atime`) and deletes the least-recently-used files until total size drops back below the cap (skipping any file currently locked by the game). Setting `max_cache_size_mb = 0` disables cleanup.
* **Safe Boot Logging:**
  * **Stage 1 Baseline Logger:** Initializes console logging at `INFO` level before touching `config.ini` or hardware drivers so startup failures are always visible.
  * **Dynamic Telemetry Reconfiguration:** Once `config.ini` is parsed, it dynamically updates the log level to match `[SETTINGS] logging_level` (`DEBUG`, `INFO`, `WARNING`, or `ERROR`), falling back safely to built-in defaults if `config.ini` is missing or malformed.
* **Multi-System Architecture & Supported Environments:**
  * **Operating Systems:** Windows (defaults cache to `%USERPROFILE%\Documents\My Games\Skyrim Special Edition\chatterbox\cache\audio_output`) and Linux/macOS (defaults cache to `~/.config/chatterbox/cache/audio_output`).
  * **Deployment Topologies:** Runs either locally alongside Skyrim (`server_ip = 127.0.0.1`) or offloaded to a dedicated secondary Linux/Windows server on your LAN (`server_ip = 0.0.0.0` or host LAN IP) to free up RAM and VRAM on your gaming PC.
* **Multi-GPU & Compute Backend Support:**
  * **Automatic Hardware Selection:** Probes hardware at boot in priority order:
    1. **NVIDIA CUDA** (`cuda`) — primary tensor acceleration.
    2. **AMD ROCm / HIP** (`torch.version.hip`) — mapped to PyTorch's CUDA backend.
    3. **Apple Silicon MPS** (`mps`) — Metal Performance Shaders on macOS.
    4. **Multi-Threaded x86 CPU** (`cpu`) — automatic fallback if no GPU accelerator is detected.
* **Dynamic Checkpoint Vocabulary Resizer:** Inspects `text_emb.weight` dimensions in `.safetensors` checkpoints and resizes/pads `T3` layers in VRAM (`50276` -> `52260`) to support both base Resemble AI weights and allow later upgrade with custom fine-tuned voice synthesis checkpoints.
* **Resource Usage & Synthesis Rates:**
  * **System RAM Footprint:** ~3.9 GB observed under Linux Mint during active operation.
  * **GPU VRAM Footprint:** ~2.5 GB – 3.5 GB in Float32 mode (`t3`, `ve`, and `s3gen` bound to GPU).
  * **Zero-Day First-Generation Cloning Rate (Cache Miss):**
    * **NVIDIA RTX 5080:** ~1 – 3 seconds per dialogue line.
    * **NVIDIA GTX 1080:** ~4 – 10 seconds per dialogue line.
    * **Subsequent Cache Hits:** Instantaneous disk copy (< 50 ms).
* **Bundled Skyrim Voice Seeds:** Includes 19 starter `.wav` reference voice files in `reference/` (including `maleguard.wav` and `maleeventoned.wav`) for immediate out-of-the-box operation.


---

## Configuration (`config.ini`)

Runtime settings are controlled via `config.ini` in the repository root. If `config.ini` is absent, the server uses built-in defaults.

* **`[STORAGE]` -> `cache_directory`**: Folder where permanent synthesized `.wav` files are stored. Leave commented out to use the OS default (`Documents\My Games\Skyrim Special Edition\chatterbox\cache\audio_output` on Windows; `~/.config/chatterbox/cache/audio_output` on Linux).
* **`[RETENTION]` -> `max_cache_size_mb`**: Maximum permanent cache size in MB (default `10240` = 10 GB). At startup, oldest unaccessed `.wav` files are deleted if exceeded. Set to `0` to disable cleanup.
* **`[NETWORK]` -> `server_ip`**: IP address the FastAPI/Uvicorn server binds to (default `127.0.0.1`). Use `127.0.0.1` for local play or your host LAN IP / `0.0.0.0` for a dedicated TTS PC.
* **`[NETWORK]` -> `server_port`**: Listening port (default `7860`, matching standard Gradio/SkyrimNet defaults).
* **`[MODELS]` -> `active_checkpoint`**: Active T3 weights filename (default `t3_turbo_v1.safetensors` inside `pretrained_models/`). Any other filename is resolved from `checkpoints/skyrim_accent_fix/`.
* **`[SETTINGS]` -> `logging_level`**: Console log verbosity: `DEBUG`, `INFO`, `WARNING`, or `ERROR` (default `INFO`).

---

## API Endpoints & Compatibility Matrix

This server is purpose-built for **SkyrimNet** and compatible Gradio/FastAPI audio clients. Review the schema and compatibility rules below before connecting another TTS application.

### Supported Endpoints

* **POST /gradio_api/upload**: Uploads reference voice .wav files into dataset/preprocess/voice_seeds/ and loops any clip shorter than 5.2s up to ~5.5s.
* **POST /gradio_api/call/generate_audio**: Primary SkyrimNet Gradio-compatible synthesis endpoint. Accepts a Gradio data array, runs TTS inference (or cache lookup), and returns {"event_id": "<hex>"}.
* **GET /gradio_api/call/generate_audio/{event_id}**: Polling endpoint returning completion status ("is_generating": false) and the download URL for the generated .wav.
* **GET / HEAD /gradio_api/file={filename}**: Serves synthesized .wav files from dataset/preprocess/generated_staging/ (with path-traversal protection).
* **POST /v1/audio/speech**: Lightweight OpenAI-style JSON endpoint for direct synthesis requests.

### Request & Response Schemas

#### 1. Gradio-Compatible Synthesis (POST /gradio_api/call/generate_audio)
Request body (application/json):

```json
{
  "data": [
    {
      "path": "maleguard.wav",
      "meta": {
        "orig_name": "maleguard.wav",
        "_files": ["maleguard.wav"]
      }
    },
    "Never should have come here!"
  ]
}
```

* data[1] (string): Dialogue text to synthesize. If "ping", "", or "[]", the server bypasses GPU inference and stages a heartbeat response.
* data dict object: Reference voice filename (meta._files[0] or path). Falls back to maleeventoned.wav if omitted or set to an "empty" placeholder.
* Response (200 OK): {"event_id": "<hex>"}

#### 2. Poll Job Status (GET /gradio_api/call/generate_audio/{event_id})
Response (200 OK):

```json
{
  "text": "<event_id>_maleguard.wav",
  "url": "http://127.0.0.1:7860/gradio_api/file=<event_id>_maleguard.wav",
  "path": "<event_id>_maleguard.wav",
  "event_id": "<event_id>",
  "is_generating": false
}
```

#### 3. Direct JSON Endpoint (POST /v1/audio/speech)
Request body (application/json):

```json
{
  "model": "chatterbox-turbo",
  "input": "What is it? Dragons?",
  "voice": "maleguard.wav",
  "speed": 1.0
}
```

* Response (200 OK): Returns {"event_id": "<hex>"} (or {"status": "UP"} if input is "ping").
* Download the resulting audio file via GET /gradio_api/file=<event_id>_<voice>.wav.

### What Works vs. What Is Not Supported

* **Supported:**
  * English zero-shot voice cloning using Chatterbox-Turbo (24 kHz mono .wav output).
  * Native Turbo paralinguistic tags ([laugh], [chuckle], [cough], etc.).
  * Automatic voice lookup order: dataset/preprocess/voice_seeds/ -> reference/ -> 500 error if missing.
  * Automatic reference audio pre-padding (< 5.2s looped to ~5.5s) and short-text expansion.
* **Not Supported / Ignored:**
  * **No Web UI:** Headless API server only; no Gradio browser frontend is mounted at /.
  * **No Raw Audio Stream on /v1/audio/speech:** Returns a JSON event_id that must be fetched via /gradio_api/file={event_id}_{voice} rather than streaming raw audio bytes in the POST body.
  * **Ignored Parameters:** speed, temperature, exaggeration, cfg_weight, and min_p are either ignored by ChatterboxTurboTTS or not exposed on the API routes.
  * **English Only:** Multilingual (mtl_tts.py) and Voice Conversion (vc.py) modules exist in src/chatterbox/ from upstream, but server.py loads ChatterboxTurboTTS exclusively.

---

## Installation & Setup

### Prerequisites
* **Python:** 3.11.17 (tested and verified; supports >=3.10,<3.13).
* **PyTorch:** 2.14.1+cu126 (or matching CUDA wheel for your NVIDIA GPU).
* **Git** and **Hugging Face** model weights.

### Step 1: Clone the Repository

```bash
git clone https://github.com/elgordo371/chatterbox.git
cd chatterbox
```

### Step 2: Create & Activate a Virtual Environment

Windows (PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Linux (Bash):

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install PyTorch (2.14.1+cu126) & Dependencies
Install your CUDA-enabled PyTorch wheel first so pip does not pull a CPU-only build:

```bash
pip install --upgrade pip
pip install torch==2.14.1 torchaudio==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -e .
```

### Step 4: Download Required Hugging Face Model Weights
Create a pretrained_models folder in the repository root (chatterbox/pretrained_models/) and download the official **Resemble AI Chatterbox-Turbo** model files from [https://huggingface.co/ResembleAI/chatterbox-turbo](https://huggingface.co/ResembleAI/chatterbox-turbo):

* t3_turbo_v1.safetensors
* s3gen_meanflow.safetensors
* ve.safetensors
* tokenizer.json, vocab.json, merges.txt, tokenizer_config.json, special_tokens_map.json, added_tokens.json
* conds.pt (optional built-in default conditioning)

You can download the entire model folder directly via the Hugging Face CLI:

```bash
pip install huggingface_hub
huggingface-cli download ResembleAI/chatterbox-turbo --local-dir ./pretrained_models
```

### Step 5: Configure & Launch the Server
1. Edit config.ini to set your server_ip (127.0.0.1 for local play, or your host LAN IP for a secondary TTS PC) and cache_directory.
2. Start the server:

```bash
python server.py
```

3. In **SkyrimNet**, configure the TTS endpoint to http://<server_ip>:7860 (matching [NETWORK] in config.ini).

---

## License & Acknowledgements

* Licensed under the **MIT License** (see LICENSE).
* Built on [Resemble AI Chatterbox](https://github.com/resemble-ai/chatterbox) and inspired by [langfod/chatterbox](https://github.com/langfod/chatterbox) and [devnen/Chatterbox-TTS-Server](https://github.com/devnen/Chatterbox-TTS-Server).
