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
* **Windows (3.11.9)**
  * **Python:** 3.11.9 (tested and verified; supports >=3.10,<3.13).
    * Go to: "https://www.python.org/downloads/release/python-3119/"
    * Click on the link for "Windows installer (64-bit)" 
    * Click 'Save' being sure to note where you are saving the file.
    * Browse to the python installation file you downloaded, python-3.11.9-amd64.exe, and double-click on it.
    * Important: On the very first screen of the installer, check the box at the bottom that says "Add python.exe to PATH" before clicking Install Now.
    * Follow all instructions in the installer.
    * Click Close once setup finishes—no further Python updates are needed.
* **Linux (3.11.18+):**
  * Install the latest Python 3.11 release directly via Conda/Miniconda (conda create -n chatterbox python=3.11), pyenv, or your distribution's package manager (for example, sudo apt install python3.11 python3.11-venv on Ubuntu/Mint via the deadsnakes PPA).
* **Git** 
  * Go to: "https://git-scm.com/install/windows"
  * Select the version for your OS, or 'Click here to download' for the latest version for Windows.
  * Click 'Save' noting where you placed the file.
  * Browse to the file you saved, EXAMPLE: git-2.56.1.2-64-bit.exe, and double-click.
  * Click Next through all default options (the defaults work out of the box), then click Install and Finish.
* **NVIDIA GPU Drivers (Recommended) else download the GPU drivers for your video card:**
  * Go to:  "https://www.nvidia.com/en-us/geforce/game-ready-drivers/"
  * Click on either "Download for Desktop" or "Download for Laptop" as appropriate to your system.
  * Click 'Save' noting where you placed the file.
  * Browse to the file you saved, EXAMPLE: 621.14-desktop-win10-win11-64bit-international-dch-whql.exe, and double-click.
  * Follow Installer instructions and finish.
* **Hugging Face** model weights.
* **PyTorch:** 2.14.1+cu126 (or matching CUDA wheel for your NVIDIA GPU).

### Step 1: Clone the Repository
* **1. Choose a short folder location** on a drive with plenty of free space (for example, C:\Games or D:\Gaming).
  * Important: Do not put this inside Documents, Desktop, Downloads, or Program Files. Deep folder paths or OneDrive-synced folders can cause Windows path-length errors and permission issues.
* **2. Create and open that folder** in Windows File Explorer (for example, open D:\ and create a new folder named Gaming, then double-click to open it).
* **3. Open PowerShell inside that exact folder:**
  * Click once on the empty space in the File Explorer address bar at the top of the window (to the right of D:\Gaming) so the path highlights in blue.
  * Type powershell and press Enter.
  * A blue or black terminal window will open. Verify that the prompt at the bottom matches your folder (for example, PS D:\Gaming).
  * (Alternative method: Open the Windows Start Menu, type PowerShell, open it, and type cd "D:\Gaming" with quotes around your path, then press Enter).
* **4. Clone the repository** by pasting this command into PowerShell (right-click inside the PowerShell window to paste) and pressing **Enter:**


```powershell

git clone https://github.com/elgordo371/chatterbox.git

```
*  **5. Move into the new chatterbox folder** that Git just created:


```powershell

cd chatterbox

```

### Step 2: Create & Activate a Virtual Environment & Install Dependencies
Stay in the same PowerShell window from Step 1 (make sure your prompt still ends in \chatterbox, such as PS D:\Gaming\chatterbox).

* **1. Allow PowerShell to run local environment scripts** (Windows 10/11 Home blocks this by default):


```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```
  (If PowerShell asks for confirmation, type Y and press Enter).
* **2. Create and activate your isolated Python environment (venv):**


```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
* **Verify:** You should now see (venv) in green or white at the very front of your PowerShell line, like (venv) PS D:\Gaming\chatterbox>. (If you don't see (venv), stop here and re-run .\venv\Scripts\Activate.ps1 before continuing).

Linux (Bash):

```bash
python3 -m venv venv
source venv/bin/activate
```

* **3. Upgrade pip (Python's package installer):**


```powershell
pip install --upgrade pip
```

* **4. Install PyTorch with NVIDIA GPU (CUDA) support:**
  * **For most NVIDIA GPUs (GTX 10-series through RTX 40-series):**


```powershell
pip install torch==2.14.1 torchvision==0.29.1 torchaudio==2.14.1 --index-url https://download.pytorch.org/whl/cu126
```

  * **For NVIDIA RTX 50-series GPUs (RTX 5070 / 5080 / 5090):**
  

```powershell
pip install torch==2.14.1 torchvision==0.29.1 torchaudio==2.14.1 --index-url https://download.pytorch.org/whl/cu130
```
(Note: This download is around 2.5–3 GB and may take a few minutes depending on your internet speed).

* **5. Install the Chatterbox engine and server packages:**
  

```powershell
pip install -e .
pip install fastapi uvicorn soundfile safetensors python-multipart
```

### Step 3: Download Required Hugging Face Model Weights
* **1. Download the Chatterbox-Turbo model files** from Hugging Face:
  * Visit the ResembleAI/chatterbox-turbo Hugging Face Repository (https://huggingface.co/ResembleAI/chatterbox-turbo/tree/main) and download the model files: 
    * t3_turbo_v1.safetensors
	* s3gen.safetensors
	* ve.safetensors
	* tokenizer.json
	* vocab.json
	* merges.txt
	* added_tokens.json
	* special_tokens_map.json
	* tokenizer_config.json
	* conds.pt
	
* **2. Place all downloaded files directly inside chatterbox\pretrained_models\:**
  * Open your pretrained_models folder inside the main chatterbox directory:
  
  EXAMPLE:
  D:\Gaming\chatterbox\pretrained_models\
  
  * Move or paste **all** of the downloaded Hugging Face files directly into pretrained_models\ (overwriting the placeholder merges.txt if prompted).
  * Important: Put the files **directly** inside pretrained_models\. Do not put them inside a subfolder like pretrained_models\chatterbox-turbo\, or the server will not find them at startup.

* **3. Optional — Using a Custom Skyrim Accent Checkpoint:**
  * If you also have a fine-tuned Skyrim accent .safetensors file, place that single .safetensors file inside chatterbox\checkpoints\skyrim_accent_fix\:
  
  EXAMPLE:
  D:\Gaming\chatterbox\checkpoints\skyrim_accent_fix\
  
  NOTE:  I have observed that sometimes the accent of the cloned voices drifts into various British and Australian accents though the voice seeds were nordic or American.  I am experimenting with making a Low Rank Adaptation version of the safetensors to correct that.  When I feel the quality is enough improved I will paste a link to them on hugging face here.  Otherwise you only need to use this option if you have made your own adaptation file or have access to one.
  
  * Keep all the base Hugging Face files (s3gen.safetensors, ve.safetensors, tokenizer files, etc.) inside pretrained_models\, then update active_checkpoint = in config.ini to match your custom filename.
  
### Step 4: Start the Server
**Option A: Windows (One-Click Launcher — Recommended)**
  * Open your chatterbox folder (for example, D:\Gaming\chatterbox\) and **double-click start_server.bat.**
  * (Tip: You can right-click start_server.bat and select **Send to > Desktop (create shortcut)** or add it as an executable inside Mod Organizer 2 for easy access).

**Option B: Windows (Manual Launch via PowerShell)**
  * Open PowerShell inside your chatterbox folder, activate the virtual environment, and start the server:
  

```powershell
.\venv\Scripts\Activate.ps1
python server.py
```

**Option C: Linux (Local Terminal or Headless Server)**
  * **Starting locally (or inside a new tmux session on a headless server):**
  

```bash
cd ~/chatterbox
conda activate chatterbox   # or: source venv/bin/activate
tmux new -s chatterbox-runtime
python server.py
```

  * **Detaching without stopping the server:** Press Ctrl + b, release both keys, and then press d. The server will continue running in the background after you close your terminal or SSH window.
  * **Reconnecting to a running headless server over SSH:**


```bash
ssh -t linuxuser@192.168.1.100 "tmux a -t chatterbox-runtime"
```
(Replace linuxuser and 192.168.1.100 with your Linux server's username and local IP address).

**Verifying Startup & Shutting Down**
* **What to look for:** After a few seconds of loading the model onto your GPU, you should see:

```bash
[HARDWARE] NVIDIA CUDA detected. Activating primary GPU acceleration.
...
INFO:     Uvicorn running on http://127.0.0.1:7860 (Press CTRL+C to quit)
```

* **Shutting down:** Leave the terminal window (or tmux session) running while you play Skyrim. When you are finished, click inside the active window and press Ctrl + C to stop the server cleanly.

### Step 5. Configure the Server (config.ini)
Your server's settings are controlled by config.ini, which must be located directly inside your main chatterbox root folder—right next to server.py (for example, D:\Gaming\chatterbox\config.ini).
Open config.ini in Notepad (or any plain text editor) to review or adjust its settings:
* **[NETWORK] (server_ip and server_port)**
  * **Same PC as Skyrim (Default):** Leave server_ip = 127.0.0.1 and server_port = 7860.
  * **Separate Dedicated / Headless Server on Your Local Network:** Set server_ip = 0.0.0.0 (so the server listens for incoming connections from your gaming PC) and note your server machine's local LAN IP address (for example, 192.168.1.100). Make sure Windows Firewall or ufw allows TCP traffic on port 7860.
* **[RETENTION] (max_cache_size_mb)**
  * Controls the maximum disk space used by the permanent .wav voice cache (10240 MB = 10 GB by default). When this limit is exceeded on startup, the server automatically purges the least-recently-used audio files.
  * **Recommendation:** Keep this between **4096** (4 GB) and **10240** (10 GB) so repeated NPC lines play back with zero latency without filling up your drive.
* **[STORAGE] (cache_directory)**
  * Sets where generated .wav files are permanently cached.
  * **Recommendation:** Leave this commented out or at its default setting so server.py manages the path automatically. (Only change this if your Documents folder is actively synced by OneDrive and causing file-lock errors).
* **[SETTINGS] (logging_level)**
  * Set to INFO for normal gameplay. Change to DEBUG only if you are troubleshooting a connection or audio issue and need verbose console output.
* **[MODELS] (active_checkpoint) — Advanced Users Only**
  * Defaults to t3_turbo_v1.safetensors. **Changing this setting is for expert users only—modify at your own risk.**
  
### Step 6. Configure SkyrimNet
1. Launch Skyrim (with SkyrimNet installed) or open the **SkyrimNet Web UI / Configuration Menu**.
2. Navigate to the **Text-to-Speech (TTS)** provider settings.
3. Select **Chatterbox** (or **Gradio / OpenAI-Compatible TTS**, depending on your SkyrimNet version) as your active TTS backend.
4. Set the **Server URL** to match your config.ini network configuration:
	* **Same PC:** http://127.0.0.1:7860
	* **Separate Linux/Windows Server on LAN:** http://<SERVER_LAN_IP>:7860 (for example, http://192.168.1.100:7860)
5. Save your settings and run SkyrimNet's **Connection Test / Ping**—your server console should immediately log a heartbeat ping and report an active connection.

### Step 7. Configure Fuz-Ro-TTS (Optional Unvoiced Dialogue SKSE Plugin)
If you are using **Fuz-Ro-TTS** to automatically voice unvoiced vanilla or modded Skyrim dialogue alongside this server:
1. **Install the Plugin:** Install the Fuz-Ro-TTS mod archive through **Mod Organizer 2** or **Vortex** (or extract its Data\ folder into your Skyrim directory). Ensure **Address Library for SKSE Plugins** is installed for your Skyrim version (SE 1.5.97, AE 1.6.x, or 1.7.x).
2. **Locate FuzRoTTS.ini:** Open Data\SKSE\Plugins\FuzRoTTS\FuzRoTTS.ini (in your MO2 overwrite/mod folder or Skyrim Data folder) in Notepad.
3. Key Settings to Configure:
	* **[Network] -> ServerURL:** Must match your Chatterbox server address (default: http://127.0.0.1:7860, or http://192.168.1.100:7860 if running on a remote machine—do not include a trailing slash).
	* **[Network] -> TimeoutSeconds:** Maximum seconds to wait for audio generation before timing out.
	* **[Voices] -> AutoExtractMissingVoices:** Set to true (default) so Fuz-Ro-TTS automatically extracts clean 5–20 second voice reference seeds from your active .bsa archives and loose voice folders into Data\SKSE\Plugins\FuzRoTTS\Voices\ on startup. (First launch takes a moment to scan your load order; subsequent launches load instantly from VoiceSeedsCache.ini unless your load order changes).
	* **[Dialogue] -> EnablePlayerSpeech:** Set to true to voice your player character's dialogue choices. To use your own custom voice for the player, place a clean 5–15 second .wav recording named Player.wav inside Data\SKSE\Plugins\FuzRoTTS\Voices\.
	* **[Dialogue] -> EnableTalkingActivators & EnableAnimalSpeech:** Toggle true or false to control whether talking statues/objects or creature voice types (`Cr*`) are voiced.
	* **[Dialogue] -> ResponseDelayMs & MaxResponseWaitMs:** Controls the natural conversational pause (default 500 ms) before an NPC replies and the cutoff window (default 5000 ms) for discarding delayed ambient lines.
	* **[LipSync] -> Enabled:** Set to true (default) to generate matching .lip facial animation files alongside synthesized .wav dialogue. **DO NOT set to true if "Better Facial Animations" is installed.**
	* **[Logging] -> LogLevel:** Keep at info for normal play (debug or trace for troubleshooting). Logs are written to Documents\My Games\Skyrim Special Edition\SKSE\FuzRoTTS.log.

## License & Acknowledgements

* Licensed under the **MIT License** (see LICENSE).
* Built on [Resemble AI Chatterbox](https://github.com/resemble-ai/chatterbox) and inspired by [langfod/chatterbox](https://github.com/langfod/chatterbox) and [devnen/Chatterbox-TTS-Server](https://github.com/devnen/Chatterbox-TTS-Server).
