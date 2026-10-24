import torch
import torchaudio
import os
import sys
import hashlib
import soundfile as sf
import uvicorn
import shutil
import uuid
import configparser
import logging
from datetime import datetime
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from chatterbox.tts_turbo import ChatterboxTurboTTS
from fastapi.staticfiles import StaticFiles
from safetensors.torch import load_file

app = FastAPI(title="SkyrimNet Open-Source Production Server")

# ==============================================================================
# STAGE 1: SAFE BOOT LOGGER (Baseline Initialization)
# ==============================================================================
logging.basicConfig(
    level=logging.INFO, 
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

SERVER_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
config_file = os.path.join(SERVER_ROOT_DIR, "config.ini")


# Standardize the industry-standard game installation path fallback structure dynamically...Let's use SKSE's default location...
if sys.platform == "win32":
    # Absolute Windows Path Match
    USER_PROFILE = os.environ.get("USERPROFILE", "C:/Users/default")
    DEFAULT_SKYRIM_DIR = os.path.join(USER_PROFILE, "Documents", "My Games", "Skyrim Special Edition", "chatterbox", "cache", "audio_output")
else:
    # Safe Unix/Linux Path Match (Falls back to the user's home directory or local project folder)
    HOME_DIR = os.environ.get("HOME", SERVER_ROOT_DIR)
    DEFAULT_SKYRIM_DIR = os.path.join(HOME_DIR, ".config", "chatterbox", "cache", "audio_output")

# ==============================================================================
# MASTER CONFIGURATION BLUEPRINT & DEFAULTS
# ==============================================================================
CONFIG_DEFAULTS = {
    "MODELS": {
        "active_checkpoint": "t3_turbo_v1.safetensors"
    },
    "STORAGE": {
        "cache_directory": DEFAULT_SKYRIM_DIR
    },
    "RETENTION": {
        "max_cache_size_mb": "10240"  # Stored as string matching INI file parsing format
    },
    "NETWORK": {
        "server_ip": "127.0.0.1",
        "server_port": "7860"
    },
    "SETTINGS": {
        "logging_level": "INFO"
    }
}

# Load structural default maps into the config parser engine 
config = configparser.ConfigParser()
for section, options in CONFIG_DEFAULTS.items():
    config[section] = options

ACTIVE_MODEL_NAME = config.get("MODELS", "active_checkpoint")

if os.path.exists(config_file):
    try:
        config.read(config_file)
        
        # 1. Dynamic Telemetry Reconfiguration
        ini_log_level = config.get("SETTINGS", "logging_level").upper()
        numeric_level = getattr(logging, ini_log_level, logging.INFO)
        logging.getLogger().setLevel(numeric_level)
        logging.info(f"[BOOT] Console telemetry verbosity scale set to: {ini_log_level}")
        
        # 2. Extract and Lock Core Variables (No longer loose or scattered)
        ACTIVE_MODEL_NAME = config.get("MODELS", "active_checkpoint")
        logging.info(f"[BOOT] Active model layer selected: {ACTIVE_MODEL_NAME}")
        
    except Exception as err:
        logging.error(f"[BOOT ERROR] Failed to parse config.ini structure. Reverting strictly to master blueprint defaults.", exc_info=True)
else:
    logging.warning(f"[BOOT] config.ini absent at {config_file}. Applying baseline system defaults.")

# 3. Read variables universally out of the synchronized configuration map
GLOBAL_CACHE_DIR = config.get("STORAGE", "cache_directory")
MAX_CACHE_SIZE_MB = config.getint("RETENTION", "max_cache_size_mb")
SERVER_IP = config.get("NETWORK", "server_ip")
SERVER_PORT = config.getint("NETWORK", "server_port")

logging.info(f"[CONFIG LOADED] Network Target: {SERVER_IP}:{SERVER_PORT} | Storage Bank: {GLOBAL_CACHE_DIR}")

def get_optimal_compute_device() -> str:
    # 1. Gold Standard: NVIDIA CUDA Acceleration
    if torch.cuda.is_available():
        logging.info("[HARDWARE] NVIDIA CUDA detected. Activating primary GPU acceleration.")
        return "cuda"
        
    # 2. Silver Standard (AMD): Check if PyTorch was compiled with ROCm/HIP support for AMD hardware
    elif hasattr(torch, "version") and torch.version.hip is not None:
        logging.info("[HARDWARE] AMD ROCm/HIP environment detected. Activating AMD GPU acceleration.")
        return "cuda"  # Note: PyTorch ROCm maps AMD devices directly onto the "cuda" string mapping
        
    # 3. Bronze Standard (Apple): Check for Mac Hardware acceleration
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        logging.info("[HARDWARE] Apple Silicon Metal Performance Shaders detected. Activating MPS.")
        return "mps"
        
    # 4. Fallback: Multi-threaded Vector CPU Execution (Ryzen / Intel Core)
    logging.warning("[HARDWARE] No dedicated tensor accelerator found. Falling back to x86 CPU execution vector kernels.")
    return "cpu"

device = get_optimal_compute_device()


# ==============================================================================
# ENVIRONMENT TOPOLOGY VALIDATION
# ==============================================================================
BASE_MODEL_DIR = os.path.join(SERVER_ROOT_DIR, "pretrained_models")
CUSTOM_CHECKPOINT = os.path.join(BASE_MODEL_DIR, ACTIVE_MODEL_NAME) if ACTIVE_MODEL_NAME == "t3_turbo_v1.safetensors" else os.path.join(SERVER_ROOT_DIR, "checkpoints", "skyrim_accent_fix", ACTIVE_MODEL_NAME)
CACHE_STORAGE_DIR = os.path.join(SERVER_ROOT_DIR, "dataset", "preprocess")

# Split mixed workspaces into strictly separated input and output domains
VOICE_SEEDS_DIR = os.path.join(CACHE_STORAGE_DIR, "voice_seeds")
GENERATED_STAGING_DIR = os.path.join(CACHE_STORAGE_DIR, "generated_staging")
LIVE_STREAMS_DIR = os.path.join(CACHE_STORAGE_DIR, "live_streams")

# Instantiate the clean physical directories on your hard drive instantly at boot
os.makedirs(VOICE_SEEDS_DIR, exist_ok=True)
os.makedirs(GENERATED_STAGING_DIR, exist_ok=True)
os.makedirs(LIVE_STREAMS_DIR, exist_ok=True)
os.makedirs(GLOBAL_CACHE_DIR, exist_ok=True)

app.mount("/file_source", StaticFiles(directory=GENERATED_STAGING_DIR), name="live_streams_static")

# INTELLIGENT CAP ENGINE: Manage storage space by access frequency, not calendar days
if MAX_CACHE_SIZE_MB > 0:
    try:
        # 1. Compile file inventory along with deep recursive access metadata
        cache_inventory = []
        total_cache_bytes = 0
        
        # os.walk deep-dives through the root cache directory and all nested folders
        for root, dirs, files in os.walk(GLOBAL_CACHE_DIR):
            for filename in files:
                if filename.endswith(".wav"):
                    item_path = os.path.join(root, filename)
                    
                    try:
                        file_size = os.path.getsize(item_path)
                        last_access = os.path.getatime(item_path)
                        total_cache_bytes += file_size
                        
                        cache_inventory.append({
                            "path": item_path,
                            "size": file_size,
                            "atime": last_access
                        })
                    except Exception as path_err:
                        # Protects the loop if a game mod locks an individual file mid-read
                        logging.debug(f"[CACHE SCAN] Skipping inaccessible asset {filename}: {path_err}")
        
        current_size_mb = total_cache_bytes / (1024 * 1024)
        logging.info(f"[CACHE ASSESSMENT] Deep-Scan Vault Allocation: {current_size_mb:.2f} MB / {MAX_CACHE_SIZE_MB} MB")
        
        # 2. Trigger an LRU sweep if your storage exceeds limits
        if current_size_mb > MAX_CACHE_SIZE_MB:
            logging.info(f"⚠️ [STORAGE BOUNDARY EXCEEDED] Initiating structural LRU house-cleaning sweep...")
            
            # Sort items so the oldest unaccessed files appear first
            cache_inventory.sort(key=lambda x: x["atime"])
            target_bytes_to_purge = total_cache_bytes - (MAX_CACHE_SIZE_MB * 1024 * 1024)
            purged_bytes = 0
            purged_count = 0
            
            for file_meta in cache_inventory:
                if purged_bytes >= target_bytes_to_purge:
                    break
                try:
                    os.remove(file_meta["path"])
                    purged_bytes += file_meta["size"]
                    purged_count += 1
                except Exception as file_err:
                    logging.warning(f"[SWEEP WARNING] Could not remove locked item {file_meta['path']}: {file_err}")
                    
            logging.info(f"🧹 [SWEEP SUCCESS] Purged {purged_count} low-frequency assets ({purged_bytes / (1024*1024):.2f} MB freed).")
        else:
            logging.info(f"✅ [SWEEP CLEAN] Storage health is safe. No low-frequency assets need to be aged out.")
            
    except Exception as storage_err:
        logging.error(f"⚠️ [SWEEP INTERRUPTED] Could not evaluate storage thresholds: {storage_err}")

logging.info(f"[CACHE INITIALIZED] Active environment bound at: {GLOBAL_CACHE_DIR}\n")

# ==============================================================================
# NEURAL ENGINE BOOTLOADER (Now executing with fully parsed variables)
# ==============================================================================
# Resolve the intended model directory path based on your config choice
TARGET_MODEL_DIR = os.path.join(SERVER_ROOT_DIR, "pretrained_models", ACTIVE_MODEL_NAME.replace(".safetensors", ""))

if os.path.isdir(TARGET_MODEL_DIR):
    logging.info(f"[BOOT] Targeted standalone model folder discovered: {TARGET_MODEL_DIR}")
    active_load_path = TARGET_MODEL_DIR
else:
    logging.info(f"[BOOT] Standalone directory missing. Anchoring to baseline core model directory.")
    active_load_path = BASE_MODEL_DIR

logging.info(f"--- Booting Open Chatterbox Engine onto: {device} ---")
logging.info(f"--- Loading Safetensors file: {CUSTOM_CHECKPOINT} ---")
tts = ChatterboxTurboTTS.from_local(os.path.dirname(CUSTOM_CHECKPOINT), device=device)

# ==============================================================================
# DYNAMIC RESIZER: Safely applies fine-tuning vocabulary matrices in memory
# ==============================================================================
if os.path.exists(CUSTOM_CHECKPOINT):
    logging.info(f"[OVERRIDE] Inspecting and loading custom fine-tuned accent file: {CUSTOM_CHECKPOINT}")
    custom_weights = load_file(CUSTOM_CHECKPOINT)
    
    # === STEP 1: SENSE FILE DIMENSIONS WITH A MINIMUM SAFETY FLOOR ===
    if "text_emb.weight" in custom_weights:
        file_vocab, embedding_dim = custom_weights["text_emb.weight"].shape
        # DYNAMIC FLOOR: Enforce a minimum size of 52260 so it always fits your tokenizer!
        vocab_size = max(file_vocab, 52260)
        logging.info(f"[MODEL ACCENT SELECTION] Sensed architecture dimensions -> File: {file_vocab}, Target: {vocab_size}")
    else:
        vocab_size, embedding_dim = 52260, 1024
        logging.warning(f"[MODEL ACCENT SELECTION] Internal weight key missing. Falling back to default baseline floor: {vocab_size}")
    
    # === STEP 2: DYNAMICALLY RESIZE VRAM SLOTS BEFORE LOADING WEIGHTS ===
    # If the model sitting in VRAM is smaller than our safe vocab_size target, upscale it now!
    if tts.t3.text_emb.weight.shape[0] != vocab_size:
        logging.info(f"🔧 [DYNAMIC RESIZER] Reshaping live model layers from {tts.t3.text_emb.weight.shape[0]} to safe target size ({vocab_size})...")
        tts.t3.text_emb = torch.nn.Embedding(vocab_size, embedding_dim).to(device=device, dtype=torch.float32)
        tts.t3.text_head = torch.nn.Linear(embedding_dim, vocab_size, bias=False).to(device=device, dtype=torch.float32)

    # === STEP 3: CAST PRECISION ARRAY ===
    logging.debug("[OVERRIDE] Casting model tensor precision array from Double to Float32...")
    float32_weights = {k: v.float() for k, v in custom_weights.items()}
    
    # === STEP 4: LAYER-MASKED LOADING (Safely injects weights of any size) ===
    # If we upscaled a 50276 file to a 52260 VRAM slot, we must inject weights using an in-memory pad
    if file_vocab == 50276 and vocab_size == 52260:
        logging.info("🔧 [EMBEDDING MASK] Baseline weights detected. Padding state dict structures to prevent loading mismatches...")
        
        # Load the base weights into the model's temporary VRAM state dict structure
        with torch.no_grad():
            # Create temporary tensors that match the model's new 52260 size
            padded_emb = torch.zeros(vocab_size, embedding_dim, device=device, dtype=torch.float32)
            padded_head = torch.zeros(vocab_size, embedding_dim, device=device, dtype=torch.float32)
            
            # Copy your 50276 raw file weights into the top rows
            padded_emb[:50276].copy_(float32_weights["text_emb.weight"])
            padded_head[:50276].copy_(float32_weights["text_head.weight"])
            
            # Replace the file weights in your dictionary with the padded versions before loading
            float32_weights["text_emb.weight"] = padded_emb
            float32_weights["text_head.weight"] = padded_head

    # Now PyTorch loading will ALWAYS succeed because shapes are perfectly synchronized
    tts.t3.load_state_dict(float32_weights, strict=False)
    logging.info("✅ [DYNAMIC RESIZER SUCCESS] Weights successfully injected into matching architecture dimensions.")

    # === STEP 5: ENFORCE STRICT BOUNDARIES ACROSS SUB-MODULES ===
    logging.debug("[OVERRIDE] Enforcing strict Float32 boundaries across all engine sub-modules...")
    tts.t3.float()
    if hasattr(tts, 've'): tts.ve.float()
    if hasattr(tts, 's3gen'): tts.s3gen.float()
    
    tts.t3.to(device)
    if hasattr(tts, 've'): tts.ve.to(device)
    if hasattr(tts, 's3gen'): tts.s3gen.to(device)
    
    logging.info("[OVERRIDE SUCCESS] All model architectures successfully standardized and bound to GPU!")
else:
    logging.warning("[WARNING] Running baseline templates. Custom safetensors missing.")

    
# ==============================================================================
# 🔤 TEXT VALIDATION & DURATION PADDING UTILITIES
# ==============================================================================

class TTSRequest(BaseModel):
    model: str = "chatterbox-turbo"
    input: str
    voice: str
    speed: float = 1.0
    
    
def expand_short_text_payload(text: str) -> str:
    """Safely expands short text strings to meet the server's minimum audio duration threshold."""
    clean_text = text.strip()
    
    # 1. Handle SkyrimNet's baseline network health check explicitly
    if clean_text.lower() == "ping":
        logging.info("[ROUTER] Handshaking ping packet discovered. Substituting structural validation text.")
        return "This is a test of the text-to-speech system."
        
    # 2. If the phrase is already long enough to clear the 1.5s threshold, return it untouched
    if len(clean_text) >= 2:
        return clean_text
        
    # 3. Looping Expansion Tier: Handle specific punctuation styles safely
    if clean_text.endswith("!"):
        # Strategy C: Exclamation Mark -> Add a breath pause, then repeat for dramatic urgency
        logging.info(f"[ROUTER] Short exclamation detected ('{clean_text}'). Appending paused repetition.")
        return f"{clean_text} ... {clean_text}"
        
    elif clean_text.endswith("?"):
        # Strategy B: Question Mark -> Simple immediate loop
        logging.info(f"[ROUTER] Short question detected ('{clean_text}'). Appending copy loop.")
        return f"{clean_text} {clean_text}"
        
    else:
        # Strategy A: Standard Statement -> Multi-copy loop to ensure adequate length
        logging.info(f"[ROUTER] Short statement detected ('{clean_text}'). Appending triple copy loop.")
        return f"{clean_text} {clean_text} {clean_text}"
        
        
def process_network_health_ping(text_input: any) -> tuple[str, str, bool]:
    """
    Validates if an incoming request is a network status ping.
    Handles strings, lists, or empty structures gracefully.
    Returns: (sanatized_text, fallback_voice, is_ping)
    """
    # 1. High-visibility tracing at the direct gateway threshold
    logging.debug(f"[PING INSPECTOR] Payload received -> Type: {type(text_input).__name__} | Raw Value: {repr(text_input)}")

    # 2. DEFENSIVE TYPE GUARD: Convert untyped empties or wrapped lists into standard strings
    if text_input is None:
        text_input = ""
    elif isinstance(text_input, list):
        if len(text_input) > 0:
            text_input = text_input[0]  # Extract the internal text item safely
        else:
            text_input = ""
            
    # Force absolute string representation to completely eliminate AttributeError risks
    text_str = str(text_input).strip()
    clean_text = text_str.lower()
    
    # 3. STRICT DETECTION: Only evaluate true heartbeat markers as pings
    is_ping = clean_text == "ping" or clean_text == "[]" or clean_text == ""
    
    if is_ping:
        logging.info("👋 [PING DETECTED] Heartbeat token confirmed. Bypassing neural network engine loop.")
        # Return empty text because SkyrimNet does NOT want audio generated for this
        return "ping", "empty_100ms.wav", True
        
    # REAL DIALOGUE: Pass it through completely untouched
    return text_str, "", False

  
def execute_audio_generation_transaction(input_text: str, voice_type_name: str, network_staging_path: str) -> bool:
    """
    Central Core Inference & Caching Engine.
    Handles Deduplication, Cache Hits/Touches, and execution of the neural network on hardware.
    """
    try:
        # 1. Standardize and resolve the physical file suffix requirements
        requested_filename = f"{voice_type_name}.wav" if not voice_type_name.endswith(".wav") else voice_type_name
        clean_voice_name = requested_filename.replace(".wav", "")
        
        # 2. Enforce Fallback Hierarchy: Seeds -> Reference Library -> Hard Stop
        ref_wav_path = os.path.join(VOICE_SEEDS_DIR, requested_filename)
        if not os.path.exists(ref_wav_path):
            library_fallback = os.path.join(SERVER_ROOT_DIR, "reference", requested_filename)
            if os.path.exists(library_fallback):
                ref_wav_path = library_fallback
            else:
                logging.error(f"[CORE ENGINE] Voice token asset '{requested_filename}' missing globally from host storage paths.")
                return False

        # 3. DEDUPLICATION METADATA FINGERPRINTING
        unique_string = f"{os.path.basename(ref_wav_path)}_{input_text}"
        generation_hash = hashlib.md5(unique_string.encode('utf-8')).hexdigest()
        
        # Map our global cache path to our unified human-readable database standard
        global_cache_path = os.path.join(GLOBAL_CACHE_DIR, f"cached_{generation_hash}_{clean_voice_name}.wav")
        
        # Ensure the outbound network delivery staging directory exists
        os.makedirs(os.path.dirname(network_staging_path), exist_ok=True)

        # 4. CACHE HIT LAYER
        if os.path.exists(global_cache_path) and os.path.getsize(global_cache_path) > 0:
            logging.info(f"🎯 [CACHE HIT] Serving zero-latency asset from permanent storage pool for: {clean_voice_name}")
            try:
                # Manually touch file to ensure the recursive LRU Sweeper knows it was recently accessed
                os.utime(global_cache_path, None)
            except Exception as touch_err:
                logging.debug(f"[CACHE] Could not update access tracking timestamp: {touch_err}")
                
            shutil.copy2(global_cache_path, network_staging_path)
            return True

        # 5. CACHE MISS LAYER -> EXECUTE TENSOR CORE INFERENCE ON HARDWARE
        logging.info(f"⚡ [CACHE MISS] Synthesizing audio parameters via compute device acceleration standard...")
        use_amp = (device == "cuda")

        with torch.no_grad():
            with torch.amp.autocast('cuda', enabled=use_amp):
                # Note: reference voice seeds are already pre-padded to 5.5s at intake via the upload gateway!
                audio_tensor = tts.generate(input_text, audio_prompt_path=ref_wav_path)
        
        # Pull multi-dimensional floating point tensor weights out of VRAM down to system RAM array
        audio_array = audio_tensor.squeeze(0).cpu().numpy()
        
        # Save output straight to permanent pool database and flush copy to dynamic network staging path
        sf.write(global_cache_path, audio_array, 24000)
        shutil.copy2(global_cache_path, network_staging_path)
        
        logging.info(f"[ENGINE SUCCESS] Dialogue asset successfully compiled and committed to disk targets.")
        return True
        
    except Exception as err:
        logging.error(f"[CORE ENGINE CRITICAL] Processing pipeline inference failure: {err}", exc_info=True)
        return False


# ==============================================================================
# 📡 SKYRIMNET-ALIGNED CACHE ENGINE & ASSET GATEWAY
# ==============================================================================

@app.post("/gradio_api/upload")
async def gradio_upload_gateway(files: list[UploadFile] = File(...)):
    # ==============================================================================
    # THIS IS WHERE GRADIO RECEIVES A SEED VOICETYPE.WAV FILE FROM SKYRIMNET
    # ==============================================================================
    try:
        uploaded_metadata = []
        for file in files:
            temp_filename = file.filename if file.filename else "reference.wav"
            
            # Redirect files strictly to your insulated VOICE_SEEDS_DIR domain environment
            os.makedirs(VOICE_SEEDS_DIR, exist_ok=True)
            temp_filepath = os.path.join(VOICE_SEEDS_DIR, temp_filename)
            
            # 1. Stream the raw binary chunks off the socket straight onto your SSD
            with open(temp_filepath, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
                
            logging.info(f"[GRADIO UPLOAD] Staged binary asset track: {temp_filename}")
            
            # ==============================================================================
            # EARLY PROMPT LENGTH GATEWAY (Satisfying Chatterbox's 5-Second Matrix Bounds)
            # ==============================================================================
            try:
                prompt_info = sf.info(temp_filepath)
                duration = prompt_info.duration
                
                if duration < 5.2:
                    logging.info(f"🔄 [PROMPT PAD] Seed '{temp_filename}' is only {duration:.2f}s. Pre-padding file to clear 5s barrier.")
                    sig, sr = torchaudio.load(temp_filepath, backend="soundfile")
                    
                    # Calculate dynamic repeating loop factor matching sample requirements
                    loop_factor = int(5.5 / duration) + 1 if duration > 0 else 6
                    padded_sig = sig.repeat(1, loop_factor)
                    
                    # Overwrite the original tiny file with your pristine, padded baseline track
                    torchaudio.save(temp_filepath, padded_sig, sr)
                    logging.debug(f"[PROMPT PAD SUCCESS] Overwrote reference seed with pre-looped asset variant.")
            except Exception as loop_err:
                logging.warning(f"[PROMPT PAD FAULT] Could not verify or loop incoming file arrays: {loop_err}")
                
            uploaded_metadata.append(temp_filename)
            
        return JSONResponse(content=uploaded_metadata)
    except Exception as err:
        logging.error(f"[GRADIO UPLOAD CRITICAL] Multi-part socket stream parsing failed.", exc_info=True)
        raise HTTPException(status_code=500, detail=str(err))


@app.api_route("/gradio_api/file={filename:path}", methods=["GET", "HEAD"])
async def gradio_file_gateway(filename: str):
    # ==============================================================================
    # THIS IS WHERE GRADIO STAGES A GENERATED AUDIO FILE TO SKYRIMNET
    # ==============================================================================
    # 1. Isolate the flat filename to enforce strict path traversal shielding
    clean_filename = os.path.basename(filename)
    logging.debug(f"[DEBUG PARSING] Extracted clean filename identifier: {clean_filename}")
    
    # 2. HEARTBEAT INTERCEPT: Satisfy SkyrimNet's boot probe instantly without crashing
    if "empty_100ms" in clean_filename.lower():
        logging.info(f"🛡️ [GATEWAY INTERCEPT] Satisfying SkyrimNet heartbeat probe for {clean_filename}")
        # Map straight to the voice seed asset uploaded by the game or a baseline file
        seed_path = os.path.join(VOICE_SEEDS_DIR, "empty_100ms.wav")
        if os.path.exists(seed_path):
            return FileResponse(seed_path, media_type="audio/wav")
        else:
            # Emergency fallback: If the file doesn't exist on disk yet, serve a fake 200 OK headers block
            return JSONResponse(content={"status": "staged"}, status_code=200)

    # 3. Target A: Serve the freshly synthesized generation file from disk
    flat_filepath = os.path.join(GENERATED_STAGING_DIR, clean_filename)
    logging.debug(f"[DEBUG PARSING] Resolved flat target filesystem path: {flat_filepath}")
    
    if os.path.exists(flat_filepath):
        logging.debug(f"[GRADIO FILE GATEWAY] Dispatching flat audio stream to client: {clean_filename}")
        return FileResponse(flat_filepath, media_type="audio/wav")

    # 4. Target B: Check for staging assets matching the complete structural path layout
    temp_filepath = os.path.join(GENERATED_STAGING_DIR, filename)
    if os.path.exists(temp_filepath):
        logging.debug(f"[GRADIO FILE GATEWAY] Dispatching raw staging asset track: {filename}")
        return FileResponse(temp_filepath, media_type="audio/wav")
    
    # Strict Failure Boundary
    logging.warning(f"[GRADIO FILE GATEWAY ERROR] Client requested an unresolvable or missing generated asset: {filename}")
    raise HTTPException(status_code=404, detail="Requested generation asset is unresolvable or missing from staging.")


@app.post("/gradio_api/call/generate_audio")
async def gradio_call_generate_audio(request: Request):
    try:
        event_id = str(uuid.uuid4().hex)
        payload = await request.json()
        
        # ==============================================================================
        # 1. ACCURATE STRIP-EXTRACTION OF DIALOGUE TEXT STRING
        # ==============================================================================
        raw_data = payload.get("data", [])
        
        # Look directly inside Index 1 of the list container where text always resides
        if isinstance(raw_data, list) and len(raw_data) > 1:
            extracted_text = raw_data[1]
        elif isinstance(raw_data, str):
            extracted_text = raw_data
        else:
            extracted_text = ""

        # Force a safe string fallback mapping for downstream cleanup evaluation
        if extracted_text is None:
            extracted_text = ""
        else:
            extracted_text = str(extracted_text).strip()
            
        # Validation tracing for incoming payload text extraction
        logging.debug(f"[TEXT EXTRACTION GATEWAY] Extracted data payload tracking -> "
                      f"Type: {type(extracted_text).__name__} | "
                      f"Cleaned String: {repr(extracted_text)}")
    
        # ==============================================================================
        # 2. SEPARATE AUTOMATED PINGS FROM REAL GENERATIONS
        # ==============================================================================
        validated_text, fallback_voice, is_ping = process_network_health_ping(extracted_text)
        
        if is_ping:
            # === ZERO-LATENCY SHORT-CIRCUIT FOR PINGS ===
            logging.info("👋 [PING ENCOUNTERED] Bypassing neural network engine execution. Compiling rapid file mapping.")
            
            # Keep the explicit placeholder filename SkyrimNet's boot engine is waiting for
            voice_polling_token = "empty_100ms.wav"
            skyrimnet_audio_path = os.path.join(GENERATED_STAGING_DIR, f"{event_id}_{voice_polling_token}")
            
            # Source a safe, pre-existing baseline audio track to satisfy file-header read checks
            reference_source = os.path.join(SERVER_ROOT_DIR, "reference", "maleguard.wav")
            
            if os.path.exists(reference_source):
                os.makedirs(os.path.dirname(skyrimnet_audio_path), exist_ok=True)
                shutil.copy2(reference_source, skyrimnet_audio_path)
                logging.info(f"[PING SUCCESS] Staged heartbeat validation asset track instantly.")
                return JSONResponse(content={"event_id": event_id})
            else:
                logging.error(f"[PING ERROR] Baseline reference file missing from disk path: {reference_source}")
                raise HTTPException(status_code=500, detail="Missing baseline server assets.")

        # ==============================================================================
        # 3. REAL GAMEPLAY DIALOGUE EXECUTION PATHWAY (Runs only if NOT a ping)
        # ==============================================================================
        input_text = expand_short_text_payload(extracted_text)
        voice_target = "maleeventoned.wav"  # Default backup voice target name string
        
        # Deconstruct the Gradio matrix structure list elements securely
        if isinstance(raw_data, list):
            dict_candidates = [item for item in raw_data if isinstance(item, dict)]
            
            active_dict = None
            if dict_candidates:
                active_dict = dict_candidates[0]
                for d in dict_candidates:
                    orig_name = d.get("meta", {}).get("orig_name", "")
                    if "empty" not in orig_name and orig_name.endswith(".wav"):
                        active_dict = d
                        break
            
            if active_dict:
                meta_files = active_dict.get("meta", {}).get("_files", [])
                if meta_files and isinstance(meta_files, list) and len(meta_files) > 0:
                    voice_target = meta_files[0]
                else:
                    voice_target = active_dict.get("path", voice_target)

        # Isolate clean flat string name
        voice_clean_name = os.path.basename(os.path.normpath(str(voice_target)))
        
        # Enforce hard guard safety check against using empty files as reference seeds
        if "empty" in voice_clean_name.lower() or voice_clean_name.strip() == "":
            voice_clean_name = "maleeventoned.wav"

        skyrimnet_audio_path = os.path.join(GENERATED_STAGING_DIR, f"{event_id}_{voice_clean_name}")

        # Execute the full neural network transaction on your GPU
        logging.info(f"⚡ [PRODUCTION CORE INFERENCE] Initializing generation for voice seed: {voice_clean_name}")
        success = execute_audio_generation_transaction(input_text, voice_clean_name, skyrimnet_audio_path)
        
        if not success:
            raise HTTPException(status_code=500, detail="Neural core engine failed to synthesize audio parameters.")
            
        return JSONResponse(content={"event_id": event_id})
        
    except HTTPException:
        raise
    except Exception as err:
        logging.error(f"🚨 [GRADIO ROUTER ERROR] Request interface failure: {err}", exist_info=True)
        raise HTTPException(status_code=500, detail="Internal server transaction fault.")


@app.get("/gradio_api/call/generate_audio/{event_id:path}")
async def gradio_status_stream_redirect(event_id: str, request: Request):
    # ==============================================================================
    # THIS ROUTE REPLIES TO SKYRIMNET POLLING CHECKS TRACKING JOB STATUS
    # ==============================================================================
    logging.debug(f"[ROUTER REDIRECT] Client checking lookup status token token: {event_id}")
    
    # Clean up array syntax layout characters from incoming request tokens
    split_parts = str(event_id).split('/')
    clean_event_id = split_parts[0].replace("[", "").replace("]", "").replace("'", "").replace('"', "").strip()
    
    target_file = None
    target_item_name = None
    
    # Scan your specialized, flat high-speed outbound staging domain environment
    if os.path.exists(GENERATED_STAGING_DIR):
        candidates = [item for item in os.listdir(GENERATED_STAGING_DIR) if item.startswith(clean_event_id) and item.endswith(".wav")]
        
        if candidates:
            # Extract the raw original voice seed name from the active candidate token
            first_candidate = candidates[0]
            target_item_name = first_candidate.replace(f"{clean_event_id}_", "")
            
            # Prioritize standard baseline voice track variants if multiple files exist
            for cand in candidates:
                if "maleeventoned" in cand:
                    target_item_name = cand.replace(f"{clean_event_id}_", "")
                    break
                    
            target_file = os.path.join(GENERATED_STAGING_DIR, f"{clean_event_id}_{target_item_name}")
            
    if target_file and os.path.exists(target_file):
        # Build the exact download URL path pointing to your strict outbound delivery gate
        proxied_url = f"http://{SERVER_IP}:{SERVER_PORT}/gradio_api/file={clean_event_id}_{target_item_name}"
        relative_path = f"{clean_event_id}_{target_item_name}"
        
        logging.info(f"[ROUTER REDIRECT SUCCESS] Job {clean_event_id} complete. Delivering link mapping.")
        return JSONResponse(content={
            "text": relative_path,
            "url": proxied_url,
            "path": relative_path,
            "event_id": clean_event_id,
            "is_generating": False
        })
                
    logging.warning(f"[ROUTER REDIRECT MISS] Client polled for token {clean_event_id}, but asset is still processing or missing.")
    raise HTTPException(status_code=404, detail="Requested file path layout is currently missing from staging.")


# ==============================================================================
# 🔍 PRODUCTION SKYRIMNET NATIVE API ROUTE (SubmitText Interface Alignment)
# ==============================================================================



@app.post("/v1/audio/speech")
async def text_to_speech(request: Request):
    raw_body = b""
    try:
        raw_body = await request.body()
    except Exception as network_err:
        logging.error(f"[NATIVE API CRITICAL] Incoming socket stream read failure: {network_err}", exc_info=True)
        raise HTTPException(status_code=400, detail="Failed to read socket body.")

    try:
        import json
        json_data = json.loads(raw_body)
    except Exception as parse_err:
        logging.warning(f"[NATIVE API FAULT] Failed to deserialize incoming binary packet into JSON text: {parse_err}")
        raise HTTPException(status_code=400, detail="Invalid JSON format.")

    try:
        extracted_text = json_data.get("input", "")
        validated_text, fallback_voice, is_ping = process_network_health_ping(extracted_text)
        
        if is_ping:
            return JSONResponse(content={"status": "UP"})
            
        # Parse and enforce our structural Pydantic validation blueprint
        parsed_request = TTSRequest(**json_data)
        
        # Isolate clean voice tracking tokens agnostic of slash paths
        voice_clean_name = os.path.basename(os.path.normpath(parsed_request.voice))
        event_id = str(uuid.uuid4().hex)
        
        # Expand short phrases through our centralized punctuation padding utility
        input_text = expand_short_text_payload(parsed_request.input)
        
        # Build structure matching plugin layout expectations: GENERATED_STAGING_DIR/[event_id]/[voice_type].wav
        skyrimnet_audio_path = os.path.join(GENERATED_STAGING_DIR, f"{event_id}_{voice_clean_name}")

        # Call your central processing core function to execute the transaction
        success = execute_audio_generation_transaction(input_text, voice_clean_name, skyrimnet_audio_path)
        
        if not success:
            raise HTTPException(status_code=500, detail="Neural core engine failed to synthesize audio parameters.")
            
        logging.info(f"[NATIVE SUCCESS] Native direct audio track compiled and mapped to stream token: {event_id}")
        return JSONResponse(content={"event_id": event_id})

    except Exception as engine_err:
        logging.error(f"🚨 [NATIVE API ERROR] Critical execution fault: {engine_err}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal core speech generation crash.")

if __name__ == "__main__":
    # Dynamically inject the parsed configuration values into the main uvicorn runtime engine
    uvicorn.run(app, host=SERVER_IP, port=SERVER_PORT)
