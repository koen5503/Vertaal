# Live Subtitles & Translation ("Ondertitels")

Real-time speech-to-text subtitling with simultaneous multi-lingual direct translation (EN / RU / FA) and selectable back-translation. Built for live events, church services, and presentations, featuring a unified FastAPI backend supporting three execution backends: **Local Apple Silicon (macOS MLX)**, **Google Cloud Speech-to-Text & Translation**, and **Remote NVIDIA GPU Acceleration (RunPod)**.

![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue)
![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Windows%20%7C%20Linux-lightgrey)
![Docker-Free](https://img.shields.io/badge/Client-100%25%20Docker--Free-success)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-green)
![Tests](https://img.shields.io/badge/Tests-226%20Passing-brightgreen)
![License](https://img.shields.io/badge/License-Private-red)

---

## 🌟 Key Features

- **3 Flexible Pipeline Modes** — Choose between 100% private on-device processing (Apple Silicon), ultra-low latency Google Cloud streaming, or high-throughput remote NVIDIA GPU acceleration on RunPod.
- **100% Docker-Free Client** — Runs natively on macOS and Windows with zero local container overhead. No Docker Desktop, local daemon, or WSL2 required on client machines.
- **5-Column Subtitle Display (3 Direct Targets + Selectable Back-Translation)** — Live source speech (Col 1, e.g. Dutch), three direct translations without pivot drift (Col 2 English, Col 3 Russian, Col 4 Farsi with automatic RTL rendering), and an optional selectable back-translation (Col 5, configurable source via `BACK_TRANS_SOURCE`).
- **Dynamic Sunday Liturgy Glossary (`📄 Liturgie PDF` & `+ Liturgie`)** — Compact controls in the top bar of the admin UI (`templates/index.html`) let operators upload a KerkBeamer PDF (click or drag-and-drop) or paste a short agenda liturgy. Terms are extracted automatically via `POST /extract-glossary` (`gemma3:12b` with strict anti-hallucination prompt and local Python fallback when the pod is still booting), deduplicated against the optimized 36-term base [SpGlos.txt](file:///Users/koen/Ondertitels/SpGlos.txt), enforced under a hard **620-character / 224-token Whisper prompt budget**, and synced live to the running session without restarting audio.
- **Church-Grade Translation Quality (Fase 1)** — Includes an automated **NL-in-EN untranslated-text retry check** (`_looks_untranslated` with `temperature=0.2` retry), strict **Russian reverent prayer register (`Ты`/`Твой`)** vs. congregation register (`вы`/`ваш`), and church-idiom safeguards (`voorgaan` → `lead the service` / `вести богослужение`, `voederbak` → `manger` / `ясли`).
- **Full-Segment Revision Protocol** — Cumulative audio chunks replace interim versions directly in-place without concatenation lag or word duplication; interim translations display in cursive/italic styling until finalized.
- **Resilient Anti-Hallucination Filtering** — Dynamic sliding-window context memory cue with automated prefix-overlap trimming, repetition loop suppression, and breath/cough interim suppression without dropping subsequent speech.
- **Advanced Audio Processing & VAD** — WebRTC Voice Activity Detection (exact 10ms, 20ms, or 30ms frames), gain normalization, automatic audio format resampling (48kHz/44.1kHz downmix to 16kHz mono), and RMS volume metering.
- **Multiple Audio Input Sources** — CoreAudio / ASIO / WASAPI microphones, VoiceMeeter virtual audio routing (BUS B1), network audio streaming via VBAN (UDP port 6980), or offline WAV file playback.
- **Ephemeral RunPod Mini-Pod Architecture (Optie 3A)** — On-demand ephemeral pod provisioning on 20+ GB VRAM NVIDIA GPUs using standard RunPod PyTorch base images (zero custom Docker Hub images), fast parallel local NVMe CDN pull (`faster-whisper-large-v3` + `gemma3:12b`, guarded by `>= 18 GB` free disk on `/root` with `OLLAMA_USE_MMAP=true`), automatic per-model symlink fallback to `/workspace/models/` (`OLLAMA_USE_MMAP=false`), automatic zombie pod cleanup, and idle auto-stop.
- **Live Telemetry & Health Monitoring** — Dedicated real-time dashboard displaying phased container boot stages `[1/8]`–`[8/8]`, NVMe download and GPU VRAM loading badges, GPU hardware stats, STT/translation latencies, and WebSocket connection health.
- **Dynamic Sliding Session Window** — Automatic activity-based session extensions bounded by a hard safety ceiling to prevent runaway cloud GPU costs.

---

## 🏗 Architecture & Execution Modes

The application captures audio through PyAudio or UDP network packets, preprocesses the signal into 16kHz 16-bit mono PCM chunks, applies WebRTC Voice Activity Detection, and routes segments to one of three configurable STT engines:

```text
 ┌────────────────────────────────────────────────────────┐
 │                      Audio Sources                     │
 │  Microphone (CoreAudio/WASAPI) │ VoiceMeeter B1 │ VBAN │
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │           Audio Preprocessing & WebRTC VAD             │
 │  48k/44.1k -> 16kHz Mono PCM │ 30ms Frames │ Gain Meter│
 └───────────────────────────┬────────────────────────────┘
                             │
            ┌────────────────┴────────────────┐
            │ PIPELINE_MODE Selection in .env │
            └────────────────┬────────────────┘
                             │
     ┌───────────────────────┼───────────────────────┐
     ▼                       ▼                       ▼
┌──────────────┐      ┌──────────────┐      ┌─────────────────┐
│ Mode 1:      │      │ Mode 2:      │      │ Mode 3:         │
│ Local macOS  │      │ Google Cloud │      │ RunPod Remote   │
│ Apple Silicon│      │ Streaming    │      │ GPU (WebSocket) │
│ (MLX-Whisper)│      │ (Cloud STT)  │      │ (Faster-Whisper)│
└──────┬───────┘      └──────┬───────┘      └────────┬────────┘
       │                     │                       │
       ▼                     ▼                       ▼
 ┌───────────┐         ┌───────────┐           ┌───────────┐
 │ Ollama LLM│         │ Google    │           │ Ollama    │
 │ Translate │         │ Translate │           │ gemma3:12b│
 │ (Local)   │         │ Cloud API │           │ on RunPod │
 └─────┬─────┘         └─────┬─────┘           └─────┬─────┘
       │                     │                       │
       └─────────────────────┼───────────────────────┘
                             │
                             ▼
       ┌───────────────────────────────────────────┐
       │     FastAPI WebSocket Real-Time Broadcast │
       └─────────────────────┬─────────────────────┘
                             │
                             ▼
  ┌─────────────────────────────────────────────────────────┐
  │                 5-Column Live Display                   │
  │  Col 1: Source Speech (e.g. Dutch)                      │
  │  Col 2: Direct Translation 1 (English)                  │
  │  Col 3: Direct Translation 2 (Russian)                  │
  │  Col 4: Direct Translation 3 (Farsi, RTL)               │
  │  Col 5: Selectable Back-Translation (Col 2/3/4 -> Dutch)│
  └─────────────────────────────────────────────────────────┘
```

> [!NOTE]
> **100% Docker-Free Client**: The host machine running Ondertitels (macOS or Windows) runs pure native Python without requiring Docker Desktop, container daemons, or WSL2 virtualization. When remote GPU acceleration is enabled, the client communicates over secure WebSocket with standard PyTorch cloud pods.

### The 3 Execution Backends

1. **Local Apple Silicon (`PIPELINE_MODE=local`)**
   - **STT**: `mlx-whisper` running natively on macOS Metal GPU and Apple Neural Engine.
   - **Translation**: Local LLM served via `Ollama` (default: `gemma3:12b`, or lighter models such as `aya-expanse:8b` / `qwen2.5:3b`).
   - **Characteristics**: 100% offline, zero cloud API costs, complete data privacy.

2. **Google Cloud (`PIPELINE_MODE=cloud`)**
   - **STT**: Google Cloud Speech-to-Text v1 streaming client with real-time stability tracking.
   - **Translation**: Google Cloud Translation API (v3/v2).
   - **Characteristics**: Lowest transcription latency for live spoken words; ideal for high-stakes broadcast environments with reliable internet.

3. **Remote NVIDIA GPU on RunPod (`PIPELINE_MODE=runpod`)**
   - **Architecture**: **Mini-Pod + Global Volume (`/workspace`)** pattern running on 20+ GB VRAM NVIDIA GPUs (`NVIDIA RTX A5000`, `RTX 4000 Ada`, `RTX 4000 SFF Ada`, `RTX A4500`, `RTX 3090`, `RTX 3090 Ti`, `RTX 4090`, `RTX A6000`, `A40`, `L4`). 16 GB GPUs are excluded from the default fallback list to guarantee ample VRAM for `faster-whisper-large-v3` + `gemma3:12b`.
   - **Zero Custom Docker Hub Images**: Deploys using standard RunPod PyTorch base images (`runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`).
   - **RunPod Template Requirements**: Minimum **40 GB container disk** and HTTP proxy port **`8000/http`** — both are automatically verified and upgraded if needed by `ensure_template_http_ports()`.
   - **Optie 3A — Parallel Local NVMe Pull with Automatic Global Volume Fallback**:
     - When `RUNPOD_MODEL_SOURCE=nvme_pull` (default) and `/root` has **`>= 18 GB`** free disk space, `boot.sh` pulls both **`gemma3:12b`** (`ollama pull`) and **`faster-whisper-large-v3`** (`huggingface_hub.snapshot_download` with `HF_HUB_ENABLE_HF_TRANSFER=1`) in parallel directly onto fast local NVMe SSD, running Ollama with **`OLLAMA_USE_MMAP=true`** and initializing Whisper and Ollama concurrently into GPU VRAM.
     - If disk space is `< 18 GB`, `RUNPOD_MODEL_SOURCE=symlink` is configured, or a CDN pull fails, `boot.sh` automatically falls back per model to `ln -sfn` symlinks into `/workspace/models/` with **`OLLAMA_USE_MMAP=false`** (never copying multi-GB models from `/workspace/models/` to `/root` via Python or `cp`).
     - **Realistic cold-boot time**: **~3–5 minutes** from pod creation to operational WebSocket + loaded models in GPU VRAM (depending on host CDN speed).
   - **Lifecycle Management**: On-demand ephemeral pod provisioning, automatic zombie pod cleanup, and idle auto-stop.
   - **Communication**: Bidirectional streaming over secure WebSocket (`runpod_server.py`) plus `POST /extract-glossary`, `GET /health`, and `POST /reset_timer`.

---

## 📄 Dynamic Liturgy Glossary & Fase 1 Quality Features

1. **Optimized Fixed Base Glossary ([SpGlos.txt](file:///Users/koen/Ondertitels/SpGlos.txt))**
   - Compact 36-term church & biblical baseline (~389 characters) covering high-frequency recurring terms (`Here Jezus`, `Heere`, `Heilige Geest`, `Verlosser`, `Schepper`, `Immanuël`, `Sela`, `diaconie`, `kindernevendienst`, `Israël`, `Jeruzalem`, `Schootse Kerk`, `Schootskwartier`, `Schoorsveld`, `Red een Kind`, etc.), leaving ~230 characters of headroom for weekly service terms.
2. **Automatic Sunday Liturgy Glossary (`📄 Liturgie PDF` & `+ Liturgie`)**
   - In the top bar of the admin UI (`templates/index.html`), click or drag-and-drop a **KerkBeamer PDF** onto `📄 Liturgie PDF` (extracted locally with `pypdf` in < 50 ms) or click `+ Liturgie` to paste a short agenda liturgy (e.g. preacher name, scripture references, sermon theme).
   - **100% automatic flow**:
     - Local Python fallback (`core/glossary.py`) activates provisional terms immediately (< 5 ms).
     - If RunPod is already running, `app.py` immediately calls `POST /extract-glossary` on the pod (`gemma3:12b`, `temperature=0.0`, strict anti-hallucination prompt that only extracts terms present in the liturgy or explicitly referenced Bible passages) and pushes a live `config` update without interrupting audio.
     - If the pod is still booting, the app remembers the liturgy and automatically upgrades to `gemma3:12b` terms + syncs `config` live the moment the pod connects.
   - A compact green badge (`✓ N termen actief`) lets operators inspect, edit, or clear the active terms at any time.
   - **Hard Prompt Budget Guard**: `runpod_server.py` enforces a strict **620-character cap** on `glossary_text` before combining with `last_transcript` (`max_chars=300`), keeping Whisper's `initial_prompt` safely under its 224-token limit.
3. **NL-in-EN Untranslated-Text Retry-Check (`_looks_untranslated`)**
   - Automatically detects when a non-Dutch target output (≥ 5 source words) leaks untranslated Dutch (normalized word overlap > 0.55, or ≥ 3 Dutch function words in English output) and executes a single automatic Ollama retry at `temperature=0.2` with an explicit instruction to translate every Dutch word.
4. **Russian Prayer Register (`Ты`) & Church Idioms (`core/translation.py`)**
   - Explicit few-shot Russian prayer guidance enforcing reverent `Ты`/`Твой` + imperative (`утешь`, `благослови`, `останови`, `даруй`) when addressing God (never `Вы`/`Ваш`/`Хотите ли Вы`) while keeping polite `вы`/`ваш` when addressing the congregation.
   - Explicit church-idiom mappings including `voorgaan` (`lead the service` / `вести богослужение`) and `voederbak` in nativity context (`manger` / `ясли`).

---

## 📝 Full-Segment Revision & Subtitle Quality

Ondertitels uses a **Full-Segment Revision** protocol designed to maximize subtitle readability and translation quality during live continuous speech:

- **In-Place Segment Replacement**: Rather than concatenating fragmented words as audio streams in, the audio engine sends cumulative audio chunks representing the full utterance to date. The STT engine transcribes the complete chunk with full acoustic and grammatical context, replacing the interim version directly in the UI.
- **Visual Status Differentiation**:
  - **Interim Subtitles**: Rendered in *italic / cursive* styling with subtle dashed borders while the speaker is mid-sentence.
  - **Finalized Subtitles**: Rendered in regular font weight with solid borders once a natural pause occurs (or when forced by silence threshold). Finalized segments are protected against regression.
- **Non-Destructive Hallucination Suppression**: Whisper models can occasionally hallucinate phantom phrases or subtitle credits (e.g. `***`, `Ondertiteling: ...`, coughs, mic pops) during quiet intervals. The engine suppresses these hallucination chunks without permanently blocking the segment ID so subsequent speech flows smoothly.

---

## ⏱ Session Window Management & Safety Ceiling

To prevent runaway cloud compute billing and abandoned GPU instances, the backend integrates an automated **Dynamic Sliding Session Window**:

- **Initial Window (`INITIAL_SESSION_WINDOW_MINUTES=15`)**: When a session starts or connects to RunPod, the timer initializes with a 15-minute operational window.
- **Sliding Activity Extension (`EXTEND_WINDOW_MINUTES=15`)**: Every time speech activity or STT transcription is detected, the sliding window automatically extends by 15 minutes from the current timestamp.
- **Hard Safety Ceiling (`MAX_SESSION_CEILING_MINUTES=180`)**: Total continuous runtime is capped by a strict ceiling (default: 180 minutes). The sliding window cannot extend beyond this point regardless of ongoing speech.
- **Silence Heartbeat Probes (`SILENCE_HEARTBEAT_SEC=60`)**: During extended pauses or sermon transitions, the client dispatches periodic heartbeat probes over the WebSocket to maintain connection liveness and monitor container telemetry.
- **Auto-Stop Enforcement**: When the window expires or the ceiling is reached, the pipeline automatically pauses audio capture and terminates/stops the ephemeral RunPod pod.

---

## 📊 5-Column Display & Direct Multilingual Translations

The frontend and broadcast pipeline manage 5 concurrent text streams per speech segment:

| Column | Role | Data Flow | Default Setting | Purpose |
|---|---|---|---|---|
| **Col 1** | Source Transcription | Audio → STT Engine | Dutch (`nl-NL`) | Verbatim transcript of speaker |
| **Col 2** | Direct Translation 1 | Col 1 → Translator | English (`en`) | Primary direct target language |
| **Col 3** | Direct Translation 2 | Col 1 → Translator | Russian (`ru`) | Secondary direct target language |
| **Col 4** | Direct Translation 3 | Col 1 → Translator | Farsi (`fa`, RTL) | Third direct target language (pivot-free) |
| **Col 5** | Back-Translation | Col 2 / 3 / 4 → Translator | Dutch (`nl-NL`, off by default) | Optional operator quality check (`BACK_TRANS_SOURCE`) |

Columns 4 and 5 can be toggled in real time via `.env` (`ENABLE_TRANS_3`, `ENABLE_TRANS_4`, `BACK_TRANS_SOURCE`) or via the web admin dashboard.

---

## 🚀 Quickstart & Deployment Guides (macOS Direct vs. Windows via GitHub Actions)

### 🍎 macOS — Direct Start (No GitHub Actions, No Docker)

On macOS, run Ondertitels directly from source in Python — no executable build, GitHub Actions, or Docker required:

1. **Install Prerequisites & Python Dependencies**:
   ```bash
   brew install portaudio
   pip3 install -r requirements.txt
   ```
   *(For local offline mode `PIPELINE_MODE=local`, also install and start Ollama: `brew install ollama && ollama pull gemma3:12b && ollama serve`.)*
2. **Configure `.env`**:
   Copy `.env.example` to `.env` and set `PIPELINE_MODE=runpod` (with `RUNPOD_API_KEY`, `RUNPOD_TEMPLATE_ID`, `RUNPOD_VOLUME_ID`, `AUTO_DEPLOY_RUNPOD=true`) or `PIPELINE_MODE=local`.
3. **Start the Application**:
   ```bash
   python3 app.py
   ```
4. **Open in Browser**:
   Navigate to **`http://localhost:8000`** (Admin Panel), **`http://localhost:8000/live`** (Viewer), or **`http://localhost:8000/telemetry`** (Telemetry).

---

### 🪟 Windows — Automatic `app.exe` via GitHub Actions (No Python Required on PC)

Every push to `main`, `master`, or `feature/**` (or manual `workflow_dispatch`) automatically triggers `.github/workflows/build-windows.yml`, which builds a standalone Windows x64 executable (`app.exe`) using PyInstaller (`build.py`, bundling `pypdf`, `core.glossary`, and templates).

1. **Download the Build Artifact**:
   Open the **Actions** tab on GitHub → select the latest **Build Windows Executable** run → download **`ondertitels-windows-x64`**.
2. **Required Files Next to `app.exe`**:
   Extract the artifact into a single folder and ensure these files sit directly alongside `app.exe`:
   - `app.exe` — standalone executable
   - `.env` — copied from `.env.example` / `env.template` and filled in with your `RUNPOD_API_KEY`, `RUNPOD_TEMPLATE_ID`, `RUNPOD_VOLUME_ID`, etc.
   - `SpGlos.txt` — fixed 36-term base glossary (included in the artifact)
3. **Windows Firewall Configuration (PowerShell as Administrator)**:
   ```powershell
   New-NetFirewallRule -DisplayName "RunPod Outbound" -Direction Outbound -Action Allow -Protocol TCP -RemotePort 443,30000-65535
   New-NetFirewallRule -DisplayName "Ondertitels Viewer" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 80,8000
   ```
4. **Audio Routing**:
   Route your mixer (e.g. Behringer X-32) or microphone input in [VoiceMeeter](https://voicemeeter.com/) to **BUS B1** (or use VBAN UDP port 6980).
5. **Run**:
   Double-click `app.exe` (or run from PowerShell). The admin dashboard opens automatically at `http://localhost:8000` (or port `80` if available).

*(Alternatively, you can build `app.exe` locally on Windows via `pip install -r requirements.txt pyinstaller && python build.py`.)*

---

### ☁️ Backend 2: Google Cloud Setup (`PIPELINE_MODE=cloud`)

1. Install dependencies: `pip3 install -r requirements.txt`
2. Place your Google Cloud Service Account JSON key in the project directory.
3. Configure `.env`:
   ```env
   PIPELINE_MODE=cloud
   GOOGLE_APPLICATION_CREDENTIALS=your-service-account-key.json
   GOOGLE_PROJECT_ID=your-gcp-project-id
   STABILITY_THRESHOLD=0.8
   MIN_WORDS_FOR_STABILITY=5
   ```
4. Launch: `python3 app.py`

---

## 🛠 Configuration Reference (`.env`)

Copy `.env.example` to `.env` to configure the application:

| Variable | Description | Mode | Default |
|---|---|---|---|
| `PIPELINE_MODE` | Active pipeline backend (`local`, `cloud`, or `runpod`) | All | `local` |
| `SOURCE_LANG` | BCP-47 language tag for spoken audio input | All | `nl-NL` |
| `TARGET_LANG_1` | First direct target translation language | All | `en` |
| `TARGET_LANG_2` | Second direct target translation language | All | `ru` |
| `TARGET_LANG_3` | Third direct target translation language (RTL supported) | All | `fa` |
| `TARGET_LANG_4` | Fourth column back-translation target language | All | `nl-NL` |
| `ENABLE_TRANS_3` | Enable 4th column direct translation (`true`/`false`) | All | `true` |
| `ENABLE_TRANS_4` | Enable 5th column back-translation (`true`/`false`) | All | `false` |
| `BACK_TRANS_SOURCE` | Source column for Col 5 back-translation (`trans1`, `trans2`, `trans3`) | All | `trans1` |
| `TRANSLATE_INTERVAL_SEC` | Throttle interval between interim translations (seconds) | All | `10` |
| `INITIAL_SESSION_WINDOW_MINUTES` | Initial sliding session duration before auto-pausing (minutes) | All | `15` |
| `EXTEND_WINDOW_MINUTES` | Sliding window extension duration upon speech activity (minutes) | All | `15` |
| `MAX_SESSION_CEILING_MINUTES` | Strict safety ceiling capping total continuous session length (minutes) | All | `180` |
| `SILENCE_HEARTBEAT_SEC` | Probe interval sent across WebSocket during prolonged silence (seconds) | RunPod | `60` |
| `GOOGLE_APPLICATION_CREDENTIALS` | Path to Google Cloud Service Account JSON file | Cloud | `""` |
| `GOOGLE_PROJECT_ID` | Google Cloud project identifier | Cloud | `""` |
| `STABILITY_THRESHOLD` | Minimum Google STT stability metric to trigger translation | Cloud | `0.8` |
| `MIN_WORDS_FOR_STABILITY` | Minimum words in transcript before interim translation | Cloud | `5` |
| `WHISPER_MODEL` | Hugging Face model identifier for MLX-Whisper (local) or path on pod | Local / RunPod | `mlx-community/whisper-small-mlx` |
| `OLLAMA_MODEL` | Ollama model tag for LLM translation & `/extract-glossary` | Local / RunPod | `gemma3:12b` |
| `OLLAMA_URL` | Ollama service endpoint | Local / RunPod | `http://127.0.0.1:11434` |
| `RUNPOD_API_KEY` | RunPod API key (REST v2 / GraphQL) | RunPod | `""` |
| `RUNPOD_WSS_URL` | Manual WebSocket URL override (skips pod discovery) | RunPod | `""` |
| `RUNPOD_TEMPLATE_ID` | Template ID (`>= 40 GB` container disk, `8000/http`, auto-verified) | RunPod | `""` |
| `RUNPOD_VOLUME_ID` | Network Global Volume mounted to `/workspace` | RunPod | `""` |
| `RUNPOD_GPU_ID` | Preferred GPU type (20+ GB VRAM fallbacks) | RunPod | `NVIDIA RTX A5000` |
| `RUNPOD_DATA_CENTER_ID` | Optional datacenter code (e.g. `EU-RO-1`) | RunPod | `""` |
| `RUNPOD_WHISPER_MODEL` | Whisper model loaded on remote pod (`small`, `medium`, `large-v3`) | RunPod | `large-v3` |
| `RUNPOD_MODEL_SOURCE` | Pod model loading mode: `nvme_pull` (Optie 3A parallel NVMe pull) or `symlink` (`/workspace/models/` fallback) | RunPod | `nvme_pull` |
| `AUTO_DEPLOY_RUNPOD` | Automatically spin up ephemeral pod on startup | RunPod | `false` |
| `MAX_RUN_TIME_SEC` | Idle timeout for RunPod server self-termination (seconds) | RunPod | `5400` |
| `DEFAULT_DEVICE_NAME` | Audio input device auto-selected on boot | All | `Voicemeeter Out B1` |
| `SILENCE_THRESHOLD_MS` | VAD pause duration indicating utterance completion (ms) | All | `500` |
| `MAX_SILENCE_FLUSH_MS` | Failsafe silence threshold to force chunk transcription (ms) | All | `2000` |
| `MIN_LOCAL_CHUNK_S` | Minimum audio length before chunk finalization on natural pause (s) | Local / RunPod | `3.5` |
| `INTERIM_CHUNK_S` | Interval between interim transcription dispatches (seconds) | Local / RunPod | `5.0` |
| `MAX_LOCAL_CHUNK_S` | Maximum buffer duration cap before forced transcription (s) | Local / RunPod | `25.0` |
| `DEMO_FILE_PATH` | Path to sample WAV file for demo playback | All | `2025-12-14-1000.wav` |
| `VBAN_STREAM_NAME` | Target stream name for incoming VBAN UDP packets | All | `ringleiding` |

---

## 🧪 Running Tests

The project includes an automated pre-flight test suite of **226 tests** across 16 test modules covering audio framing, VAD chunking, anti-hallucination sliding-window algorithms, dynamic liturgy glossary extraction, untranslated-text retry checks, prompt contracts, deployment contracts (Optie 3A), hermetic isolation guards, and real-world streaming simulations.

Run the entire test suite via Python's standard `unittest` framework:

```bash
# Standard test discovery:
python3 -m unittest discover -s tests -p "test_*.py"

# Verbose output showing all 226 test cases:
python3 -m unittest discover -s tests -p "test_*.py" -v
```

### Test Suite Organization

- **`tests/test_fase1_quality.py`**:
  - Spec 1A/1B: 36-term `SpGlos.txt` validation, `core/glossary.py` PDF extraction & local fallback deduplication, 620-character Whisper prompt budget guard, `POST /extract-glossary` anti-hallucination prompt & fallback, automatic pod-connect upgrade, and compact `index.html` liturgy UI contract.
  - Spec 2: `_looks_untranslated()` detection on real Dutch-in-English leak cases with zero false positives + `temperature=0.2` retry flow.
  - Spec 3: Russian reverent prayer register (`Ты` few-shots, ban on `Хотите ли Вы`) and church idioms (`voorgaan`, `voederbak`).
- **`tests/test_phase3_fixes.py`**:
  - `BoundedOrderedSet` FIFO eviction, `SpGlos.txt` glossary forwarding & isolated glossary hallucination filtering, VBAN packet validation, and RunPod engine resilience.
- **`tests/test_phase1_phase2_fixes.py`**:
  - System prompt directives, rolling 3-segment context, single-flight Ollama warmup (`1000s` timeout + `/health`), Optie 3A dynamic `OLLAMA_USE_MMAP`, parallel Whisper+Ollama GPU init, and `condense_runpod_logs()` NVMe/VRAM badges.
- **`tests/test_three_direct_targets.py`**:
  - Direct EN/RU/FA translation routing (pivot-free), Farsi RTL rendering, and selectable `BACK_TRANS_SOURCE` back-translation.
- **`tests/test_hermetic_guard.py`**:
  - Enforces 100% hermetic isolation across unit/simulation tests with a socket interception guard preventing unauthorized outbound non-loopback connections.
- **`tests/test_deployment_contract.py`**:
  - Optie 3A (`>= 18 GB` NVMe disk guard, `RUNPOD_MODEL_SOURCE`, parallel `ollama pull` + `snapshot_download`, per-model `ln -sfn` fallback), `ensure_template_http_ports()` (`8000/http` + `>= 40 GB` disk, REST v2 → GraphQL schema hydration), pinned pod dependencies (`requirements-pod.txt` incl. `hf-transfer==0.1.9`), deterministic `BUNDLE_VERSION` SHA256 binding, and `bash -n` syntax checks for `boot.sh` and `setup_once.sh`.
- **`tests/test_realworld_simulation.py`**:
  - Stress testing with 500+ line dirty container logs, error pattern escalation, step tracking `[1/8]`–`[8/8]`, translation debouncing, and non-destructive interim hallucination handling.
- **`tests/test_vad_audio.py`**:
  - WebRTC VAD 10ms/20ms/30ms framing, 48kHz/44.1kHz downmixing, bit-depth conversions, gain scaling, and RMS volume calculation.
- **`tests/test_anti_hallucination.py`**:
  - Sliding-window prefix overlap trimming, repetition loop suppression, and glossary/credit filtering.
- **`tests/test_config_modes.py`**:
  - `PIPELINE_MODE` resolution, 20+ GB RunPod GPU fallback list (16 GB GPUs excluded), and environment configuration defaults.
- **`tests/test_mock_pipeline.py`**, **`tests/test_core_package.py`**, **`tests/test_golden_contract.py`**, **`tests/test_live_cloud_contract.py`**, **`tests/test_live_cloud_e2e_audio_pipeline.py`**, **`tests/test_live_pipeline_integration.py`**:
  - End-to-end audio chunking state machines, RunPod REST/GraphQL lifecycle & retries, Google Cloud streaming contracts, and loopback socket pipeline verification.

### Upgrading Pod Dependencies

Remote RunPod container dependencies are pinned in `requirements-pod.txt` (including `hf-transfer==0.1.9`) and bound to the volume bundle version via a deterministic SHA256 suffix (`OLLAMA_VERSION="0.40.25"`, `BUNDLE_VERSION="2026.11.2+4514fe33"`):

1. **Update package pin or Ollama**:
   - Edit package versions in `requirements-pod.txt` or change `OLLAMA_VERSION` in `boot.sh` and `setup_once.sh`.
2. **Compute new bundle version**:
   ```bash
   python3 -c 'import hashlib; c=open("requirements-pod.txt","rb").read()+b"\nOLLAMA_VERSION=0.40.25"; print("2026.11.2+" + hashlib.sha256(c).hexdigest()[:8])'
   ```
3. **Update `BUNDLE_VERSION` in `boot.sh` and `setup_once.sh`**:
   - Both scripts must declare identical `BUNDLE_VERSION` and `OLLAMA_VERSION`.
4. **Run Pre-Flight Verification Gate**:
   ```bash
   python3 -m unittest discover -s tests -p "test_*.py" -v
   ```
5. **Deploy**:
   - On the next pod start, `boot.sh` detects the intentional version upgrade against `/workspace/.bundle_version`, runs `setup_once.sh` to reinstall dependencies and Ollama, and rebuilds the zstd bundle cache automatically.

---

## 🌐 URLs & Access

When the application starts, it serves an administrative dashboard, a live subtitle viewer, and a telemetry health interface over HTTP and WebSockets:

| Interface | URL | Purpose |
|---|---|---|
| **Admin Panel** | `http://localhost/` or `http://localhost:8000/` | Full control: upload `📄 Liturgie PDF` / `+ Liturgie`, select audio input, switch languages, view volume VU meter, pause/stop session. |
| **Live Viewer** | `http://localhost/live` or `http://ondertitels.local/live` | Clean, high-contrast, responsive subtitle view (also at `/viewer`) optimized for tablets, phones, or sanctuary projector screens. |
| **Telemetry Dashboard** | `http://localhost/telemetry` or `http://localhost:8000/telemetry` | Real-time cloud container telemetry, phased boot logs `[1/8]`–`[8/8]`, NVMe pull & GPU VRAM status, latencies, and WebSocket health. |

*Note: If port 80 is restricted or in use, the server automatically binds to port 8000.*

---

## 🔧 Troubleshooting

- **Client Docker Warning**:
  - Ondertitels does **not** need Docker on the client PC. The client runs 100% native Python (or standalone `app.exe` on Windows).
- **Microphone Reads Complete Silence (RMS=0)**:
  - *macOS*: Ensure your terminal has microphone permissions under **System Settings → Privacy & Security → Microphone**.
  - *Windows*: Ensure VoiceMeeter is active and BUS B1 is receiving audio from your mixer or default capture device.
- **RunPod Connection Refused or Slow Boot**:
  - Allow outbound ports `443` and `30000-65535` in Windows Firewall.
  - Ensure your RunPod template has **>= 40 GB container disk** and **`8000/http`** exposed (automatically checked on deploy).
  - Expect **~3–5 minutes** for a cold pod start under Optie 3A; inspect live boot progress at `http://localhost:8000/telemetry`.
- **PDF Upload Reports Missing `pypdf`**:
  - Install `pypdf` (`pip3 install pypdf`) or use the `+ Liturgie` text input as an immediate alternative. On Windows, the GitHub Actions `app.exe` build bundles `pypdf` automatically.
- **Google Cloud STT Credentials Error**:
  - Verify that `GOOGLE_APPLICATION_CREDENTIALS` points to a valid JSON key file and that the Speech-to-Text and Cloud Translation APIs are enabled in your Google Cloud Console.

---

## 📄 License
Private and confidential. Developed for Live Subtitles & Translation ("Ondertitels").
