import asyncio
from collections import deque
import concurrent.futures
import difflib
import glob
import json
import logging
import os
import shutil
import re
import string
import threading
import time
from typing import Dict, List, Optional, Set
import urllib.error
import urllib.request

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import uvicorn
from faster_whisper import WhisperModel
import ollama

from core.stt.local_engine import (
    TAIL_HALLUCINATION_PATTERN,
    NOISE_HALLUCINATION_PHRASES,
    BROADCAST_CREDIT_PATTERN,
    filter_anti_hallucination,
)
from core.translation import (
    _trim_prev_context,
    build_translation_system_prompt,
    build_translation_user_message,
    clean_translation_meta,
    compute_num_predict,
    is_expansion_anomaly,
    LANG_NAMES,
)
try:
    from core.glossary import (
        MAX_GLOSSARY_CHARS,
        MAX_WHISPER_PROMPT_TOKENS,
        build_dynamic_whisper_prompt,
        deduplicate_against_base as _deduplicate_glossary_terms,
        extract_glossary_fallback as _extract_glossary_fallback,
        load_word_bank,
        parse_glossary_terms as _parse_glossary_terms,
        truncate_glossary_text as _truncate_glossary_text,
    )
except ImportError:
    MAX_GLOSSARY_CHARS = 620
    MAX_WHISPER_PROMPT_TOKENS = 220

    def load_word_bank(path: str = "kerk_woordenbank.json"):
        return {}

    def build_dynamic_whisper_prompt(
        extra_glossary_terms=None,
        base_glossary_text: str = "",
        last_transcript: str = "",
        recent_texts=None,
        current_module: str = "opening_liturgie",
        word_bank=None,
        tokenizer=None,
        max_tokens: int = MAX_WHISPER_PROMPT_TOKENS,
    ):
        parts = []
        g = _truncate_glossary_text((base_glossary_text or "").strip(), max_chars=MAX_GLOSSARY_CHARS)
        if g:
            parts.append(g)
        if last_transcript:
            parts.append(_trim_prev_context(last_transcript, max_chars=300))
        prompt = " ".join(parts).strip()
        return prompt, current_module, {"glossary_tokens": 0, "prev_tokens": 0, "total_tokens": 0, "module": current_module}

    def _truncate_glossary_text(glossary_text: str, max_chars: int = MAX_GLOSSARY_CHARS) -> str:
        text = (glossary_text or "").strip()
        if len(text) <= max_chars:
            return text
        parts = [p.strip() for p in text.split(",") if p.strip()]
        kept: List[str] = []
        total = 0
        for part in parts:
            sep = 2 if kept else 0
            if total + sep + len(part) <= max_chars:
                kept.append(part)
                total += sep + len(part)
            else:
                break
        if kept:
            return ", ".join(kept)
        cut = text[:max_chars]
        last_space = cut.rfind(" ")
        return cut[:last_space].strip(" ,") if last_space > 0 else cut.strip(" ,")

    def _parse_glossary_terms(raw_text: str) -> List[str]:
        if not raw_text:
            return []
        cleaned = re.sub(r"```[a-zA-Z]*", "", raw_text.strip()).replace("```", "")
        terms: List[str] = []
        seen = set()
        for part in re.split(r"[,;\n]+", cleaned):
            item = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", part).strip().strip("\"'`()[]{}<>.: ")
            if not item or len(item) < 2 or len(item) > 50 or re.fullmatch(r"[\d\s:.\-/]+", item):
                continue
            low = item.lower()
            if low not in seen:
                seen.add(low)
                terms.append(item)
        return terms

    def _deduplicate_glossary_terms(extra_terms: List[str], base_glossary_text: str = "", max_terms: int = 15) -> List[str]:
        noise = {
            "welkom", "collecte", "liedboek", "psalm", "vers", "amen", "liturgie", "zondag", "dienst", "kerk",
            "lvdk", "kopw", "opw", "dnp", "hh", "lb", "ps", "gz", "ngb", "wk",
        }
        base_set = {t.strip().lower() for t in (base_glossary_text or "").split(",") if t.strip()}
        result: List[str] = []
        seen = set(base_set)
        for t in extra_terms:
            c = t.strip()
            low = c.lower()
            if not c or low in seen or low in noise:
                continue
            seen.add(low)
            result.append(c)
            if len(result) >= max_terms:
                break
        return result

    def _extract_glossary_fallback(liturgy_text: str, base_glossary_text: str = "", max_terms: int = 12) -> List[str]:
        if not liturgy_text:
            return []
        cands = re.findall(r"(?<=[a-zà-ÿ0-9,;:\(\)\-]\s)([A-ZÀ-Ý][a-zà-ÿëïöüéèêáàâóòôúùûç'-]{2,}(?:\s+(?:de|der|den|van|het)\s+[A-ZÀ-Ý][a-zà-ÿëïöüéèêáàâóòôúùûç'-]{2,})?)", liturgy_text)
        cands += re.findall(r"\b[A-Za-zÀ-ÿ][a-zà-ÿëïöüéèêáàâóòôúùûç'-]{9,}\b", liturgy_text)
        return _deduplicate_glossary_terms(cands, base_glossary_text=base_glossary_text, max_terms=max_terms)

app = FastAPI()

# Temporary directory and cache isolation (prevent writing small files/cache to FUSE /workspace)
os.environ.setdefault("TMPDIR", "/tmp")
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("TORCH_HOME", "/tmp/torch_cache")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("OLLAMA_MODELS", "/root/.ollama/models" if os.path.isdir("/root/.ollama/models") else "/workspace/models/ollama")
os.environ.setdefault("OLLAMA_KEEP_ALIVE", "-1")

# Ensure volatile local SSD cache directories exist
os.makedirs("/tmp/hf_cache", exist_ok=True)
os.makedirs("/tmp/torch_cache", exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Configurable settings via env
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small") # small, medium, large-v3, or path
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:12b")
OLLAMA_MODELS = os.getenv("OLLAMA_MODELS", "/root/.ollama/models" if os.path.isdir("/root/.ollama/models") else "/workspace/models/ollama")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")

def _resolve_ollama_use_mmap() -> bool:
    raw = os.getenv("OLLAMA_USE_MMAP")
    if raw is not None:
        return raw.strip().lower() in ("1", "true", "yes")
    return False

OLLAMA_USE_MMAP = _resolve_ollama_use_mmap()
WORD_BANK = load_word_bank()

def resolve_whisper_model_path(model_name_or_path: str) -> Optional[str]:
    """Resolve local flat model directory in /root/models, /workspace/models or filesystem if present."""
    base_name = os.path.basename(model_name_or_path.rstrip("/"))
    candidates = []

    # 1. Local high-speed NVMe SSD paths (/root/models)
    candidates.append(os.path.join("/root/models", base_name))
    candidates.append(os.path.join("/root/models", f"faster-whisper-{base_name}"))
    if not os.path.isabs(model_name_or_path):
        candidates.append(os.path.join("/root/models", model_name_or_path))
        candidates.append(os.path.join("/root/models", f"faster-whisper-{model_name_or_path}"))

    # 2. Direct path if valid directory
    if os.path.isdir(model_name_or_path):
        candidates.append(model_name_or_path)

    # 3. Network Global Volume paths (/workspace/models)
    candidates.append(os.path.join("/workspace/models", base_name))
    candidates.append(os.path.join("/workspace/models", f"faster-whisper-{base_name}"))
    if not os.path.isabs(model_name_or_path):
        candidates.append(os.path.join("/workspace/models", model_name_or_path))
        candidates.append(os.path.join("/workspace/models", f"faster-whisper-{model_name_or_path}"))

    # Prefer directories with model.bin present
    for c in candidates:
        if os.path.isdir(c) and os.path.isfile(os.path.join(c, "model.bin")):
            return c

    # Fallback to any directory candidate that exists
    for c in candidates:
        if os.path.isdir(c):
            return c

    return None

def load_whisper_model(model_name: str, device: str = "cuda", compute_type: str = "float16"):
    """Load Faster-Whisper model from flat directory if present, else fallback with self-healing."""
    t0 = time.time()
    resolved_dir = resolve_whisper_model_path(model_name)
    if resolved_dir:
        logging.info(f"[Whisper Init] Loading faster-whisper from local directory: {resolved_dir} (local_files_only=True)...")
        m = WhisperModel(resolved_dir, device=device, compute_type=compute_type, local_files_only=True)
        logging.info(f"[Whisper Init] Whisper model loaded into GPU in {time.time() - t0:.2f}s from local disk!")
        return m

    try:
        logging.warning(f"[Whisper Init] Local model NOT found! Downloading '{model_name}' from web (HuggingFace)...")
        m = WhisperModel(model_name, device=device, compute_type=compute_type)
        logging.info(f"[Whisper Init] Whisper model downloaded and loaded in {time.time() - t0:.2f}s.")
        return m
    except Exception as e:
        logging.warning(f"[Whisper Init] Failed to load faster-whisper model ({e}). Purging corrupted model cache...")
        cache_patterns = [
            "/tmp/hf_cache/hub/models--Systran--faster-whisper*",
            os.path.expanduser("~/.cache/huggingface/hub/models--Systran--faster-whisper*"),
            "/workspace/huggingface/hub/models--Systran--faster-whisper*",
        ]
        purged = False
        for pattern in cache_patterns:
            for p in glob.glob(pattern):
                logging.info(f"[Whisper Init] Purging corrupted cache: {p}")
                shutil.rmtree(p, ignore_errors=True)
                purged = True
        if purged:
            logging.info("[Whisper Init] Corrupted cache purged successfully. Retrying fresh model download...")
            return WhisperModel(model_name, device=device, compute_type=compute_type)
        raise

def warmup_ollama(model_name: str, host: str = "http://127.0.0.1:11434", max_retries: int = 2):
    """Pre-warm Ollama LLM into GPU VRAM so subsequent translation requests are instantaneous."""
    for attempt in range(max_retries):
        logging.info(f"[Ollama Init] Pre-warming Ollama {model_name} in GPU VRAM (attempt {attempt + 1}/{max_retries})...")
        t0 = time.time()
        try:
            req = urllib.request.Request(
                f"{host}/api/chat",
                data=json.dumps({
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": build_translation_system_prompt("Dutch", "English")},
                        {"role": "user", "content": build_translation_user_message("Goedemorgen.")},
                    ],
                    "stream": False,
                    "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 16, "use_mmap": OLLAMA_USE_MMAP},
                    "keep_alive": -1,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=1000) as resp:
                if resp.status == 200:
                    logging.info(f"[Ollama Init] Ollama {model_name} pre-warmed in GPU VRAM in {time.time() - t0:.2f}s!")
                    return True
        except Exception as e:
            logging.warning(f"[Ollama Init] Pre-warming attempt {attempt + 1} notice: {e}")
            if attempt < max_retries - 1:
                time.sleep(3.0)
    logging.error(f"[Ollama Init] Warning: Ollama {model_name} could not be pre-warmed within timeout.")
    return False

# Parallel GPU initialization: start Ollama warmup while Faster-Whisper loads into GPU VRAM
with concurrent.futures.ThreadPoolExecutor(max_workers=1) as _init_executor:
    _ollama_warmup_future = _init_executor.submit(lambda: warmup_ollama(OLLAMA_MODEL, OLLAMA_URL))
    model = load_whisper_model(WHISPER_MODEL, device="cuda", compute_type="float16")
    logging.info("Whisper model initialized and ready.")
    ollama_ready = _ollama_warmup_future.result()

if ollama_ready:
    logging.info("Ollama model initialized and ready.")
else:
    logging.warning("[Ollama Init] Proceeding with lazy single-flight warmup on first translation request.")

# Global Client for Ollama
client = ollama.AsyncClient(host=OLLAMA_URL, timeout=1000.0)

_ollama_load_lock: Optional[asyncio.Lock] = None
_ollama_load_lock_loop: Optional[asyncio.AbstractEventLoop] = None

async def ensure_ollama_ready() -> bool:
    """Ensure Ollama model is loaded into VRAM using a single-flight lock so concurrent chains do not abort each other."""
    global ollama_ready, _ollama_load_lock, _ollama_load_lock_loop
    if ollama_ready:
        return True
    loop = asyncio.get_running_loop()
    if _ollama_load_lock is None or _ollama_load_lock_loop is not loop:
        _ollama_load_lock = asyncio.Lock()
        _ollama_load_lock_loop = loop
    async with _ollama_load_lock:
        if ollama_ready:
            return True
        ok = await loop.run_in_executor(None, warmup_ollama, OLLAMA_MODEL, OLLAMA_URL, 1)
        if ok:
            ollama_ready = True
            logging.info("Ollama model initialized and ready.")
        return ollama_ready

# --- Automatic Shutdown Timer (Activity-Based) ---
# Default to 90 minutes (5400 seconds) to prevent runaway costs
MAX_RUN_TIME = int(os.getenv("MAX_RUN_TIME_SEC", "5400"))

last_activity_time = time.time()
last_logged_activity = 0.0

def reset_session_timer(reason: str = "activity"):
    global last_activity_time, last_logged_activity
    last_activity_time = time.time()
    last_logged_activity = last_activity_time
    logging.info(f"SHUTDOWN TIMER: Reset triggered ({reason}). Auto-shutdown postponed by {MAX_RUN_TIME/60:.1f} minutes.")

@app.get("/health")
def health_check():
    return {"status": "ok", "whisper_ready": True, "ollama_ready": ollama_ready}

@app.get("/reset_timer")
@app.post("/reset_timer")
async def api_reset_timer():
    reset_session_timer("HTTP API call")
    return {"status": "ok", "message": f"Timer reset. Next shutdown in {MAX_RUN_TIME/60:.1f} minutes."}


@app.post("/extract-glossary")
async def api_extract_glossary(payload: dict):
    """Extract up to max_terms ASR-sensitive Dutch church/Bible terms from a liturgy using gemma3:12b, with local fallback."""
    liturgy_text = str(payload.get("liturgy_text") or "").strip()
    base_glossary = str(payload.get("base_glossary") or "").strip()
    try:
        max_terms = max(1, min(20, int(payload.get("max_terms", 15))))
    except (TypeError, ValueError):
        max_terms = 15

    if not liturgy_text:
        return {"status": "ok", "source": "empty", "terms": []}

    reset_session_timer("Glossary extraction API call")
    # Keep prompt compact even for full KerkBeamer PDFs
    clipped_liturgy = liturgy_text[:6000]
    system_prompt = (
        "Je bent een strikte Nederlandse terminologie-extractor voor spraakherkenning (Whisper) in een kerkdienst.\n"
        f"Extraheer maximaal {max_terms} woorden of korte begrippen die lastig of homofoon-gevoelig zijn voor Nederlandse spraakherkenning, "
        "uit de volgende categorieën:\n"
        "1. Namen van voorgangers, sprekers, gemeenteleden, organisaties of plaatsen.\n"
        "2. Preekthema en korte theologische kernbegrippen of feestdagen uit de tekst.\n"
        "3. Bijbelboeken en Bijbelse persoons- en plaatsnamen die in de tekst of in een expliciet daarin genoemd Bijbelgedeelte voorkomen.\n"
        "4. Specifieke namen van bijzondere diensten, doelen of collectes.\n"
        "STRIKTE ANTI-HALLUCINATIEREGEL: Neem UITSLUITEND termen op die letterlijk in de onderstaande liturgie staan "
        "(of directe Bijbelse eigennamen uit een expliciet daarin genoemd Bijbelgedeelte). "
        "Verzin of kopieer NOOIT namen of termen die niet in de aangeleverde liturgie voorkomen.\n"
        "Sla termen over die al in de basiswoordenlijst staan en negeer standaard liturgie-ruis "
        "(zoals begroetingen, datums, tijdstippen, liednummers, liedbundel-afkortingen en algemene kopjes).\n"
        "Geef UITSLUITEND een komma-gescheiden lijst terug — geen uitleg, geen nummering, geen markdown."
    )
    user_prompt = (
        f"Basiswoordenlijst (NIET herhalen): {base_glossary}\n\n"
        f"Liturgie:\n{clipped_liturgy}"
    )

    try:
        global ollama_ready
        if not ollama_ready:
            await ensure_ollama_ready()
        response = await client.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": 0.0, "num_ctx": 4096, "num_predict": 160, "use_mmap": OLLAMA_USE_MMAP},
            keep_alive=-1,
        )
        raw_out = (response.get("message", {}).get("content") or "").strip()
        parsed = _parse_glossary_terms(raw_out)
        terms = _deduplicate_glossary_terms(parsed, base_glossary_text=base_glossary, max_terms=max_terms)
        if terms:
            logging.info(f"[Glossary] Extracted {len(terms)} terms via Ollama ({OLLAMA_MODEL}): {terms}")
            return {"status": "ok", "source": "ollama", "terms": terms}
    except Exception as e:
        logging.warning(f"[Glossary] Ollama extraction failed ({type(e).__name__}: {e}); using local fallback.")

    fallback_terms = _extract_glossary_fallback(liturgy_text, base_glossary_text=base_glossary, max_terms=min(12, max_terms))
    logging.info(f"[Glossary] Extracted {len(fallback_terms)} terms via local fallback: {fallback_terms}")
    return {"status": "ok", "source": "fallback", "terms": fallback_terms}

def auto_shutdown():
    print(f"SHUTDOWN TIMER: Active. Server will shut down after {MAX_RUN_TIME/60:.1f} minutes of inactivity.")
    
    while True:
        time.sleep(15)
        elapsed = time.time() - last_activity_time
        if elapsed >= MAX_RUN_TIME:
            print(f"SHUTDOWN TIMER: Inactivity limit reached ({int(elapsed)}s). Attempting to stop pod...")
            break
            
    # RunPod injects RUNPOD_POD_ID automatically. 
    # The user must provide RUNPOD_API_KEY in the environment variables.
    api_key = os.getenv("RUNPOD_API_KEY", "").strip()
    pod_id = os.getenv("RUNPOD_POD_ID", "").strip()
    
    if api_key and pod_id:
        terminated = False
        # 1. Primary: REST API v2 DELETE https://api.runpod.io/v2/pods/{pod_id}
        rest_url = f"https://api.runpod.io/v2/pods/{pod_id}"
        rest_headers = {
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        }
        for attempt in range(2):
            try:
                req = urllib.request.Request(rest_url, headers=rest_headers, method="DELETE")
                with urllib.request.urlopen(req, timeout=10) as resp:
                    status = getattr(resp, "status", getattr(resp, "code", 200))
                    if status in (200, 202, 204) or (200 <= status < 300):
                        print(f"SHUTDOWN TIMER: Successfully stopped pod {pod_id} via REST v2 (status {status}).")
                        terminated = True
                        break
            except urllib.error.HTTPError as he:
                if he.code == 429 and attempt == 0:
                    retry_after = he.headers.get("Retry-After") if hasattr(he, "headers") and he.headers else None
                    wait_s = 2.0
                    if retry_after:
                        try:
                            wait_s = float(retry_after)
                        except (ValueError, TypeError):
                            wait_s = 2.0
                    print(f"SHUTDOWN TIMER: Rate limited (429) on REST v2 DELETE, retrying in {wait_s:.1f}s...")
                    time.sleep(wait_s)
                    continue
                print(f"SHUTDOWN TIMER: REST v2 DELETE failed (HTTP {he.code}). Trying GraphQL fallback...")
                break
            except Exception as e:
                print(f"SHUTDOWN TIMER: REST v2 DELETE error: {e}. Trying GraphQL fallback...")
                break

        # 2. Fallback: GraphQL podTerminate
        if not terminated:
            try:
                url = "https://api.runpod.io/graphql"
                mutation = f"""
                mutation {{
                    podTerminate(input: {{podId: "{pod_id}"}})
                }}
                """
                data = json.dumps({"query": mutation}).encode("utf-8")
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
                }
                req = urllib.request.Request(url, data=data, headers=headers)
                with urllib.request.urlopen(req, timeout=10) as response:
                    print("RunPod Terminate API Response (GraphQL fallback):", response.read().decode())
            except Exception as e:
                print(f"Failed to call RunPod API: {e}")
    else:
        print("WARNING: RUNPOD_API_KEY or RUNPOD_POD_ID not found in environment.")
        print("The server will exit, but RunPod might restart it automatically. Please add RUNPOD_API_KEY to your template.")
        
    os._exit(0) # Forcefully exit the process as a fallback

threading.Thread(target=auto_shutdown, daemon=True).start()

DUTCH_FUNCTION_WORDS = {
    "het", "een", "van", "dat", "niet", "maar", "zijn",
    "voor", "moeten", "moet", "worden", "altijd", "bidden", "wereld", "behouden",
}


def _looks_untranslated(source_nl: str, translated: str, target_lang: str) -> bool:
    """Detect when a non-Dutch target translation still contains untranslated Dutch text."""
    if not source_nl or not translated or not target_lang:
        return False
    target_code = target_lang.split("-")[0].lower().strip()
    if target_code == "nl":
        return False

    src_words = re.findall(r"[a-zA-ZÀ-ÿ]+", source_nl.lower())
    if len(src_words) < 5:
        return False
    trans_words = re.findall(r"[a-zA-ZÀ-ÿ]+", translated.lower())
    if not trans_words:
        return False

    src_set = set(src_words)
    trans_set = set(trans_words)
    overlap = len(src_set & trans_set) / len(src_set)
    if overlap > 0.55:
        return True

    if target_code == "en":
        nl_hits = sum(1 for w in trans_set if w in DUTCH_FUNCTION_WORDS)
        if nl_hits >= 3:
            return True

    return False


async def translate_text(text: str, target_lang: str, source_lang: str, prev_context: str = ""):
    if not text or "***" in text:
        return text
    if not target_lang:
        return ""
        
    source_code = source_lang.split("-")[0].lower() if source_lang else "nl"
    target_code = target_lang.split("-")[0].lower() if target_lang else "en"
    if target_code == source_code:
        return text

    source_lang_name = LANG_NAMES.get(source_code, source_code)
    target_lang_name = LANG_NAMES.get(target_code, target_lang)

    system_prompt = build_translation_system_prompt(source_lang_name, target_lang_name, prev_context=prev_context)
    user_message = build_translation_user_message(text)
    num_predict = compute_num_predict(text, target_code)

    t_trans_start = time.time()
    try:
        global ollama_ready
        if not ollama_ready:
            await ensure_ollama_ready()
        response = await client.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            options={"temperature": 0, "num_ctx": 2048, "num_predict": num_predict, "use_mmap": OLLAMA_USE_MMAP},
            keep_alive=-1,
        )
        ollama_ready = True
        t = response['message']['content'].strip()
        cleaned = clean_translation_meta(t)

        if is_expansion_anomaly(text, cleaned, target_code):
            logging.warning(
                f"[Ollama] Expansion anomaly detected ({source_code}->{target_code}): "
                f"src_len={len(text)}, trans_len={len(cleaned)}. Retrying strictly without context."
            )
            retry_num_predict = max(32, int(max(1, len(text.split())) * 2.2) + 12)
            retry_system_prompt = (
                build_translation_system_prompt(source_lang_name, target_lang_name, prev_context="")
                + "\nCRITICAL: Previous attempt expanded beyond source text. "
                "Translate ONLY the spoken content in <text>. Do NOT quote or add Bible verses."
            )
            retry_user_message = build_translation_user_message(text)
            retry_resp = await client.chat(
                model=OLLAMA_MODEL,
                messages=[
                    {"role": "system", "content": retry_system_prompt},
                    {"role": "user", "content": retry_user_message},
                ],
                options={"temperature": 0, "num_ctx": 2048, "num_predict": retry_num_predict, "use_mmap": OLLAMA_USE_MMAP},
                keep_alive=-1,
            )
            retry_cleaned = clean_translation_meta(retry_resp['message']['content'].strip())
            if retry_cleaned:
                cleaned = retry_cleaned

        if source_code == "nl" and _looks_untranslated(text, cleaned, target_code):
            logging.warning(
                f"[Ollama] Untranslated Dutch detected in {target_code} output: '{cleaned}'. Retrying once with temperature=0.2."
            )
            untrans_user_message = (
                f"{user_message}\n"
                f"CRITICAL: Your previous output still contained Dutch. "
                f"Translate EVERY Dutch word into natural {target_lang_name} now."
            )
            untrans_resp = await client.chat(
                model=OLLAMA_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": untrans_user_message},
                ],
                options={"temperature": 0.2, "num_ctx": 2048, "num_predict": num_predict, "use_mmap": OLLAMA_USE_MMAP},
                keep_alive=-1,
            )
            untrans_cleaned = clean_translation_meta(untrans_resp['message']['content'].strip())
            if untrans_cleaned and not is_expansion_anomaly(text, untrans_cleaned, target_code):
                cleaned = untrans_cleaned

        trans_elapsed = time.time() - t_trans_start
        logging.info(f"[Ollama] Translated ({source_code}->{target_code}) in {trans_elapsed:.3f}s: '{cleaned}'")
        return cleaned
    except Exception as e:
        logging.error(f"[Ollama] Translation Error ({source_code}->{target_code}): {type(e).__name__}: {e}")
        return text


@app.websocket("/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logging.info("Desktop Client connected to RunPod Server")
    reset_session_timer("Desktop Client connected")
    
    # Track prompt context for sliding window
    last_transcript = ""
    recent_final_segments: deque = deque(maxlen=3)
    active_liturgy_module = "opening_liturgie"
    current_seg_id = None
    current_status = "final"
    current_sample_width = 4
    last_processed_seg_id = None
    active_chain_tasks: Dict[str, asyncio.Task] = {}
    chain_active_count: Dict[str, int] = {"trans1": 0, "trans2": 0, "trans3": 0}
    chain_busy: Dict[str, bool] = {"trans1": False, "trans2": False, "trans3": False}
    chain_task_gen: Dict[str, int] = {"trans1": 0, "trans2": 0, "trans3": 0}
    latest_final_seg: Dict[str, str] = {}
    ws_send_lock = asyncio.Lock()

    async def safe_send_json(payload: dict):
        async with ws_send_lock:
            await websocket.send_json(payload)
    
    # Default configs
    config = {
        "source_lang": "nl",
        "target_lang_1": "en",
        "target_lang_2": "ru",
        "target_lang_3": "fa",
        "target_lang_4": "nl",
        "enable_trans_3": True,
        "enable_trans_4": False,
        "back_trans_source": "trans1",
        "glossary_text": "",
        "glossary_phrases": [],
        "extra_glossary_terms": [],
    }
    
    try:
        while True:
            message = await websocket.receive()
            
            if "text" in message:
                try:
                    data = json.loads(message["text"])
                    if data.get("action") == "config":
                        config.update(data)
                        logging.info(f"Server config updated: {config}")
                        reset_session_timer("Client config received")
                    elif data.get("action") == "audio_meta":
                        current_seg_id = data.get("seg_id")
                        current_status = data.get("status", "final")
                    elif data.get("action") == "audio":
                        current_seg_id = data.get("id") or data.get("seg_id")
                        current_status = data.get("status", "final")
                        if "sample_width" in data:
                            current_sample_width = int(data["sample_width"])
                    elif data.get("action") == "reset_timer":
                        reset_session_timer("Client heartbeat/timer reset")
                    elif data.get("action") == "probe":
                        probe_id = data.get("id", f"probe_{int(time.time()*1000)}")
                        reset_session_timer("Heartbeat probe")
                        await safe_send_json({
                            "id": probe_id,
                            "type": "probe_response",
                            "status": "ok"
                        })
                except Exception as e:
                    logging.error(f"JSON parse error: {e}")
                    
            elif "bytes" in message:
                try:
                    audio_bytes = message["bytes"]
                    if not audio_bytes:
                        continue
                    global last_activity_time, last_logged_activity
                    last_activity_time = time.time()
                    if time.time() - last_logged_activity > 60:
                        last_logged_activity = time.time()
                        logging.info(f"SHUTDOWN TIMER: Active audio streaming. Auto-shutdown postponed by {MAX_RUN_TIME/60:.1f} minutes.")
                        
                    if current_sample_width == 2:
                        audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                    else:
                        try:
                            parsed = np.frombuffer(audio_bytes, dtype=np.float32)
                            if np.all(np.isfinite(parsed)) and np.max(np.abs(parsed)) <= 5.0:
                                audio_np = parsed
                            else:
                                audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                        except Exception:
                            audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                    
                    seg_id = current_seg_id or f"seg_{int(time.time()*1000)}"
                    status = current_status or "final"
                    is_same_segment = bool(last_processed_seg_id and last_processed_seg_id == seg_id)

                    # 1. Transcribe with context
                    source_code = config["source_lang"].split("-")[0]
                    transcribe_args = {
                        "language": source_code,
                        "task": "transcribe",
                        "temperature": 0.0,
                        "condition_on_previous_text": False,
                    }
                    
                    prompt_text, new_module, prompt_stats = build_dynamic_whisper_prompt(
                        extra_glossary_terms=config.get("extra_glossary_terms") or None,
                        base_glossary_text=(config.get("glossary_text") or "").strip(),
                        last_transcript=last_transcript,
                        recent_texts=list(recent_final_segments),
                        current_module=active_liturgy_module,
                        word_bank=WORD_BANK,
                        tokenizer=getattr(model, "hf_tokenizer", None),
                        max_tokens=MAX_WHISPER_PROMPT_TOKENS,
                    )
                    if new_module != active_liturgy_module:
                        logging.info(
                            f"[Whisper Prompt] Module switched: {active_liturgy_module} -> {new_module} "
                            f"(tot={prompt_stats.get('total_tokens', 0)} tok)"
                        )
                        active_liturgy_module = new_module
                    if prompt_text:
                        transcribe_args["initial_prompt"] = prompt_text
                        
                    t_stt_start = time.time()
                    loop = asyncio.get_running_loop()
                    def _transcribe():
                        segments, info = model.transcribe(audio_np, **transcribe_args)
                        return "".join(segment.text for segment in segments).strip()

                    text = await loop.run_in_executor(None, _transcribe)
                    stt_elapsed = time.time() - t_stt_start
                    audio_dur = len(audio_np) / 16000.0 if len(audio_np) > 0 else 0.0
                    logging.info(f"[Whisper] Transcribed {audio_dur:.2f}s audio in {stt_elapsed:.3f}s: '{text}'")
                    
                    # Anti-Hallucination
                    if text:
                        filtered = filter_anti_hallucination(
                            text,
                            last_transcript=last_transcript,
                            glossary_phrases=config.get("glossary_phrases") or None,
                            is_same_segment=is_same_segment,
                        )
                        text = filtered or ""

                    if not text:
                        continue
                        
                    prev_ctx = " ".join(recent_final_segments).strip()
                    last_processed_seg_id = seg_id
                    if status == "final":
                        recent_final_segments.append(text)
                        last_transcript = text[-1200:]
                        current_seg_id = None
                        current_status = "final"
                    
                    # Dispatch to websocket
                    await safe_send_json({
                        "id": seg_id,
                        "status": status,
                        "is_delta": False,
                        "col1_text": text
                    })
                    
                    # Dispatch parallel translation chains with is_busy skip logic and guaranteed final completion
                    async def process_translation_chain(col_key_1, lang_1, col_key_2, lang_2, segment_id, segment_status, current_text, prev_task, my_gen, prev_context_str=""):
                        chain_active_count[col_key_1] += 1
                        chain_busy[col_key_1] = True
                        try:
                            if prev_task and not prev_task.done():
                                try:
                                    await asyncio.wait_for(asyncio.shield(prev_task), timeout=3.0)
                                except Exception:
                                    pass

                            # First translation (direct from source_lang -> EN / RU / FA)
                            text_1 = await translate_text(current_text, lang_1, config["source_lang"], prev_context=prev_context_str)
                            col_map_1 = {"trans1": "col2_text", "trans2": "col3_text", "trans3": "col4_text"}
                            col_idx_1 = col_map_1.get(col_key_1, "col2_text")

                            is_superseded = (
                                segment_status == "interim"
                                and (
                                    latest_final_seg.get(col_key_1) == segment_id
                                    or my_gen < chain_task_gen.get(col_key_1, 0)
                                )
                            )
                            if is_superseded:
                                logging.info(f"[{col_key_1}] Suppressed stale interim translation for segment {segment_id} (superseded by final/newer)")
                                return

                            await safe_send_json({
                                "id": segment_id,
                                "status": segment_status,
                                "is_delta": False,
                                col_idx_1: text_1
                            })

                            # Optional Back-translation (e.g. EN / RU / FA -> NL) - ONLY on final chunks
                            if col_key_2 and lang_2 and segment_status == "final":
                                text_2 = await translate_text(text_1, lang_2, lang_1, prev_context="")
                                col_idx_2 = "col4_text" if col_key_2 == "trans3" else "col5_text"

                                await safe_send_json({
                                    "id": segment_id,
                                    "status": segment_status,
                                    "is_delta": False,
                                    col_idx_2: text_2
                                })
                        except Exception as ex:
                            logging.error(f"Error in translation chain {col_key_1}: {ex}", exc_info=True)
                        finally:
                            chain_active_count[col_key_1] = max(0, chain_active_count[col_key_1] - 1)
                            chain_busy[col_key_1] = (chain_active_count[col_key_1] > 0)

                    back_src = str(config.get("back_trans_source", "trans1")).strip().lower()
                    if back_src not in ("trans1", "trans2", "trans3"):
                        back_src = "trans1"
                    back_enabled = bool(config.get("enable_trans_4")) and bool(config.get("target_lang_4"))
                    back_lang = config.get("target_lang_4") if back_enabled else None

                    def dispatch_direct_chain(chain_key: str, target_lang: str):
                        c_back_key = "trans4" if (back_enabled and back_src == chain_key) else None
                        c_back_lang = back_lang if c_back_key else None
                        if chain_busy.get(chain_key, False):
                            if status == "final":
                                chain_task_gen[chain_key] += 1
                                my_gen = chain_task_gen[chain_key]
                                latest_final_seg[chain_key] = seg_id
                                prev_t = active_chain_tasks.get(chain_key)
                                active_chain_tasks[chain_key] = asyncio.create_task(
                                    process_translation_chain(chain_key, target_lang, c_back_key, c_back_lang, seg_id, status, text, prev_t, my_gen, prev_ctx)
                                )
                            # else: skip interim chunk while chain is busy to prevent socket aborts
                        else:
                            chain_task_gen[chain_key] += 1
                            my_gen = chain_task_gen[chain_key]
                            if status == "final":
                                latest_final_seg[chain_key] = seg_id
                            chain_busy[chain_key] = True
                            prev_t = active_chain_tasks.get(chain_key)
                            active_chain_tasks[chain_key] = asyncio.create_task(
                                process_translation_chain(chain_key, target_lang, c_back_key, c_back_lang, seg_id, status, text, prev_t, my_gen, prev_ctx)
                            )

                    # Chain 1: Direct trans1 (default EN)
                    if config.get("target_lang_1"):
                        dispatch_direct_chain("trans1", config.get("target_lang_1"))

                    # Chain 2: Direct trans2 (default RU)
                    if config.get("target_lang_2"):
                        dispatch_direct_chain("trans2", config.get("target_lang_2"))

                    # Chain 3: Direct trans3 (default FA)
                    if config.get("enable_trans_3") and config.get("target_lang_3"):
                        dispatch_direct_chain("trans3", config.get("target_lang_3"))
                except Exception as e:
                    logging.error(f"Error processing audio chunk: {e}", exc_info=True)

    except WebSocketDisconnect:
        logging.info("Client disconnected.")
    except Exception as e:
        logging.error(f"Unexpected WS Error: {e}")
    finally:
        for t in active_chain_tasks.values():
            if not t.done():
                t.cancel()

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False,
        ws_ping_interval=30.0,
        ws_ping_timeout=120.0,
    )
