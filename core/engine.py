"""Central transcription orchestrator coordinating audio capture, STT, and translation."""

import asyncio
import os
import time
from typing import Any, Callable, Dict, List, Optional

from core.audio import AudioStream
from core.glossary import (
    MAX_GLOSSARY_CHARS,
    deduplicate_against_base,
    extract_glossary_fallback,
    merge_glossary_text,
)
from core.stt.cloud_engine import CloudSTTEngine
from core.stt.local_engine import LocalSTTEngine
from core.stt.runpod_engine import RunPodSTTEngine
from core.translation import Translator
from core.utils import DEFAULT_RUNPOD_GPU, parse_bool, resolve_pipeline_mode, resource_path


class TranscriptionEngine:
    """Manages audio capture, speech recognition, and multilingual translations."""

    def __init__(self, broadcast_callback: Callable[[Dict[str, Any]], Any]):
        self.pipeline_mode = resolve_pipeline_mode()

        # State (shared across all engines)
        self.source_lang = os.getenv("SOURCE_LANG", "nl-NL")
        self.target_lang_1 = os.getenv("TARGET_LANG_1", "en")
        self.target_lang_2 = os.getenv("TARGET_LANG_2", "ru")
        self.target_lang_3 = os.getenv("TARGET_LANG_3", "fa")
        self.target_lang_4 = os.getenv("TARGET_LANG_4", "nl-NL")
        self.enable_trans_3 = parse_bool(os.getenv("ENABLE_TRANS_3", "true"))
        self.enable_trans_4 = parse_bool(os.getenv("ENABLE_TRANS_4", "false"))
        _raw_bts = os.getenv("BACK_TRANS_SOURCE", "trans1").strip().lower()
        self.back_trans_source = _raw_bts if _raw_bts in ("trans1", "trans2", "trans3") else "trans1"
        self.is_paused = False
        self.restart_required = False

        self.broadcast = broadcast_callback
        self.audio_stream = AudioStream()

        # Timing / VAD state
        self.silence_frames = 0
        self.speech_frames = 0
        self.current_seg_id = f"seg_{int(time.time()*1000)}"
        self.last_translate_time = 0.0
        self.translate_interval = int(os.getenv("TRANSLATE_INTERVAL_SEC", "10"))
        self.silence_threshold_ms = int(os.getenv("SILENCE_THRESHOLD_MS", "500"))
        self.translate_count = 0

        # Dynamic sliding session window configuration
        initial_min = os.getenv("INITIAL_SESSION_WINDOW_MINUTES")
        if initial_min is None:
            initial_min = os.getenv("MAX_SESSION_MINUTES", "15")
        self.initial_session_window_minutes = float(initial_min)
        self.extend_window_minutes = float(os.getenv("EXTEND_WINDOW_MINUTES", "15"))
        self.max_session_ceiling_minutes = float(os.getenv("MAX_SESSION_CEILING_MINUTES", "180"))
        self.MAX_DURATION_SECONDS = int(self.initial_session_window_minutes * 60)

        now = time.time()
        self.session_start_time = now
        self.session_expiry_time = now + self.initial_session_window_minutes * 60
        self.session_ceiling_time = now + self.max_session_ceiling_minutes * 60

        self.min_local_chunk_s = float(os.getenv("MIN_LOCAL_CHUNK_S", "3.5"))
        self.interim_chunk_s = float(os.getenv("INTERIM_CHUNK_S", "5.0"))
        self.max_local_chunk_s = float(os.getenv("MAX_LOCAL_CHUNK_S", "25.0"))
        self.soft_ceiling_margin_s = float(os.getenv("SOFT_CEILING_MARGIN_S", "2.0"))
        self.hard_ceiling_grace_s = float(os.getenv("HARD_CEILING_GRACE_S", "1.5"))
        self.micro_pause_ms = int(os.getenv("MICRO_PAUSE_MS", "90"))
        self.max_silence_flush_ms = int(os.getenv("MAX_SILENCE_FLUSH_MS", "2000"))
        self.silence_heartbeat_sec = float(os.getenv("SILENCE_HEARTBEAT_SEC", "60"))
        self.min_speech_frames = 10
        self.last_transcript = ""

        # Load glossary if exists
        self.base_glossary_text = ""
        self.base_glossary_phrases: List[str] = []
        self.extra_glossary_terms: List[str] = []
        self.liturgy_text: str = ""
        self.liturgy_filename: str = ""
        self.liturgy_source: str = "none"
        self.liturgy_pending_pod_extraction: bool = False
        self.glossary_text = ""
        self.glossary_phrases: List[str] = []
        glos_path = resource_path("SpGlos.txt")
        if os.path.exists(glos_path):
            try:
                with open(glos_path, "r", encoding="utf-8") as f:
                    self.base_glossary_text = f.read().strip()
                    self.base_glossary_phrases = [p.strip() for p in self.base_glossary_text.split(",") if p.strip()]
                    self.glossary_text = self.base_glossary_text
                    self.glossary_phrases = list(self.base_glossary_phrases)
                    print(f"Loaded glossary from {glos_path}: {len(self.glossary_phrases)} phrases")
            except Exception as e:
                print(f"Notice: Could not read glossary file {glos_path}: {e}")

        # Translation module
        self.translator = Translator(
            pipeline_mode=self.pipeline_mode,
            source_lang=self.source_lang,
        )

        # Translation tasks tracking (for cancellation of superseded in-flight translations)
        self.active_translation_tasks: Dict[str, asyncio.Task] = {}
        self.active_translation_meta: Dict[str, tuple] = {}
        self.last_boot_telemetry: Optional[dict] = None

        # Watchdog & session lifecycle tracking
        self._session_expired: bool = False
        self._watchdog_task: Optional[asyncio.Task] = None

        # Initialize appropriate STT engine
        if self.pipeline_mode == "cloud":
            self.stt_engine = CloudSTTEngine(self)
        elif self.pipeline_mode == "runpod":
            self.stt_engine = RunPodSTTEngine(self)
        else:
            self.stt_engine = LocalSTTEngine(self)

    # --- Dynamic Liturgy Glossary Management ---

    def get_liturgy_status(self) -> dict:
        """Return current dynamic liturgy glossary state for UI badge & API."""
        return {
            "type": "liturgy_status",
            "active": bool(self.extra_glossary_terms),
            "count": len(self.extra_glossary_terms),
            "terms": list(self.extra_glossary_terms),
            "source": self.liturgy_source,
            "filename": self.liturgy_filename,
            "pending_pod_extraction": self.liturgy_pending_pod_extraction,
            "total_glossary_chars": len(self.glossary_text),
        }

    def set_extra_glossary_terms(self, terms: List[str], source: str = "manual", pending_pod: Optional[bool] = None) -> dict:
        """Apply extra liturgy terms on top of SpGlos.txt (within 620-char budget) and mark RunPod config dirty."""
        deduped = deduplicate_against_base(terms, base_glossary_text=self.base_glossary_text, max_terms=15)
        self.extra_glossary_terms = deduped
        self.liturgy_source = source if deduped else "none"
        if pending_pod is not None:
            self.liturgy_pending_pod_extraction = pending_pod
        elif source == "manual":
            self.liturgy_pending_pod_extraction = False

        merged_text, merged_phrases = merge_glossary_text(
            self.base_glossary_text,
            self.extra_glossary_terms,
            max_chars=MAX_GLOSSARY_CHARS,
        )
        self.glossary_text = merged_text
        self.glossary_phrases = merged_phrases

        if hasattr(self.stt_engine, "config_dirty"):
            self.stt_engine.config_dirty = True

        status = self.get_liturgy_status()
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self.broadcast(status))
        except RuntimeError:
            pass
        return status

    def clear_extra_glossary_terms(self) -> dict:
        """Clear dynamic liturgy terms and restore base SpGlos.txt."""
        self.liturgy_text = ""
        self.liturgy_filename = ""
        self.liturgy_pending_pod_extraction = False
        return self.set_extra_glossary_terms([], source="none", pending_pod=False)

    async def process_liturgy(self, liturgy_text: str, filename: str = "") -> dict:
        """Process uploaded liturgy text/PDF: activate fallback immediately, then upgrade via RunPod if ready."""
        clean_text = (liturgy_text or "").strip()
        if not clean_text:
            return self.clear_extra_glossary_terms()

        self.liturgy_text = clean_text
        self.liturgy_filename = filename

        # 1. Immediate local fallback (<5ms) so terms are active right away
        fallback_terms = extract_glossary_fallback(clean_text, base_glossary_text=self.base_glossary_text, max_terms=12)
        is_runpod = hasattr(self.stt_engine, "extract_glossary_from_pod")
        self.set_extra_glossary_terms(fallback_terms, source="fallback", pending_pod=is_runpod)

        # 2. If RunPod pod is already running & reachable, upgrade immediately via gemma3:12b
        if is_runpod:
            pod_terms = await self.stt_engine.extract_glossary_from_pod(
                clean_text,
                base_glossary=self.base_glossary_text,
                max_terms=15,
            )
            if pod_terms:
                return self.set_extra_glossary_terms(pod_terms, source="ollama", pending_pod=False)

        return self.get_liturgy_status()

    # --- Dynamic Sliding Session Timer ---

    def reset_session_timer(self, reason: str = "manual_start") -> None:
        """Reset session start, expiry, and ceiling timestamps."""
        self._session_expired = False
        now = time.time()
        self.session_start_time = now
        self.session_expiry_time = now + self.initial_session_window_minutes * 60
        self.session_ceiling_time = now + self.max_session_ceiling_minutes * 60
        self._broadcast_timer_update(reason=reason)

    def extend_session_window(self, reason: str = "stt_activity") -> None:
        """Extend sliding session window up to the maximum ceiling."""
        now = time.time()
        proposed_expiry = min(now + self.extend_window_minutes * 60, self.session_ceiling_time)
        self.session_expiry_time = min(max(self.session_expiry_time, proposed_expiry), self.session_ceiling_time)
        self._broadcast_timer_update(reason=reason)

    def _broadcast_timer_update(self, reason: str) -> None:
        """Broadcast session timer update to connected clients."""
        remaining_sec = max(0, int(self.session_expiry_time - time.time()))
        msg = {
            "type": "session_timer",
            "remaining_sec": remaining_sec,
            "reason": reason,
        }
        try:
            res = self.broadcast(msg)
            if asyncio.iscoroutine(res):
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(res)
                except RuntimeError:
                    pass
        except Exception:
            pass

    async def _session_watchdog(self) -> None:
        """Independent supervisor watchdog enforcing session expiry and resource shutdown."""
        sync_counter = 0
        while True:
            await asyncio.sleep(1.0)
            sync_counter += 1
            now = time.time()
            if self.session_expiry_time and now >= self.session_expiry_time:
                if not self._session_expired:
                    self._session_expired = True
                    print(f"[Watchdog] Session deadline expired ({now:.1f} >= {self.session_expiry_time:.1f}). Triggering auto-pause and resource shutdown.")
                    self.is_paused = True
                    if hasattr(self, "audio_stream"):
                        self.audio_stream.playback_paused = True

                    # Terminate remote cloud pod if running
                    if hasattr(self.stt_engine, "stop_runpod_pod"):
                        try:
                            await self.stt_engine.stop_runpod_pod()
                        except Exception as pe:
                            print(f"[Watchdog] Error stopping RunPod pod: {pe}")
                    elif hasattr(self.stt_engine, "stop"):
                        try:
                            await self.stt_engine.stop()
                        except Exception as se:
                            print(f"[Watchdog] Error stopping STT engine: {se}")

                    broadcast_res = self.broadcast({
                        "action": "auto_paused",
                        "reason": f"{int(self.initial_session_window_minutes)}_min_limit"
                    })
                    if asyncio.iscoroutine(broadcast_res):
                        await broadcast_res
                    self._broadcast_timer_update(reason="expired")
            elif sync_counter % 10 == 0 and not self.is_paused:
                # Periodic 10s sync to prevent browser countdown drift
                self._broadcast_timer_update(reason="periodic_sync")

    # --- Backward-compatible helpers & config updates ---

    def _setup_recognition_config(self) -> None:
        if hasattr(self.stt_engine, "setup_recognition_config"):
            self.stt_engine.setup_recognition_config()

    def get_input_devices(self) -> List[Dict[str, Any]]:
        return self.audio_stream.list_devices()

    def update_config(self, config: Dict[str, Any]) -> None:
        print(f"Updating Config: {config}")

        if "paused" in config:
            was_paused = self.is_paused
            self.is_paused = config["paused"]
            self.audio_stream.playback_paused = self.is_paused
            if was_paused and not self.is_paused:
                self.reset_session_timer(reason="unpause")
                if hasattr(self.stt_engine, "intentional_shutdown"):
                    self.stt_engine.intentional_shutdown = False

        if "source_lang" in config and config["source_lang"] != self.source_lang:
            self.source_lang = config["source_lang"]
            self.translator.source_lang = self.source_lang
            if self.pipeline_mode == "cloud":
                self._setup_recognition_config()
            self.restart_required = True

        if "target_lang_1" in config:
            self.target_lang_1 = config["target_lang_1"]

        if "target_lang_2" in config:
            self.target_lang_2 = config["target_lang_2"]

        if "target_lang_3" in config:
            self.target_lang_3 = config["target_lang_3"]

        if "target_lang_4" in config:
            self.target_lang_4 = config["target_lang_4"]

        if "enable_trans_3" in config:
            self.enable_trans_3 = config["enable_trans_3"]

        if "enable_trans_4" in config:
            self.enable_trans_4 = config["enable_trans_4"]

        if "back_trans_source" in config:
            bts = str(config["back_trans_source"]).strip().lower()
            if bts in ("trans1", "trans2", "trans3"):
                self.back_trans_source = bts

        remote_config_keys = (
            "source_lang", "target_lang_1", "target_lang_2",
            "target_lang_3", "target_lang_4", "enable_trans_3", "enable_trans_4",
            "back_trans_source",
        )
        if any(k in config for k in remote_config_keys) and hasattr(self.stt_engine, "config_dirty"):
            self.stt_engine.config_dirty = True

        if "device_index" in config:
            idx = config["device_index"]

            if isinstance(idx, str) and idx.startswith("file_"):
                file_name = idx.replace("file_", "", 1)
                os.environ["DEMO_FILE_PATH"] = file_name
                self.audio_stream.change_device("demo_file")
                self.restart_required = True
            elif idx == "demo_file":
                if self.audio_stream.current_device_index != "demo_file":
                    self.audio_stream.change_device("demo_file")
                    self.restart_required = True
            elif idx == "vban":
                if self.audio_stream.current_device_index != "vban":
                    self.audio_stream.change_device("vban")
                    self.restart_required = True
            elif isinstance(idx, str) and idx.startswith("sd_"):
                if self.audio_stream.current_device_index != idx:
                    self.audio_stream.change_device(idx)
                    self.restart_required = True
            elif idx == "default" or idx is None:
                try:
                    default = self.audio_stream.p.get_default_input_device_info()
                    self.audio_stream.change_device(int(default['index']))
                except Exception:
                    self.audio_stream.change_device(None)
                self.restart_required = True
            else:
                try:
                    self.audio_stream.change_device(int(idx))
                    self.restart_required = True
                except (ValueError, TypeError):
                    self.audio_stream.change_device(idx)
                    self.restart_required = True

    # --- Translation Dispatch ---

    async def translate_text_async(
        self,
        text: str,
        target_lang: str,
        source_lang: Optional[str] = None,
        prev_context: str = "",
    ) -> str:
        """Translate text using configured translation backend."""
        return await self.translator.translate_text_async(
            text, target_lang, source_lang=source_lang, prev_context=prev_context
        )

    async def handle_translation(
        self,
        seg_id: str,
        text: str,
        target_lang: str,
        col_key: str,
        chain_to: Optional[List[tuple]] = None,
        source_override: Optional[str] = None,
        is_interim: bool = False,
        prev_context: str = "",
    ) -> None:
        """Background task to translate text and broadcast to UI."""
        if not text:
            return

        # Cancel prior in-flight translation task only if it was interim OR same segment being finalized
        prev_task = self.active_translation_tasks.get(col_key)
        prev_meta = self.active_translation_meta.get(col_key)
        if prev_task and not prev_task.done():
            should_cancel = False
            if prev_meta is not None:
                prev_seg_id, prev_is_interim = prev_meta
                if prev_is_interim or (prev_seg_id == seg_id and not is_interim):
                    should_cancel = True
            else:
                should_cancel = True
            if should_cancel:
                prev_task.cancel()

        curr_task = asyncio.current_task()
        if curr_task:
            self.active_translation_tasks[col_key] = curr_task
            self.active_translation_meta[col_key] = (seg_id, is_interim)

        try:
            if prev_context:
                translated = await self.translate_text_async(
                    text, target_lang, source_lang=source_override, prev_context=prev_context
                )
            else:
                translated = await self.translate_text_async(text, target_lang, source_lang=source_override)
            msg = {
                "action": "update_translation",
                "id": seg_id,
                "col_key": col_key,
                "text": translated,
            }
            await self.broadcast(msg)

            # Restrict chain_to back-translations to final chunks only
            if chain_to and not is_interim:
                for c_lang, c_key in chain_to:
                    asyncio.create_task(
                        self.handle_translation(
                            seg_id,
                            translated,
                            c_lang,
                            c_key,
                            source_override=target_lang,
                            is_interim=False,
                            prev_context="",
                        )
                    )
        except asyncio.CancelledError:
            pass
        finally:
            if curr_task and self.active_translation_tasks.get(col_key) is curr_task:
                self.active_translation_tasks.pop(col_key, None)
                self.active_translation_meta.pop(col_key, None)

    # --- Run Loop ---

    async def run(self) -> None:
        """Main loop — activates audio stream and executes selected STT engine."""
        self.reset_session_timer(reason="start_streaming")
        if self.pipeline_mode != "runpod" and not isinstance(self.stt_engine, RunPodSTTEngine):
            print("Starting Audio Stream...")
            self.audio_stream.start()
        else:
            print("[Engine] RunPod mode: Audio stream start deferred until WebSocket connection is established.")
        self._watchdog_task = asyncio.create_task(self._session_watchdog())
        try:
            await self.stt_engine.run()
        finally:
            if self._watchdog_task and not self._watchdog_task.done():
                self._watchdog_task.cancel()
                try:
                    await self._watchdog_task
                except asyncio.CancelledError:
                    pass
                self._watchdog_task = None

    async def stop(self) -> None:
        """Stop audio streaming and terminate any external resources (e.g. remote RunPod pod)."""
        if self._watchdog_task and not self._watchdog_task.done():
            self._watchdog_task.cancel()
            try:
                await self._watchdog_task
            except asyncio.CancelledError:
                pass
            self._watchdog_task = None

        self.audio_stream.stop(terminate_pyaudio=True)
        if hasattr(self.stt_engine, "stop"):
            await self.stt_engine.stop()
        elif hasattr(self.stt_engine, "stop_runpod_pod"):
            await self.stt_engine.stop_runpod_pod()

    def get_telemetry_snapshot(self) -> dict:
        """Return a snapshot of current telemetry, engine parameters, and session window."""
        stt = getattr(self, "stt_engine", None)
        pod_id = getattr(stt, "active_pod_id", None)
        stt_latency_ms = getattr(stt, "last_stt_latency_ms", None)
        trans_latency_ms = getattr(stt, "last_trans_latency_ms", None)
        remaining_sec = max(0, int(self.session_expiry_time - time.time())) if getattr(self, "session_expiry_time", 0) else 0
        gpu_name = getattr(stt, "active_gpu_name", None) or os.getenv("RUNPOD_GPU_ID", DEFAULT_RUNPOD_GPU)
        return {
            "type": "telemetry",
            "pod_id": pod_id,
            "gpu_name": gpu_name,
            "stt_latency_ms": stt_latency_ms,
            "trans_latency_ms": trans_latency_ms,
            "pipeline_mode": getattr(self, "pipeline_mode", "local"),
            "source_lang": self.source_lang,
            "target_lang_1": self.target_lang_1,
            "target_lang_2": self.target_lang_2,
            "target_lang_3": self.target_lang_3,
            "target_lang_4": self.target_lang_4,
            "back_trans_source": self.back_trans_source,
            "device_index": getattr(self.audio_stream, "current_device_index", None),
            "remaining_sec": remaining_sec,
            "session_window_minutes": getattr(self, "initial_session_window_minutes", 15),
            "session_expiry_time": getattr(self, "session_expiry_time", 0),
            "session_start_time": getattr(self, "session_start_time", 0),
            "is_paused": self.is_paused,
            "boot_telemetry": getattr(self, "last_boot_telemetry", None),
        }
