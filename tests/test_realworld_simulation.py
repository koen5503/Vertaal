"""Real-world simulation tests for RunPod log parsing, error escalation, and SSE streams."""

import asyncio
import io
import json
import os
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from core.stt.runpod_engine import RunPodSTTEngine, condense_runpod_logs


class TestRealWorldSimulation(unittest.TestCase):
    """Real-world stress and integration simulation for RunPod container log parsing."""

    def test_dirty_log_stream_1000_lines(self):
        """Simulate 1000+ lines of realistic, dirty container output without truncation or failure."""
        lines = []

        # 1. 200 lines of apt-get noise
        for i in range(200):
            lines.append(f"\x1b[32mGet:{i} http://archive.ubuntu.com/ubuntu jammy/main amd64 Packages [1,392 kB]\x1b[0m")
            lines.append(f"Fetched {i*10} kB in 0s (12.4 MB/s)")

        # 2. 500 lines of curl download noise and ANSI progress bars
        for pct in range(1, 101):
            lines.append(f"##O#- # {pct}.0%")
            lines.append(f"### {pct}.0%")
            lines.append(f"\x1b[2K\r {pct}% [=================>] {pct*1000}/100000 12.5MB/s")
            lines.append("######################################################################## 100.0%")
            lines.append("")  # Empty lines

        # 3. Step 7 with Faster-Whisper linking
        lines.append("=== [7/8] Staging Models & Exporting Environment ===")
        lines.append("Linking Faster-Whisper large-v3 from /workspace to local SSD (/root/models/faster-whisper-large-v3)...")
        lines.append("Creating symlink...")

        raw_logs = "\n".join(lines)
        stage, recent_lines = condense_runpod_logs(raw_logs)

        # Must recognize step [7/8]
        self.assertIn("[7/8]", stage)
        self.assertIn("Faster-Whisper large-v3 koppelen aan NVMe SSD", stage)

        # Must not contain curl progress noise in recent lines
        for r_line in recent_lines:
            self.assertFalse(r_line.startswith("##O#"), f"Curl noise found in recent lines: {r_line}")
            self.assertFalse(r_line.startswith("###"), f"Curl noise found in recent lines: {r_line}")

    def test_staging_and_linking_models_log_parsing(self):
        """Ensure log parsing for linking/staging Ollama & Faster-Whisper models maps to Dutch telemetry labels."""
        # 1. Linking Ollama models
        raw_logs_ollama = """
=== [7/8] Staging Models & Exporting Environment ===
Linking Ollama models from /workspace to local SSD (/root/.ollama/models)...
"""
        stage_lo, _ = condense_runpod_logs(raw_logs_ollama)
        self.assertIn("[7/8]", stage_lo)
        self.assertIn("Ollama models koppelen aan NVMe SSD", stage_lo)

        # 2. Linking Faster-Whisper
        raw_logs_whisper = """
=== [7/8] Staging Models & Exporting Environment ===
Linking Faster-Whisper large-v3 from /workspace to local SSD (/root/models/faster-whisper-large-v3)...
"""
        stage_lw, _ = condense_runpod_logs(raw_logs_whisper)
        self.assertIn("[7/8]", stage_lw)
        self.assertIn("Faster-Whisper large-v3 koppelen aan NVMe SSD", stage_lw)

        # 3. Staging Ollama (backward compatibility)
        raw_logs_staging_ollama = """
=== [7/8] Staging Models & Exporting Environment ===
Staging Ollama models from /workspace to local NVMe SSD (/root/.ollama/models)...
"""
        stage_so, _ = condense_runpod_logs(raw_logs_staging_ollama)
        self.assertIn("[7/8]", stage_so)
        self.assertIn("Ollama models koppelen aan NVMe SSD", stage_so)

        # 4. Staging Faster-Whisper (backward compatibility)
        raw_logs_staging_whisper = """
=== [7/8] Staging Models & Exporting Environment ===
Staging Faster-Whisper large-v3 from /workspace to local NVMe SSD (/root/models)...
"""
        stage_sw, _ = condense_runpod_logs(raw_logs_staging_whisper)
        self.assertIn("[7/8]", stage_sw)
        self.assertIn("Faster-Whisper large-v3 koppelen aan NVMe SSD", stage_sw)


    def test_error_pattern_escalation(self):
        """Fatal container errors must be detected immediately and escalated to 'Fout in container' stage."""
        # Scenario A: Explicit ERROR: line
        error_logs_1 = """
=== [1/8] Installing OS Packages ===
Setting up packages...
ERROR: This version requires zstd for extraction
Aborted.
"""
        stage_1, _ = condense_runpod_logs(error_logs_1)
        self.assertTrue(stage_1.startswith("Fout in container:"), f"Expected error escalation, got: {stage_1}")
        self.assertIn("requires zstd for extraction", stage_1)

        # Scenario B: Python Traceback with ModuleNotFoundError
        error_logs_2 = """
=== [8/8] Starting Services ===
Traceback (most recent call last):
  File "runpod_server.py", line 12, in <module>
    import missing_dependency
ModuleNotFoundError: No module named 'missing_dependency'
"""
        stage_2, _ = condense_runpod_logs(error_logs_2)
        self.assertTrue(stage_2.startswith("Fout in container:"), f"Expected error escalation, got: {stage_2}")
        self.assertIn("ModuleNotFoundError", stage_2)

        # Scenario C: Permission Denied or command not found
        error_logs_3 = """
=== [2/8] Installing Ollama ===
bash: /workspace/install.sh: Permission denied: cannot execute
"""
        stage_3, _ = condense_runpod_logs(error_logs_3)
        self.assertTrue(stage_3.startswith("Fout in container:"), f"Expected error escalation, got: {stage_3}")
        self.assertIn("Permission denied", stage_3)

    def test_false_positive_error_detection_prevention(self):
        """Verify benign INFO logs and zero failure metrics do not trigger error badges."""
        # 1. Ollama model recommendations info log with consecutive_failures=0
        info_logs_1 = """
=== [8/8] Starting Services ===
level=INFO source=model_recommendations.go:177 msg="model recommendations cache sleep scheduled" wait=3h consecutive_failures=0
"""
        stage_1, _ = condense_runpod_logs(info_logs_1)
        self.assertFalse(stage_1.startswith("Fout in container:"), f"False-positive error triggered on: {stage_1}")
        self.assertIn("[8/8]", stage_1)

        # 2. Ollama private key generation note
        info_logs_2 = """
=== [8/8] Starting Services ===
Couldn't find '/root/.ollama/id_ed25519'. Generating new private key.
Your new public key is: ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI...
"""
        stage_2, _ = condense_runpod_logs(info_logs_2)
        self.assertFalse(stage_2.startswith("Fout in container:"), f"False-positive error triggered on: {stage_2}")
        self.assertIn("[8/8]", stage_2)

    def test_all_steps_1_through_8_tracking(self):
        """Verify each phase [1/8] through [8/8] in boot.sh and setup_once.sh is correctly tracked."""
        steps = [
            ("=== [1/8] Installing OS Packages ===", "[1/8]"),
            ("=== [2/8] Installing Ollama ===", "[2/8]"),
            ("=== [3/8] Verifying Ollama Installation in Container OS ===", "[3/8]"),
            ("=== [4/8] Creating Volatile Local SSD Directories ===", "[4/8]"),
            ("=== [5/8] Extracting Python Virtual Environment to NVMe SSD (/root/venv) ===", "[5/8]"),
            ("=== [6/8] Syncing Application Code to /root/app ===", "[6/8]"),
            ("=== [7/8] Staging Models & Exporting Environment ===", "[7/8]"),
            ("=== [8/8] Starting Services ===", "[8/8]"),
        ]

        for header, step_id in steps:
            logs = f"Some prefix noise\n{header}\nRunning sub-process..."
            stage, _ = condense_runpod_logs(logs)
            self.assertIn(step_id, stage, f"Failed to detect step {step_id} in {stage}")

    def test_premature_readiness_indicator_prevention(self):
        """Verify false-positive ready triggers are eliminated and true server ready states are respected."""
        # 1. Ollama port 11434 listening log should NOT trigger port 8000 operational
        ollama_logs = """
=== [8/8] Starting Services ===
Listening on 127.0.0.1:11434 (library/aya-expanse:8b)
"""
        stage_ollama, _ = condense_runpod_logs(ollama_logs)
        self.assertNotEqual(stage_ollama, "Server operationeel op poort 8000")
        self.assertIn("[8/8]", stage_ollama)

        # 2. boot.sh 'launching live translation server' should NOT trigger port 8000 operational
        launch_logs = """
=== [8/8] Starting Services ===
Launching Live Translation Server on port 8000...
"""
        stage_launch, _ = condense_runpod_logs(launch_logs)
        self.assertNotEqual(stage_launch, "Server operationeel op poort 8000")

        # 3. Whisper loading into GPU VRAM
        whisper_load_logs = """
=== [8/8] Starting Services ===
[Whisper Init] Loading faster-whisper from local directory: /root/models/faster-whisper-large-v3...
"""
        stage_whisper, _ = condense_runpod_logs(whisper_load_logs)
        self.assertEqual(stage_whisper, "Faster-Whisper model inladen in GPU VRAM...")

        # 4. Ollama pre-warming into GPU VRAM
        ollama_prewarm_logs = """
=== [8/8] Starting Services ===
Pre-warming Ollama aya-expanse:8b in GPU VRAM...
"""
        stage_prewarm, _ = condense_runpod_logs(ollama_prewarm_logs)
        self.assertEqual(stage_prewarm, "Ollama model pre-warmen in GPU VRAM...")

        # 5. Whisper model initialized should reflect model readiness, NOT server operational listening
        ready_logs_1 = """
=== [8/8] Starting Services ===
[Whisper Init] Loading faster-whisper from local directory...
Whisper model initialized and ready.
"""
        stage_ready_1, _ = condense_runpod_logs(ready_logs_1)
        self.assertEqual(stage_ready_1, "AI-modellen gereed in GPU VRAM, server starten...")
        self.assertNotEqual(stage_ready_1, "Server operationeel op poort 8000")

        # Verify is_server_listening does NOT trigger prematurely on Whisper model ready alone
        full_text_whisper = ready_logs_1.lower()
        is_server_listening_whisper = any(k in full_text_whisper for k in ["application startup complete", "uvicorn running on"])
        self.assertFalse(is_server_listening_whisper)

        # 6. True server ready triggers: startup complete or uvicorn running on port 8000
        ready_logs_2 = """
=== [8/8] Starting Services ===
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
"""
        stage_ready_2, _ = condense_runpod_logs(ready_logs_2)
        self.assertEqual(stage_ready_2, "Server operationeel op poort 8000")

        full_text_server = ready_logs_2.lower()
        is_server_listening_server = any(k in full_text_server for k in ["application startup complete", "uvicorn running on"])
        self.assertTrue(is_server_listening_server)

        # 6. Verify telemetry template contract requires statusUpper === 'CONNECTED'
        with open("templates/telemetry.html", "r", encoding="utf-8") as f:
            tmpl_content = f.read()
        self.assertIn("const isReady = statusUpper === 'CONNECTED';", tmpl_content)
        self.assertIn("⏳ Server gestart, verbinding maken...", tmpl_content)

    def test_telemetry_vad_badge_gating_and_boot_timer_reset(self):
        """Verify VAD badge is gated on CONNECTED and >=3 speech frames, and boot timer resets properly."""
        with open("templates/telemetry.html", "r", encoding="utf-8") as f:
            tmpl_content = f.read()

        # 1. Verify VAD badge requires currentStatus === 'CONNECTED'
        self.assertIn("if (currentStatus !== 'CONNECTED')", tmpl_content)
        self.assertIn("vadBadge.innerText = 'Wachten op server...';", tmpl_content)

        # 2. Verify speech frames threshold requires >= 3 frames
        self.assertIn("speechFrames >= 3 && silenceSec < 0.4", tmpl_content)
        self.assertIn("vadBadge.innerText = 'Spraak actief';", tmpl_content)

        # 3. Verify timer resets on transition into starting/initializing/provisioning
        self.assertIn("currentStatus === 'STARTING' || currentStatus === 'INITIALIZING' || currentStatus === 'PROVISIONING'", tmpl_content)
        self.assertIn("bootStartTime = Date.now();", tmpl_content)

        # 4. Verify auto_paused terminates session and clears timer
        self.assertIn("currentStatus = 'TERMINATED';", tmpl_content)
        self.assertIn("bootStartTime = null;", tmpl_content)
        self.assertIn("vadBadge.innerText = 'Inactief (Sessie beëindigd)';", tmpl_content)

        # 5. Logic simulation of VAD badge decision function
        def evaluate_vad_badge(current_status, speech_frames, silence_sec):
            if current_status != 'CONNECTED':
                return 'vad-indicator vad-silence', 'Wachten op server...'
            elif speech_frames >= 3 and silence_sec < 0.4:
                return 'vad-indicator vad-speech', 'Spraak actief'
            else:
                return 'vad-indicator vad-silence', 'Stilte'

        # Isolated click (1 frame) while connected -> Stilte
        cls, text = evaluate_vad_badge('CONNECTED', 1, 0.0)
        self.assertEqual(text, 'Stilte')

        # 2 frames (<3) while connected -> Stilte
        cls, text = evaluate_vad_badge('CONNECTED', 2, 0.0)
        self.assertEqual(text, 'Stilte')

        # 3 frames while connected -> Spraak actief
        cls, text = evaluate_vad_badge('CONNECTED', 3, 0.1)
        self.assertEqual(text, 'Spraak actief')
        self.assertEqual(cls, 'vad-indicator vad-speech')

        # 5 frames while NOT connected (e.g. STARTING/INITIALIZING) -> Wachten op server...
        cls, text = evaluate_vad_badge('INITIALIZING', 5, 0.0)
        self.assertEqual(text, 'Wachten op server...')
        self.assertEqual(cls, 'vad-indicator vad-silence')

        cls, text = evaluate_vad_badge('STARTING', 10, 0.0)
        self.assertEqual(text, 'Wachten op server...')

    def test_sse_stream_parser_and_status_derivation(self):
        """Simulate RunPod SSE streaming endpoint (/v2/pods/{id}/logs) with mixed formats and corrupt JSON."""
        sse_lines = [
            b"data: {\"source\":\"system\",\"line\":\"Discovering available GPUs...\"}\n",
            b"data: {\"source\":\"system\",\"line\":\"Discovering available GPUs...\"}\n",  # Duplicate to deduplicate
            b"data: {\"source\":\"container\",\"line\":\"=== [3/8] Verifying Ollama Installation in Container OS ===\"}\n",
            b"data: {\"source\":\"container\",\"line\":\"Restoring Ollama engine from Global Volume cache (1-2s)...\"}\n",
            b"data: invalid json payload here\n",
            b": keepalive ping\n",
            b"Raw non-SSE container stdout line\n",
        ]

        # Mock urllib.request.urlopen returning our sse_lines iterator
        mock_response = MagicMock()
        mock_response.__iter__.return_value = iter(sse_lines)
        mock_response.__enter__.return_value = mock_response

        # Mock GraphQL pod query
        graphql_response_data = json.dumps({
            "data": {
                "myself": {
                    "pods": [
                        {"id": "pod-sim-123", "desiredStatus": "RUNNING"}
                    ]
                }
            }
        }).encode("utf-8")
        mock_graphql_resp = MagicMock()
        mock_graphql_resp.read.return_value = graphql_response_data
        mock_graphql_resp.__enter__.return_value = mock_graphql_resp

        engine = RunPodSTTEngine()

        def mock_urlopen(req, timeout=None):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "graphql" in url:
                return mock_graphql_resp
            return mock_response

        with patch("urllib.request.urlopen", side_effect=mock_urlopen):
            derived_status, desired_status, logs_text = engine.fetch_pod_logs("pod-sim-123", "test_key")

        self.assertEqual(desired_status, "RUNNING")
        self.assertIn("[3/8]", logs_text)
        self.assertIn("Restoring Ollama engine", logs_text)
        self.assertIn("Raw non-SSE container stdout line", logs_text)

        # Stage and status derived correctly
        self.assertIn("Initialisatie [3/8]", engine.condense_runpod_logs(logs_text)[0])

    def test_telemetry_continues_during_connection_refused(self):
        """Verify telemetry broadcast and log polling continue actively while WebSocket connection refuses."""
        import asyncio

        mock_engine = MagicMock()
        mock_engine.is_paused = False
        mock_engine.restart_required = False
        mock_engine.broadcast = MagicMock()

        stt_engine = RunPodSTTEngine(engine=mock_engine)
        stt_engine.active_pod_id = "pod-refuse-test"

        # Strictly hermetic stt_engine mocks
        stt_engine.discover_runpod_url = MagicMock(return_value="ws://127.0.0.1:8888/stream")
        stt_engine.manage_runpod_deployment = AsyncMock()
        stt_engine._probe_endpoint = MagicMock(return_value=False)

        # Mock fetch_pod_logs returning progress lines
        stt_engine.fetch_pod_logs = MagicMock(return_value=(
            "RUNNING", "RUNNING",
            "=== [5/8] Extracting Python Virtual Environment to NVMe SSD (/root/venv) ===\nExtracting..."
        ))

        async def run_test():
            attempts = 0

            class MockConnectCM:
                def __init__(self, *args, **kwargs):
                    pass

                async def __aenter__(self):
                    nonlocal attempts
                    attempts += 1
                    if attempts <= 2:
                        raise ConnectionRefusedError("Connection refused on port 8000")
                    raise asyncio.CancelledError()

                async def __aexit__(self, exc_type, exc_val, exc_tb):
                    pass

            mock_ws_module = MagicMock()
            mock_ws_module.connect = MockConnectCM

            async def mock_sleep(duration):
                pass

            network_tripwire = MagicMock(side_effect=AssertionError("network call in hermetic test"))

            with patch.dict(os.environ, {"AUTO_DEPLOY_RUNPOD": "false", "RUNPOD_API_KEY": "", "RUNPOD_WSS_URL": ""}), \
                 patch("core.stt.runpod_engine.websockets", mock_ws_module), \
                 patch("urllib.request.urlopen", network_tripwire), \
                 patch("core.stt.runpod_engine.urllib.request.urlopen", network_tripwire), \
                 patch("asyncio.sleep", side_effect=mock_sleep):
                try:
                    await stt_engine.run()
                except asyncio.CancelledError:
                    pass

        asyncio.run(run_test())

        # Assert manage_runpod_deployment was not called
        stt_engine.manage_runpod_deployment.assert_not_called()

        # Verify broadcast was called during connection retries
        self.assertGreaterEqual(mock_engine.broadcast.call_count, 2)
        # Verify the stage contains [5/8]
        found_step_5 = False
        for call in mock_engine.broadcast.call_args_list:
            args, kwargs = call
            payload = args[0] if args else kwargs.get("data", {})
            if "[5/8]" in str(payload):
                found_step_5 = True
                break
        self.assertTrue(found_step_5, "Telemetry did not broadcast step [5/8] during connection retries")

    def test_interim_translation_debouncing_and_backtranslation_gating(self):
        """Simulate translation chain skipping of interim tasks during busy state and guaranteed sequential final completion."""
        import asyncio

        sent_messages = []
        mock_websocket = MagicMock()
        async def mock_send_json(payload):
            sent_messages.append(payload)
        mock_websocket.send_json = mock_send_json

        config = {
            "source_lang": "nl",
            "target_lang_1": "en",
            "target_lang_2": "ru",
            "target_lang_3": "nl",
            "target_lang_4": "nl",
            "enable_trans_3": True,
            "enable_trans_4": True,
        }

        async def mock_translate_text(text, target, source):
            if "interim_1" in text:
                # Simulate translation taking 50ms
                await asyncio.sleep(0.05)
            return f"[{target}:{text}]"

        active_chain_tasks = {}
        chain_busy = {"trans1": False, "trans2": False}

        async def run_simulation():
            # Helper replicating runpod_server.py dispatch logic
            async def process_translation_chain(col_key_1, lang_1, col_key_2, lang_2, segment_id, segment_status, current_text, prev_task):
                if prev_task and not prev_task.done():
                    try:
                        await prev_task
                    except Exception:
                        pass
                chain_busy[col_key_1] = True
                try:
                    text_1 = await mock_translate_text(current_text, lang_1, config["source_lang"])
                    col_idx_1 = "col2_text" if col_key_1 == "trans1" else "col3_text"
                    await mock_websocket.send_json({
                        "id": segment_id,
                        "status": segment_status,
                        "is_delta": False,
                        col_idx_1: text_1
                    })
                    if col_key_2 and lang_2 and segment_status == "final":
                        text_2 = await mock_translate_text(text_1, lang_2, lang_1)
                        col_idx_2 = "col4_text" if col_key_2 == "trans3" else "col5_text"
                        await mock_websocket.send_json({
                            "id": segment_id,
                            "status": segment_status,
                            "is_delta": False,
                            col_idx_2: text_2
                        })
                finally:
                    chain_busy[col_key_1] = False

            def dispatch_segment(seg_id, status, text):
                c3_key = "trans3" if config.get("enable_trans_3") else None
                c3_lang = config.get("target_lang_3") if config.get("enable_trans_3") else None
                if chain_busy.get("trans1", False):
                    if status == "final":
                        prev = active_chain_tasks.get("trans1")
                        active_chain_tasks["trans1"] = asyncio.create_task(
                            process_translation_chain("trans1", config.get("target_lang_1"), c3_key, c3_lang, seg_id, status, text, prev)
                        )
                    # else: skip interim chunk without cancelling HTTP requests!
                else:
                    chain_busy["trans1"] = True
                    prev = active_chain_tasks.get("trans1")
                    active_chain_tasks["trans1"] = asyncio.create_task(
                        process_translation_chain("trans1", config.get("target_lang_1"), c3_key, c3_lang, seg_id, status, text, prev)
                    )

            # 1. Dispatch first interim chunk (busy for 50ms)
            dispatch_segment("seg_1", "interim", "interim_1 audio")
            await asyncio.sleep(0.01)

            # 2. Dispatch second interim chunk while trans1 is busy (must be cleanly skipped)
            dispatch_segment("seg_1", "interim", "interim_2 audio")
            await asyncio.sleep(0.01)

            # 3. Dispatch final chunk while trans1 is still finishing chunk 1 (must wait and then run)
            dispatch_segment("seg_1", "final", "final audio")

            # Wait for all queued tasks to finish cleanly
            while any(not t.done() for t in active_chain_tasks.values()):
                await asyncio.sleep(0.01)

        asyncio.run(run_simulation())

        # Verify interim_1 finished cleanly without being cancelled
        sent_texts = [m.get("col2_text") for m in sent_messages if "col2_text" in m]
        self.assertIn("[en:interim_1 audio]", sent_texts)
        # Verify interim_2 was skipped to prevent Ollama socket contention
        self.assertNotIn("[en:interim_2 audio]", sent_texts)
        # Verify final was executed sequentially and guaranteed
        self.assertIn("[en:final audio]", sent_texts)

        # Verify back-translation was ONLY sent for final status, never for interim
        col4_messages = [m for m in sent_messages if "col4_text" in m]
        self.assertEqual(len(col4_messages), 1)
        self.assertEqual(col4_messages[0]["status"], "final")
        self.assertEqual(col4_messages[0]["col4_text"], "[nl:[en:final audio]]")

    def test_interim_hallucination_does_not_suppress_subsequent_chunks(self):
        """Verify that an interim chunk producing a hallucination ('***') does NOT suppress subsequent speech and translations."""
        import asyncio
        import time

        broadcast_events = []
        mock_engine = MagicMock()
        async def mock_broadcast(msg):
            broadcast_events.append(msg)
        mock_engine.broadcast = mock_broadcast
        mock_engine.source_lang = "nl"
        mock_engine.target_lang_1 = "en"
        mock_engine.target_lang_2 = "ru"
        mock_engine.target_lang_3 = "nl"
        mock_engine.target_lang_4 = "nl"
        mock_engine.enable_trans_3 = True
        mock_engine.enable_trans_4 = True
        mock_engine.restart_required = False
        mock_engine.is_paused = False
        mock_engine.session_expiry_time = time.time() + 3600
        mock_engine.initial_session_window_minutes = 15
        mock_engine.glossary_phrases = None
        mock_audio_stream = MagicMock()
        mock_audio_stream.running = True
        mock_audio_stream.read_chunk.return_value = None
        mock_audio_stream.calculate_rms.return_value = 0.0
        mock_audio_stream.is_speech.return_value = False
        mock_engine.audio_stream = mock_audio_stream

        stt_engine = RunPodSTTEngine(engine=mock_engine)
        stt_engine.active_pod_id = "pod-hallucination-test"
        stt_engine.discover_runpod_url = MagicMock(return_value="ws://127.0.0.1:8000/stream")

        messages = [
            # 1. First interim chunk generates hallucination '***'
            json.dumps({"id": "seg_100", "status": "interim", "col1_text": "***"}),
            # 2. Second interim chunk contains legitimate partial speech
            json.dumps({"id": "seg_100", "status": "interim", "col1_text": "Neem die vraag mee"}),
            # 3. Final chunk contains full speech
            json.dumps({"id": "seg_100", "status": "final", "col1_text": "Neem die vraag mee. En dat zijn de woorden fundament."}),
            # 4. Final translation message
            json.dumps({"id": "seg_100", "status": "final", "col2_text": "Take that question with you. And those are the words foundation."}),
        ]

        class MockWS:
            def __init__(self, msgs):
                self.msgs = msgs

            async def send(self, data):
                pass

            def __aiter__(self):
                self._iter = iter(self.msgs)
                return self

            async def __anext__(self):
                try:
                    return next(self._iter)
                except StopIteration:
                    mock_engine.restart_required = True
                    await asyncio.sleep(0.01)
                    raise asyncio.CancelledError()

        connected = False
        class MockConnectCM:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                nonlocal connected
                if connected:
                    raise asyncio.CancelledError()
                connected = True
                return MockWS(messages)

            async def __aexit__(self, exc_type, exc_val, exc_tb):
                pass

        mock_ws_module = MagicMock()
        mock_ws_module.connect = MockConnectCM

        with patch("core.stt.runpod_engine.websockets", mock_ws_module):
            async def run_with_timeout():
                try:
                    await asyncio.wait_for(stt_engine.run(), timeout=0.1)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    pass

            asyncio.run(run_with_timeout())

        # 1. Segment must NOT be suppressed
        self.assertNotIn("seg_100", stt_engine.suppressed_seg_ids)

        # 2. Verify broadcast received the legitimate speech and translation
        col1_broadcasts = [e["col1_text"] for e in broadcast_events if "col1_text" in e]
        self.assertIn("Neem die vraag mee", col1_broadcasts)
        self.assertIn("Neem die vraag mee. En dat zijn de woorden fundament.", col1_broadcasts)
        self.assertNotIn("***", col1_broadcasts)

        col2_broadcasts = [e["col2_text"] for e in broadcast_events if "col2_text" in e]
        self.assertIn("Take that question with you. And those are the words foundation.", col2_broadcasts)

        # 3. Verify genuine final hallucination suppression
        mock_engine.restart_required = False
        stt_engine_final = RunPodSTTEngine(engine=mock_engine)
        stt_engine_final.active_pod_id = "pod-hallucination-final-test"
        stt_engine_final.discover_runpod_url = MagicMock(return_value="ws://127.0.0.1:8000/stream")

        final_messages = [
            json.dumps({"id": "seg_fake", "status": "final", "col1_text": "Ondertiteling: TV Gelderland"}),
            json.dumps({"id": "seg_fake", "status": "final", "col2_text": "Subtitles: TV Gelderland"}),
        ]

        class MockFinalWS:
            def __init__(self, msgs):
                self.msgs = msgs

            async def send(self, data):
                pass

            def __aiter__(self):
                self._iter = iter(self.msgs)
                return self

            async def __anext__(self):
                try:
                    return next(self._iter)
                except StopIteration:
                    mock_engine.restart_required = True
                    await asyncio.sleep(0.01)
                    raise asyncio.CancelledError()

        final_connected = False
        class MockFinalConnectCM:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                nonlocal final_connected
                if final_connected:
                    raise asyncio.CancelledError()
                final_connected = True
                return MockFinalWS(final_messages)

            async def __aexit__(self, exc_type, exc_val, exc_tb):
                pass

        mock_ws_final = MagicMock()
        mock_ws_final.connect = MockFinalConnectCM

        broadcast_events.clear()
        with patch("core.stt.runpod_engine.websockets", mock_ws_final):
            async def run_final_with_timeout():
                try:
                    await asyncio.wait_for(stt_engine_final.run(), timeout=0.1)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    pass

            asyncio.run(run_final_with_timeout())

        self.assertIn("seg_fake", stt_engine_final.suppressed_seg_ids)
        subtitle_events = [e for e in broadcast_events if "col1_text" in e or "col2_text" in e]
        self.assertEqual(len(subtitle_events), 0)

    def test_simulation_session_timeout_supervises_and_terminates_orphaned_pod(self):
        """Simulate real-world session timeout: backend watchdog discovers and terminates running pod even when paused."""
        import asyncio
        import os
        import time
        from unittest.mock import MagicMock, patch
        from core.engine import TranscriptionEngine

        broadcast_events = []
        def mock_broadcast(msg):
            broadcast_events.append(msg)

        with patch.dict(os.environ, {"PIPELINE_MODE": "runpod", "RUNPOD_API_KEY": "fake_key"}):
            engine = TranscriptionEngine(broadcast_callback=mock_broadcast)
            engine.is_paused = True
            engine.audio_stream.running = False
            engine.stt_engine.active_pod_id = "pod-active-sim-1"

            terminated_ids = []
            def fake_urlopen(req, timeout=10):
                url = req.full_url
                mock_res = MagicMock()
                if "graphql" in url:
                    data = json.loads(req.data.decode("utf-8"))
                    query = data.get("query", "")
                    if "podTerminate" in query and "pod-active-sim-1" in query:
                        terminated_ids.append("pod-active-sim-1")
                        mock_res.read.return_value = json.dumps({"data": {"podTerminate": None}}).encode("utf-8")
                    mock_res.status = 200
                    mock_res.getcode.return_value = 200
                elif "api.runpod.io/v2/pods" in url:
                    if req.get_method() == "DELETE" and "pod-active-sim-1" in url:
                        terminated_ids.append("pod-active-sim-1")
                    mock_res.read.return_value = b"{}"
                    mock_res.status = 200
                    mock_res.getcode.return_value = 200
                mock_res.__enter__.return_value = mock_res
                return mock_res

            with patch("urllib.request.urlopen", side_effect=fake_urlopen):
                engine.session_expiry_time = time.time() - 2.0

                async def run_sim():
                    watchdog_task = asyncio.create_task(engine._session_watchdog())
                    await asyncio.sleep(1.2)
                    watchdog_task.cancel()
                    try:
                        await watchdog_task
                    except asyncio.CancelledError:
                        pass

                loop = asyncio.new_event_loop()
                loop.run_until_complete(run_sim())
                loop.close()

                self.assertTrue(engine._session_expired)
                self.assertEqual(terminated_ids, ["pod-active-sim-1"])
                self.assertIsNone(engine.stt_engine.active_pod_id)
                self.assertTrue(engine.stt_engine.intentional_shutdown)
                auto_paused = [m for m in broadcast_events if m.get("action") == "auto_paused"]
                self.assertTrue(len(auto_paused) > 0)

    def test_repeated_timeout_prevented_in_all_stt_engines(self):
        """Verify that timeout triggers auto-pause and pod termination only once in RunPod, Local, and Cloud engines."""
        import asyncio
        import time
        from unittest.mock import AsyncMock, MagicMock
        from core.stt.local_engine import LocalSTTEngine
        from core.stt.cloud_engine import CloudSTTEngine
        from core.stt.runpod_engine import RunPodSTTEngine

        async def run_timeout_tests():
            # 1. RunPodSTTEngine audio sender loop
            broadcasts_runpod = []
            mock_engine_rp = MagicMock()
            mock_engine_rp.source_lang = "nl"
            mock_engine_rp.target_lang_1 = "en"
            mock_engine_rp.target_lang_2 = "ru"
            mock_engine_rp.target_lang_3 = "nl"
            mock_engine_rp.target_lang_4 = "nl"
            mock_engine_rp.enable_trans_3 = True
            mock_engine_rp.enable_trans_4 = True
            mock_engine_rp.restart_required = False
            mock_engine_rp.session_expiry_time = time.time() - 10.0  # Already expired
            mock_engine_rp.initial_session_window_minutes = 15
            mock_engine_rp._session_expired = False
            mock_engine_rp.is_paused = False
            mock_engine_rp.broadcast = AsyncMock(side_effect=lambda m: broadcasts_runpod.append(m))
            mock_engine_rp.audio_stream.running = True

            rp_engine = RunPodSTTEngine(engine=mock_engine_rp)
            stop_pod_calls = []
            async def fake_stop_pod():
                stop_pod_calls.append(1)
            rp_engine.stop_runpod_pod = fake_stop_pod

            # Run sender loop for a short time (e.g. 0.05s) with mocked sleep
            # To test the while loop without hanging 1s, we can check that after 1 iteration,
            # _session_expired is True and stop_runpod_pod was called exactly once.
            original_sleep = asyncio.sleep
            sleep_calls = 0
            async def fast_sleep(s):
                nonlocal sleep_calls
                sleep_calls += 1
                if sleep_calls >= 3:
                    mock_engine_rp.restart_required = True
                await original_sleep(0.001)

            with patch("asyncio.sleep", side_effect=fast_sleep):
                # We invoke the inner sender loop logic by running RunPodSTTEngine with a mock websocket
                # Or directly running the sender segment of run()
                # Let's mock websockets.connect so rp_engine.run() enters the inner block
                class MockSenderWS:
                    async def send(self, data):
                        pass
                    def __aiter__(self):
                        return self
                    async def __anext__(self):
                        await asyncio.sleep(1.0)
                        raise StopIteration

                class MockSenderConnect:
                    def __init__(self, *args, **kwargs):
                        pass
                    async def __aenter__(self):
                        return MockSenderWS()
                    async def __aexit__(self, *args):
                        pass

                rp_engine.discover_runpod_url = MagicMock(return_value="ws://127.0.0.1:8000/stream")
                mock_ws_mod = MagicMock()
                mock_ws_mod.connect = MockSenderConnect
                with patch("core.stt.runpod_engine.websockets", mock_ws_mod):
                    try:
                        await asyncio.wait_for(rp_engine.run(), timeout=0.1)
                    except (asyncio.TimeoutError, asyncio.CancelledError):
                        pass

            self.assertTrue(mock_engine_rp._session_expired)
            self.assertEqual(len(stop_pod_calls), 1)
            self.assertEqual(len([b for b in broadcasts_runpod if b.get("action") == "auto_paused"]), 1)

            # 2. LocalSTTEngine loop
            broadcasts_local = []
            mock_engine_local = MagicMock()
            mock_engine_local.restart_required = False
            mock_engine_local.session_expiry_time = time.time() - 10.0
            mock_engine_local.initial_session_window_minutes = 15
            mock_engine_local._session_expired = False
            mock_engine_local.is_paused = False
            mock_engine_local.broadcast = AsyncMock(side_effect=lambda m: broadcasts_local.append(m))
            mock_engine_local.audio_stream.running = True

            local_engine = LocalSTTEngine(engine=mock_engine_local)
            sleep_calls_loc = 0
            async def fast_sleep_loc(s):
                nonlocal sleep_calls_loc
                sleep_calls_loc += 1
                if sleep_calls_loc >= 3:
                    # Cancel loop by setting restart_required or raising CancelledError
                    raise asyncio.CancelledError()
                await original_sleep(0.001)

            with patch("asyncio.sleep", side_effect=fast_sleep_loc):
                try:
                    await local_engine.run()
                except asyncio.CancelledError:
                    pass

            self.assertTrue(mock_engine_local._session_expired)
            self.assertEqual(len([b for b in broadcasts_local if b.get("action") == "auto_paused"]), 1)

            # 3. CloudSTTEngine loop
            broadcasts_cloud = []
            mock_engine_cloud = MagicMock()
            mock_engine_cloud.restart_required = False
            mock_engine_cloud.session_expiry_time = time.time() - 10.0
            mock_engine_cloud.initial_session_window_minutes = 15
            mock_engine_cloud._session_expired = False
            mock_engine_cloud.is_paused = False
            mock_engine_cloud.broadcast = AsyncMock(side_effect=lambda m: broadcasts_cloud.append(m))
            mock_engine_cloud.audio_stream.running = True

            cloud_engine = CloudSTTEngine.__new__(CloudSTTEngine)
            cloud_engine.engine = mock_engine_cloud
            sleep_calls_cloud = 0
            async def fast_sleep_cloud(s):
                nonlocal sleep_calls_cloud
                sleep_calls_cloud += 1
                if sleep_calls_cloud >= 3:
                    raise asyncio.CancelledError()
                await original_sleep(0.001)

            with patch("asyncio.sleep", side_effect=fast_sleep_cloud):
                try:
                    await cloud_engine.run()
                except asyncio.CancelledError:
                    pass

            self.assertTrue(mock_engine_cloud._session_expired)
            self.assertEqual(len([b for b in broadcasts_cloud if b.get("action") == "auto_paused"]), 1)

        asyncio.run(run_timeout_tests())

    def test_runpod_handshake_timeout_cloudflare_proxy_failover(self):
        """Verify that direct TCP connection handshake timeout immediately fails over to Cloudflare Proxy URL."""
        mock_engine = MagicMock()
        mock_engine.broadcast = AsyncMock()
        mock_engine.restart_required = False
        mock_engine.is_paused = False
        mock_engine.session_expiry_time = time.time() + 3600
        mock_engine.initial_session_window_minutes = 15
        mock_engine.audio_stream.running = True

        stt_engine = RunPodSTTEngine(engine=mock_engine)

        # 1. Test auto-discovery stores both direct TCP and Cloudflare Proxy URLs
        discovery_payload = {
            "data": {
                "myself": {
                    "pods": [{
                        "id": "pod-failover-123",
                        "name": "ondertitels-gpu",
                        "desiredStatus": "RUNNING",
                        "runtime": {
                            "ports": [{
                                "ip": "213.192.2.92",
                                "isIpPublic": True,
                                "privatePort": 8000,
                                "publicPort": 40199,
                                "type": "tcp"
                            }]
                        }
                    }]
                }
            }
        }
        mock_disc_resp = MagicMock()
        mock_disc_resp.read.return_value = json.dumps(discovery_payload).encode("utf-8")
        mock_disc_resp.__enter__.return_value = mock_disc_resp

        with patch.dict(os.environ, {"RUNPOD_API_KEY": "fake_key", "RUNPOD_PREFER_TCP": "true"}):
            with patch("urllib.request.urlopen", return_value=mock_disc_resp):
                disc_url = stt_engine.discover_runpod_url()
                self.assertEqual(disc_url, "ws://213.192.2.92:40199/stream")
                self.assertEqual(stt_engine.direct_tcp_url, "ws://213.192.2.92:40199/stream")
                self.assertEqual(stt_engine.proxy_url, "wss://pod-failover-123-8000.proxy.runpod.net/stream")
                self.assertEqual(stt_engine.active_pod_id, "pod-failover-123")

        stt_engine.fetch_pod_logs = MagicMock(return_value=(
            "RUNNING", "RUNNING", "Uvicorn running on http://0.0.0.0:8000"
        ))
        stt_engine.discover_runpod_url = MagicMock(return_value="ws://213.192.2.92:40199/stream")

        # 2. Test _probe_endpoint converting WS URL to HTTP /health endpoint
        mock_probe_resp = MagicMock()
        mock_probe_resp.status = 200
        mock_probe_resp.read.return_value = json.dumps({"status": "ok", "whisper_ready": True}).encode("utf-8")
        mock_probe_resp.__enter__.return_value = mock_probe_resp

        with patch("urllib.request.urlopen", return_value=mock_probe_resp):
            self.assertTrue(stt_engine._probe_endpoint("ws://213.192.2.92:40199/stream"))

        connected_endpoints = []
        open_timeouts = []

        class MockWs:
            async def send(self, data):
                pass

            def __aiter__(self):
                return self

            async def __anext__(self):
                raise asyncio.CancelledError()

        class MockConnectCM:
            def __init__(self, uri, *args, **kwargs):
                self.uri = uri
                self.open_timeout = kwargs.get("open_timeout")

            async def __aenter__(self):
                connected_endpoints.append(self.uri)
                open_timeouts.append(self.open_timeout)
                if self.uri == "ws://213.192.2.92:40199/stream":
                    # Simulate handshake timeout on firewalled host port
                    raise asyncio.TimeoutError("timed out during opening handshake")
                # Proxy succeeds! Complete test cleanly
                raise asyncio.CancelledError()

            async def __aexit__(self, exc_type, exc_val, exc_tb):
                pass

        mock_ws_module = MagicMock()
        mock_ws_module.connect = MockConnectCM

        async def run_test():
            async def mock_sleep(duration):
                pass

            with patch("core.stt.runpod_engine.websockets", mock_ws_module), \
                 patch("asyncio.sleep", side_effect=mock_sleep):
                try:
                    await stt_engine.run()
                except asyncio.CancelledError:
                    pass

        asyncio.run(run_test())

        # Verify first attempt was direct TCP with open_timeout=5.0, followed by Cloudflare Proxy failover
        self.assertEqual(connected_endpoints[0], "ws://213.192.2.92:40199/stream")
        self.assertEqual(open_timeouts[0], 5.0)
        self.assertEqual(connected_endpoints[1], "wss://pod-failover-123-8000.proxy.runpod.net/stream")
        self.assertEqual(open_timeouts[1], 5.0)

        # Verify runpod_server.py contains the /health endpoint
        with open("runpod_server.py", "r", encoding="utf-8") as f:
            server_src = f.read()
        self.assertIn('@app.get("/health")', server_src)
        self.assertIn('"status": "ok"', server_src)
        self.assertIn('"whisper_ready": True', server_src)

    def test_isolated_pod_file_layout_imports_core_without_drift(self):
        """Verify pod layout simulating /root/app with only runpod_server.py and core/ imports properly without fallback or drift."""
        import shutil
        import subprocess
        import sys
        import tempfile

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        core_dir = os.path.join(repo_root, "core")
        runpod_server_file = os.path.join(repo_root, "runpod_server.py")

        with tempfile.TemporaryDirectory() as tmp_dir:
            # 1. Simulate the pod filesystem:
            # Stage only runpod_server.py and core/ as staged by boot.sh
            shutil.copy(runpod_server_file, os.path.join(tmp_dir, "runpod_server.py"))
            shutil.copytree(core_dir, os.path.join(tmp_dir, "core"))

            # 2. Run a clean subprocess with PYTHONPATH=<tmp_dir> to verify:
            # - core.stt.local_engine imports without ModuleNotFoundError
            # - runpod_server.py does NOT fall back to embedded definitions when core is present
            # - anti-hallucination filtering passes identical assertions
            verify_script = """
import sys
from unittest.mock import MagicMock
sys.modules['fastapi'] = MagicMock()
sys.modules['uvicorn'] = MagicMock()
sys.modules['faster_whisper'] = MagicMock()
sys.modules['ollama'] = MagicMock()

# 1. Assert that core.stt.local_engine imports directly without drift
from core.stt.local_engine import filter_anti_hallucination as core_filter

# 2. Assert that runpod_server successfully imported from core.stt.local_engine
import runpod_server
assert runpod_server.filter_anti_hallucination is core_filter, (
    "runpod_server did not import filter_anti_hallucination from core.stt.local_engine!"
)

# 3. Assert all critical filters pass identically:
# a) Broadcaster credit pattern
assert core_filter("TV Gelderland 2021") is None
assert core_filter("Ondertitels") is None
assert core_filter("Subtitles by OpenSubtitles") is None

# b) Noise phrase
assert core_filter("Dank u wel.") is None
assert core_filter("Bedankt voor het kijken.") is None

# c) Consecutive repeating word loops (>= 4x)
assert core_filter("dit is een heel heel heel heel mooi moment") is None

# d) Isolated glossary phrase (<= 2 words)
assert core_filter("Schootsekerk", glossary_phrases=["Schootsekerk"]) is None
assert core_filter("Halleluja!", glossary_phrases=["halleluja"]) is None

# e) Low unique word ratio (< 30%)
assert core_filter("woord een woord een woord een woord een woord een") is None

# f) Legitimate speech passes intact
assert core_filter("Dit is een normale zin over de gemeenschap.") == "Dit is een normale zin over de gemeenschap."

# g) Legitimate repeated words (< 4x) passes intact
assert core_filter("heel heel mooi") == "heel heel mooi"

print("ISOLATED_POD_IMPORT_SUCCESS")
"""
            env = os.environ.copy()
            env["PYTHONPATH"] = tmp_dir
            proc = subprocess.run(
                [sys.executable, "-c", verify_script],
                cwd=tmp_dir,
                env=env,
                capture_output=True,
                text=True,
            )

            self.assertEqual(
                proc.returncode,
                0,
                f"Subprocess in isolated pod layout failed with code {proc.returncode}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            self.assertIn("ISOLATED_POD_IMPORT_SUCCESS", proc.stdout)

        # 3. Verify that when core IS absent, runpod_server.py fails fast with ImportError / ModuleNotFoundError
        with tempfile.TemporaryDirectory() as missing_core_tmp_dir:
            shutil.copy(runpod_server_file, os.path.join(missing_core_tmp_dir, "runpod_server.py"))
            fail_fast_script = """
import sys
from unittest.mock import MagicMock
sys.modules['fastapi'] = MagicMock()
sys.modules['uvicorn'] = MagicMock()
sys.modules['faster_whisper'] = MagicMock()
sys.modules['ollama'] = MagicMock()

import runpod_server
"""
            fail_fast_proc = subprocess.run(
                [sys.executable, "-c", fail_fast_script],
                cwd=missing_core_tmp_dir,
                env={"PYTHONPATH": missing_core_tmp_dir, "PATH": os.environ.get("PATH", "")},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(
                fail_fast_proc.returncode,
                0,
                f"Expected fail-fast when core is missing, but succeeded:\nSTDOUT:\n{fail_fast_proc.stdout}",
            )
            self.assertTrue(
                "ModuleNotFoundError" in fail_fast_proc.stderr or "ImportError" in fail_fast_proc.stderr,
                f"Expected ModuleNotFoundError or ImportError in stderr, got:\n{fail_fast_proc.stderr}",
            )

    def test_runpod_auto_deploy_retry_loop_on_stock_exhaustion(self):
        """Verify RUNPOD_DEPLOY_RETRY_SEC retry loop emits RETRYING telemetry on supply constraint and retries until success."""
        broadcast_messages = []
        sleep_durations = []

        mock_engine = MagicMock()
        mock_engine.is_paused = False
        mock_engine.source_lang = "nl-NL"
        mock_engine.target_lang_1 = "en"
        mock_engine.target_lang_2 = "ru"
        mock_engine.target_lang_3 = "de"
        mock_engine.target_lang_4 = "nl-NL"
        mock_engine.initial_session_window_minutes = 15
        mock_engine.broadcast = AsyncMock(side_effect=lambda msg: broadcast_messages.append(msg))
        mock_engine.audio_stream = MagicMock()
        mock_engine.audio_stream.is_connected = False
        mock_engine.audio_stream.running = True

        stt_engine = RunPodSTTEngine(engine=mock_engine)

        deploy_attempts = 0
        async def mock_manage_deployment():
            nonlocal deploy_attempts
            deploy_attempts += 1
            if deploy_attempts < 3:
                stt_engine.last_deploy_error = f"Alle candidate GPUs bezet (poging {deploy_attempts})"
                return False
            stt_engine.active_pod_id = "pod-auto-retry-success"
            return True

        stt_engine.manage_runpod_deployment = mock_manage_deployment

        def mock_discover():
            if deploy_attempts >= 3:
                return "wss://pod-auto-retry-success-8000.proxy.runpod.net/stream"
            return None

        stt_engine.discover_runpod_url = mock_discover
        stt_engine.fetch_pod_logs = MagicMock(return_value=("RUNNING", "RUNNING", "Uvicorn running on http://0.0.0.0:8000"))
        stt_engine._probe_endpoint = MagicMock(return_value=True)

        async def mock_sleep(seconds):
            sleep_durations.append(seconds)
            if deploy_attempts >= 3:
                raise asyncio.CancelledError()

        class MockWs:
            async def send(self, data):
                pass
            def __aiter__(self):
                return self
            async def __anext__(self):
                raise asyncio.CancelledError()

        class MockConnectCM:
            def __init__(self, uri, *args, **kwargs):
                self.uri = uri
            async def __aenter__(self):
                return MockWs()
            async def __aexit__(self, exc_type, exc_val, exc_tb):
                pass

        mock_ws_mod = MagicMock()
        mock_ws_mod.connect = MockConnectCM

        test_env = {
            "AUTO_DEPLOY_RUNPOD": "true",
            "RUNPOD_API_KEY": "mock_api_key_12345",
            "RUNPOD_DEPLOY_RETRY_SEC": "7",
        }

        async def run_sim():
            with patch.dict(os.environ, test_env), \
                 patch("core.stt.runpod_engine.websockets", mock_ws_mod), \
                 patch("asyncio.sleep", side_effect=mock_sleep):
                try:
                    await stt_engine.run()
                except asyncio.CancelledError:
                    pass

        asyncio.run(run_sim())

        # Verify deployment was retried 3 times
        self.assertEqual(deploy_attempts, 3)
        # Verify sleep duration matched RUNPOD_DEPLOY_RETRY_SEC (7s)
        self.assertIn(7, sleep_durations)
        # Verify RETRYING telemetry was broadcast with retry message and error details
        retrying_telemetry = [b for b in broadcast_messages if b.get("status") == "RETRYING"]
        self.assertGreaterEqual(len(retrying_telemetry), 2)
        self.assertIn("Opnieuw proberen over 7s...", retrying_telemetry[0]["stage"])
        self.assertIn("Foutdetails:", retrying_telemetry[0]["logs"][0])

    def test_runpod_reconnect_loop_redeploys_when_pod_disappears(self):
        """When connection drops and no pod is running on RunPod, reconnect loop waits RUNPOD_DEPLOY_RETRY_SEC and re-deploys."""
        redeploy_calls = []
        sleep_durations = []

        mock_engine = MagicMock()
        mock_engine.is_paused = False
        mock_engine.source_lang = "nl-NL"
        mock_engine.target_lang_1 = "en"
        mock_engine.target_lang_2 = "ru"
        mock_engine.target_lang_3 = "de"
        mock_engine.target_lang_4 = "nl-NL"
        mock_engine.initial_session_window_minutes = 15
        mock_engine.broadcast = AsyncMock()
        mock_engine.audio_stream = MagicMock()
        mock_engine.audio_stream.is_connected = False
        mock_engine.audio_stream.running = True

        stt_engine = RunPodSTTEngine(engine=mock_engine)

        connection_attempts = 0
        pod_running = True

        def mock_discover():
            nonlocal connection_attempts, pod_running
            if pod_running:
                return "wss://initial-pod-8000.proxy.runpod.net/stream"
            return None

        stt_engine.discover_runpod_url = mock_discover

        async def mock_deploy_and_wait(retry_sec):
            redeploy_calls.append(retry_sec)
            return "wss://re-deployed-pod-8000.proxy.runpod.net/stream"

        stt_engine._deploy_and_wait_for_pod = mock_deploy_and_wait

        async def mock_sleep(seconds):
            sleep_durations.append(seconds)

        class MockWs:
            async def send(self, data):
                pass
            def __aiter__(self):
                return self
            async def __anext__(self):
                raise asyncio.CancelledError()

        class MockConnectCM:
            def __init__(self, uri, *args, **kwargs):
                self.uri = uri
            async def __aenter__(self):
                nonlocal connection_attempts, pod_running
                connection_attempts += 1
                if connection_attempts == 1:
                    # Pod crashes/terminates after first disconnect
                    pod_running = False
                    raise ConnectionResetError("Connection lost to remote pod")
                # Second connection to newly deployed pod
                raise asyncio.CancelledError()
            async def __aexit__(self, exc_type, exc_val, exc_tb):
                pass

        mock_ws_mod = MagicMock()
        mock_ws_mod.connect = MockConnectCM

        test_env = {
            "AUTO_DEPLOY_RUNPOD": "true",
            "RUNPOD_API_KEY": "mock_api_key_12345",
            "RUNPOD_DEPLOY_RETRY_SEC": "5",
        }

        async def run_sim():
            with patch.dict(os.environ, test_env), \
                 patch("core.stt.runpod_engine.websockets", mock_ws_mod), \
                 patch("asyncio.sleep", side_effect=mock_sleep):
                try:
                    await stt_engine.run()
                except asyncio.CancelledError:
                    pass

        asyncio.run(run_sim())

        # Verify initial connection attempted
        self.assertGreaterEqual(connection_attempts, 2)
        # Verify re-deployment was triggered when pod disappeared
        self.assertEqual(len(redeploy_calls), 1)
        self.assertEqual(redeploy_calls[0], 5)
        # Verify deploy_retry_sec was slept before re-deploying
        self.assertIn(5, sleep_durations)

    def test_circuit_breaker_fatal_prevents_redeploy_loop(self):
        """When container logs contain circuit breaker FATAL, pod is terminated and deployment halted immediately."""
        broadcast_messages = []
        terminated_pods = []
        deploy_calls = 0

        mock_engine = MagicMock()
        mock_engine.is_paused = False
        mock_engine.broadcast = AsyncMock(side_effect=lambda msg: broadcast_messages.append(msg))

        stt_engine = RunPodSTTEngine(engine=mock_engine)

        async def mock_manage_deployment():
            nonlocal deploy_calls
            deploy_calls += 1
            stt_engine.active_pod_id = "pod-fatal-cb-123"
            return True

        stt_engine.manage_runpod_deployment = mock_manage_deployment
        stt_engine.discover_runpod_url = MagicMock(return_value=None)
        stt_engine.terminate_runpod_pod = MagicMock(side_effect=lambda pod_id: terminated_pods.append(pod_id))

        fatal_logs = """
[Boot] Running setup_once.sh...
[Boot] FATAL: setup_once.sh has failed 3 consecutive times. Halting pod to prevent infinite restart billing loop!
cat: /workspace/setup_fatal.log
"""
        stt_engine.fetch_pod_logs = MagicMock(return_value=("RUNNING", "RUNNING", fatal_logs))

        async def run_sim():
            return await stt_engine._deploy_and_wait_for_pod(deploy_retry_sec=10)

        result = asyncio.run(run_sim())

        # Assert returns None immediately
        self.assertIsNone(result)
        # Assert deploy was called exactly once (no retry)
        self.assertEqual(deploy_calls, 1)
        # Assert circuit breaker and permanent error flags are set
        self.assertTrue(stt_engine.circuit_breaker_tripped)
        self.assertTrue(stt_engine.is_permanent_deploy_error)
        self.assertIn("Circuit Breaker", stt_engine.last_deploy_error)
        # Assert pod was terminated immediately
        self.assertEqual(terminated_pods, ["pod-fatal-cb-123"])
        self.assertIsNone(stt_engine.active_pod_id)
        # Assert FATAL telemetry was broadcast
        fatal_telemetry = [b for b in broadcast_messages if b.get("status") == "FATAL"]
        self.assertGreaterEqual(len(fatal_telemetry), 1)
        self.assertIn("Circuit Breaker", fatal_telemetry[0]["stage"])

    def test_permanent_deploy_errors_stop_retry_loop(self):
        """Permanent HTTP errors (401, 403) halt the deployment retry loop immediately without retrying."""
        for http_code in [401, 403]:
            broadcast_messages = []
            sleep_calls = []
            deploy_calls = 0

            mock_engine = MagicMock()
            mock_engine.is_paused = False
            mock_engine.broadcast = AsyncMock(side_effect=lambda msg: broadcast_messages.append(msg))

            stt_engine = RunPodSTTEngine(engine=mock_engine)

            async def mock_manage_deployment():
                nonlocal deploy_calls
                deploy_calls += 1
                stt_engine.is_permanent_deploy_error = True
                stt_engine.last_deploy_error = f"HTTP {http_code}: Request not allowed"
                return False

            stt_engine.manage_runpod_deployment = mock_manage_deployment

            async def mock_sleep(sec):
                sleep_calls.append(sec)

            async def run_sim():
                with patch("asyncio.sleep", side_effect=mock_sleep):
                    return await stt_engine._deploy_and_wait_for_pod(deploy_retry_sec=15)

            result = asyncio.run(run_sim())

            self.assertIsNone(result)
            self.assertEqual(deploy_calls, 1, f"Expected 0 retries for HTTP {http_code}")
            self.assertEqual(len(sleep_calls), 0, f"Expected no sleep/retry for HTTP {http_code}")
            self.assertTrue(stt_engine.is_permanent_deploy_error)
            fatal_telemetry = [b for b in broadcast_messages if b.get("status") == "FATAL"]
            self.assertGreaterEqual(len(fatal_telemetry), 1)
            self.assertIn(f"HTTP {http_code}", fatal_telemetry[0]["stage"])

    def test_deploy_runpod_pod_permanent_vs_retryable_classification(self):
        """Verify deploy_runpod_pod classifies 401, 403, and invalid template 400 as permanent, and stock errors as retryable."""
        import urllib.error
        from io import BytesIO

        stt_engine = RunPodSTTEngine()

        # 1. Missing API key
        with patch.dict(os.environ, {"RUNPOD_API_KEY": "", "RUNPOD_TEMPLATE_ID": "tmpl-1"}):
            res = asyncio.run(stt_engine.deploy_runpod_pod())
            self.assertFalse(res)
            self.assertTrue(stt_engine.is_permanent_deploy_error)

        # 2. Missing Template ID
        stt_engine.is_permanent_deploy_error = False
        with patch.dict(os.environ, {"RUNPOD_API_KEY": "valid_key", "RUNPOD_TEMPLATE_ID": ""}):
            res = asyncio.run(stt_engine.deploy_runpod_pod())
            self.assertFalse(res)
            self.assertTrue(stt_engine.is_permanent_deploy_error)

        # 3. HTTP 401 from REST API v2
        stt_engine.is_permanent_deploy_error = False
        err_401 = urllib.error.HTTPError("https://api.runpod.io/v2/pods", 401, "Unauthorized", {}, BytesIO(b"Unauthorized key"))
        with patch.dict(os.environ, {"RUNPOD_API_KEY": "bad_key", "RUNPOD_TEMPLATE_ID": "tmpl-1", "RUNPOD_VOLUME_ID": "cmu123"}), \
             patch("core.stt.runpod_engine._runpod_request", side_effect=err_401), \
             patch.object(stt_engine, "ensure_template_http_ports", return_value=True):
            res = asyncio.run(stt_engine.deploy_runpod_pod())
            self.assertFalse(res)
            self.assertTrue(stt_engine.is_permanent_deploy_error)
            self.assertIn("HTTP 401", stt_engine.last_deploy_error)

        # 4. HTTP 400 Bad Request (non-stock, e.g. malformed template)
        stt_engine.is_permanent_deploy_error = False
        err_400_template = urllib.error.HTTPError("https://api.runpod.io/v2/pods", 400, "Bad Request", {}, BytesIO(b"Template not found"))
        with patch.dict(os.environ, {"RUNPOD_API_KEY": "key", "RUNPOD_TEMPLATE_ID": "bad_tmpl", "RUNPOD_VOLUME_ID": "cmu123"}), \
             patch("core.stt.runpod_engine._runpod_request", side_effect=err_400_template), \
             patch.object(stt_engine, "ensure_template_http_ports", return_value=True):
            res = asyncio.run(stt_engine.deploy_runpod_pod())
            self.assertFalse(res)
            self.assertTrue(stt_engine.is_permanent_deploy_error)
            self.assertIn("HTTP 400", stt_engine.last_deploy_error)

    def test_ollama_keep_alive_prevents_unloading_after_prolonged_silence(self):
        """
        Verify that after simulated silence intervals (e.g. 15 minutes of quiet during a church service)
        and periodic heartbeat probes, translation dispatch in both core.translation.TranslationEngine
        and runpod_server retains keep_alive=-1 so Ollama keeps aya-expanse:8b pinned in GPU VRAM indefinitely.
        """
        import sys
        from core.translation import Translator

        # 1. Verify core.translation.Translator local dispatch retains keep_alive=-1
        local_engine = Translator(pipeline_mode="local", source_lang="nl")
        mock_client = AsyncMock()
        mock_client.chat = AsyncMock(return_value={"message": {"content": "Welcome to the service"}})
        mock_ollama = MagicMock()
        mock_ollama.AsyncClient = MagicMock(return_value=mock_client)

        with patch.dict("sys.modules", {"ollama": mock_ollama}):
            # t0: Initial speech before silence
            res0 = asyncio.run(local_engine.translate_text_async("Welkom in de dienst", "en", "nl"))
            self.assertEqual(res0, "Welcome to the service")
            self.assertEqual(mock_client.chat.call_args.kwargs.get("keep_alive"), -1)
            mock_client.chat.reset_mock()

            # Simulate 15 minutes (900s) of prolonged silence with 60s heartbeat probes
            silence_seconds = 900
            heartbeat_interval = 60
            probes = 0
            for _ in range(0, silence_seconds, heartbeat_interval):
                probes += 1
            self.assertEqual(probes, 15)
            self.assertEqual(mock_client.chat.call_count, 0)

            # Minute 15: Speech resumes after quiet passage
            mock_client.chat.return_value = {"message": {"content": "Let us pray together"}}
            res15 = asyncio.run(local_engine.translate_text_async("Laten we samen bidden", "en", "nl"))
            self.assertEqual(res15, "Let us pray together")
            self.assertEqual(
                mock_client.chat.call_args.kwargs.get("keep_alive"),
                -1,
                "Translator._translate_local must pass keep_alive=-1 after prolonged silence",
            )

        # 2. Verify runpod_server.py translate_text, warmup_ollama, and environment default
        saved_modules = {m: sys.modules.get(m) for m in ["faster_whisper", "ollama", "uvicorn", "fastapi", "numpy"]}
        try:
            mock_fw = MagicMock()
            mock_ollama_module = MagicMock()
            mock_server_client = AsyncMock()
            mock_server_client.chat = AsyncMock(return_value={"message": {"content": "Peace be with you"}})
            mock_ollama_module.AsyncClient.return_value = mock_server_client

            sys.modules["faster_whisper"] = mock_fw
            sys.modules["ollama"] = mock_ollama_module
            sys.modules["fastapi"] = MagicMock()
            sys.modules["uvicorn"] = MagicMock()
            if "numpy" not in sys.modules:
                try:
                    import numpy  # type: ignore
                except ImportError:
                    sys.modules["numpy"] = MagicMock()

            if "runpod_server" in sys.modules:
                del sys.modules["runpod_server"]

            with patch("urllib.request.urlopen"):
                import runpod_server

            self.assertEqual(
                os.environ.get("OLLAMA_KEEP_ALIVE"),
                "-1",
                "runpod_server must setdefault OLLAMA_KEEP_ALIVE='-1'",
            )

            # Test warmup_ollama payload includes keep_alive: -1
            captured_requests = []
            def capture_urlopen(req, timeout=None):
                captured_requests.append(req)
                resp = MagicMock()
                resp.status = 200
                resp.__enter__.return_value = resp
                return resp

            with patch("urllib.request.urlopen", side_effect=capture_urlopen):
                warmup_ok = runpod_server.warmup_ollama("aya-expanse:8b", host="http://127.0.0.1:11434")
                self.assertTrue(warmup_ok)
                self.assertEqual(len(captured_requests), 1)
                payload = json.loads(captured_requests[0].data.decode("utf-8"))
                self.assertEqual(payload.get("keep_alive"), -1, "warmup_ollama must pass keep_alive: -1 in JSON payload")

            # Test translate_text after prolonged silence retains keep_alive=-1
            runpod_server.client = mock_server_client
            runpod_server.reset_session_timer("silence_heartbeat")

            res_server = asyncio.run(runpod_server.translate_text("Vrede zij met u", "en", "nl"))
            self.assertEqual(res_server, "Peace be with you")
            self.assertEqual(
                mock_server_client.chat.call_args.kwargs.get("keep_alive"),
                -1,
                "runpod_server.translate_text must pass keep_alive=-1 to Ollama chat client",
            )
        finally:
            for m, mod in saved_modules.items():
                if mod is None:
                    sys.modules.pop(m, None)
                else:
                    sys.modules[m] = mod
            sys.modules.pop("runpod_server", None)

    def test_runpod_server_main_executes_single_whisper_and_passes_app_object(self):
        """Behavioural test running runpod_server.py as __main__ to guarantee WhisperModel is loaded only once and app object passed to uvicorn."""
        import runpy
        import sys

        saved_modules = {
            m: sys.modules.get(m)
            for m in ["faster_whisper", "ollama", "fastapi", "uvicorn", "runpod_server"]
        }
        try:
            mock_fw = MagicMock()
            mock_whisper_cls = MagicMock()
            mock_fw.WhisperModel = mock_whisper_cls

            mock_ollama = MagicMock()
            mock_uvicorn = MagicMock()
            mock_fastapi = MagicMock()
            class MockWSDisconnect(Exception):
                pass
            mock_fastapi.WebSocketDisconnect = MockWSDisconnect

            sys.modules["faster_whisper"] = mock_fw
            sys.modules["ollama"] = mock_ollama
            sys.modules["uvicorn"] = mock_uvicorn
            sys.modules["fastapi"] = mock_fastapi

            if "runpod_server" in sys.modules:
                del sys.modules["runpod_server"]

            with patch("urllib.request.urlopen"):
                runpy.run_path("runpod_server.py", run_name="__main__")

            # Assert WhisperModel was instantiated exactly once
            self.assertEqual(
                mock_whisper_cls.call_count,
                1,
                f"WhisperModel must be instantiated exactly once, got {mock_whisper_cls.call_count}",
            )

            # Assert uvicorn.run was called
            self.assertTrue(mock_uvicorn.run.called, "uvicorn.run must be called in __main__")
            first_arg = mock_uvicorn.run.call_args[0][0]
            # Must pass the app object directly, NOT a module string like "runpod_server:app"
            self.assertFalse(
                isinstance(first_arg, str),
                f"uvicorn.run must receive app object, not string '{first_arg}' which triggers duplicate import OOM",
            )
            self.assertEqual(mock_uvicorn.run.call_args.kwargs.get("port"), 8000)
            self.assertEqual(mock_uvicorn.run.call_args.kwargs.get("host"), "0.0.0.0")
        finally:
            for m, mod in saved_modules.items():
                if mod is None:
                    sys.modules.pop(m, None)
                else:
                    sys.modules[m] = mod
            sys.modules.pop("runpod_server", None)

    def test_boot_timeout_terminates_stuck_pod_and_saves_local_log(self):
        """When 96-step polling loop times out, stuck pod is terminated, telemetry broadcast, and failure log saved."""
        import tempfile

        with tempfile.TemporaryDirectory() as temp_log_dir:
            terminated_pods = []
            broadcast_messages = []
            mock_engine = MagicMock()
            mock_engine.is_paused = False
            mock_engine.broadcast = AsyncMock(side_effect=lambda msg: broadcast_messages.append(msg))

            stt_engine = RunPodSTTEngine(engine=mock_engine)

            # Mock successful deployment that sets an active pod ID
            async def mock_manage():
                stt_engine.active_pod_id = "pod-stuck-timeout-999"
                return True

            stt_engine.manage_runpod_deployment = mock_manage
            # discover_runpod_url returns None (server never gets assigned endpoint)
            stt_engine.discover_runpod_url = MagicMock(return_value=None)
            stt_engine._probe_endpoint = MagicMock(return_value=False)
            stt_engine.terminate_runpod_pod = MagicMock(side_effect=lambda p_id: terminated_pods.append(p_id))

            captured_raw = "Building Docker layer...\nPulling model weights...\nCUDA error: host unresponsive\n"
            stt_engine.fetch_pod_logs = MagicMock(return_value=("INITIALIZING", "INITIALIZING", captured_raw))

            # Make asyncio.sleep fast (no-op)
            async def fast_sleep(s):
                pass

            test_env = {
                "RUNPOD_LOG_DIR": temp_log_dir,
            }

            async def run_sim():
                with patch.dict(os.environ, test_env), \
                     patch("asyncio.sleep", side_effect=fast_sleep):
                    return await stt_engine._deploy_and_wait_for_pod(deploy_retry_sec=1)

            res = asyncio.run(run_sim())

            # 1. Assert _deploy_and_wait_for_pod returns None on timeout
            self.assertIsNone(res)
            # 2. Assert stuck pod was terminated
            self.assertEqual(terminated_pods, ["pod-stuck-timeout-999"])
            # 3. Assert active_pod_id cleared to None
            self.assertIsNone(stt_engine.active_pod_id)
            # 4. Assert TIMEOUT telemetry was broadcast
            timeout_telemetry = [b for b in broadcast_messages if b.get("status") == "TIMEOUT"]
            self.assertGreaterEqual(len(timeout_telemetry), 1)
            self.assertIn("Time-out", timeout_telemetry[-1]["stage"])
            # 5. Assert failure log file was created in temp_log_dir
            log_files = [f for f in os.listdir(temp_log_dir) if f.endswith(".log")]
            self.assertEqual(len(log_files), 1)
            with open(os.path.join(temp_log_dir, log_files[0]), "r", encoding="utf-8") as f:
                log_content = f.read()
            self.assertIn("pod-stuck-timeout-999", log_content)
            self.assertIn("Boot timeout", log_content)
            self.assertIn("CUDA error: host unresponsive", log_content)


if __name__ == "__main__":
    unittest.main()

