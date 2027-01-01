"""Unit and simulation tests for Phase 3 (M1-M7, Low-1, Low-2)."""

import asyncio
import importlib
import json
import os
import socket
import struct
import sys
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from core.audio import AudioStream
from core.engine import TranscriptionEngine
from core.stt.local_engine import LocalSTTEngine
from core.stt.runpod_engine import BoundedOrderedSet, RunPodSTTEngine


def _load_runpod_server_for_phase3():
    """Import runpod_server with lightweight stubs for hermetic testing."""
    fake_fw = types.ModuleType("faster_whisper")
    fake_model = MagicMock()
    fake_model.transcribe.return_value = ([], MagicMock())
    fake_fw.WhisperModel = MagicMock(return_value=fake_model)

    fake_ollama = types.ModuleType("ollama")
    fake_ollama.AsyncClient = MagicMock(return_value=MagicMock())

    fake_fastapi = types.ModuleType("fastapi")

    class _FakeWebSocketDisconnect(Exception):
        pass

    class _FakeFastAPI:
        def get(self, *args, **kwargs):
            return lambda fn: fn

        def post(self, *args, **kwargs):
            return lambda fn: fn

        def websocket(self, *args, **kwargs):
            return lambda fn: fn

    fake_fastapi.FastAPI = _FakeFastAPI
    fake_fastapi.WebSocket = object
    fake_fastapi.WebSocketDisconnect = _FakeWebSocketDisconnect

    fake_uvicorn = types.ModuleType("uvicorn")
    fake_uvicorn.run = MagicMock()

    fake_resp = MagicMock()
    fake_resp.status = 200
    fake_resp.__enter__.return_value = fake_resp
    fake_resp.__exit__.return_value = False

    patched_modules = {
        "faster_whisper": fake_fw,
        "ollama": fake_ollama,
        "fastapi": fake_fastapi,
        "uvicorn": fake_uvicorn,
    }
    import threading
    _orig_thread_start = threading.Thread.start

    def _safe_thread_start(thread_self):
        target = getattr(thread_self, "_target", None)
        if getattr(target, "__name__", "") == "auto_shutdown":
            return None
        return _orig_thread_start(thread_self)

    with patch.dict(sys.modules, patched_modules), \
         patch("urllib.request.urlopen", return_value=fake_resp), \
         patch("threading.Thread.start", autospec=True, side_effect=_safe_thread_start):
        if "runpod_server" in sys.modules:
            del sys.modules["runpod_server"]
        mod = importlib.import_module("runpod_server")
    return mod, _FakeWebSocketDisconnect


class TestPhase3Fixes(unittest.TestCase):
    """Regression and simulation tests for Phase 3 improvements."""

    def test_m1_bounded_ordered_set_fifo_eviction_and_runpod_usage(self):
        """M1: BoundedOrderedSet evicts oldest entries in FIFO order and bounds RunPodSTTEngine sets."""
        bos = BoundedOrderedSet(maxlen=3)
        bos.add("a")
        bos.add("b")
        bos.add("c")
        self.assertEqual(list(bos), ["a", "b", "c"])
        self.assertEqual(len(bos), 3)
        self.assertIn("a", bos)

        # Adding duplicate does not evict
        bos.add("a")
        self.assertEqual(list(bos), ["a", "b", "c"])

        # Adding 4th item evicts oldest ("a")
        bos.add("d")
        self.assertEqual(list(bos), ["b", "c", "d"])
        self.assertNotIn("a", bos)
        self.assertIn("d", bos)

        bos.discard("c")
        self.assertEqual(list(bos), ["b", "d"])
        bos.discard("nonexistent")
        bos.clear()
        self.assertEqual(len(bos), 0)

        # Verify RunPodSTTEngine uses BoundedOrderedSet(maxlen=200) and never leaks
        stt = RunPodSTTEngine(engine=MagicMock())
        self.assertIsInstance(stt.finalized_segments, BoundedOrderedSet)
        self.assertIsInstance(stt.suppressed_seg_ids, BoundedOrderedSet)
        for i in range(500):
            stt.finalized_segments.add(f"seg_{i}")
            stt.suppressed_seg_ids.add(f"sup_{i}")
        self.assertEqual(len(stt.finalized_segments), 200)
        self.assertEqual(len(stt.suppressed_seg_ids), 200)
        self.assertNotIn("seg_0", stt.finalized_segments)
        self.assertIn("seg_499", stt.finalized_segments)

    def test_m2_spglos_clean_and_runpod_glossary_forwarding(self):
        """M2: SpGlos.txt has no empty/duplicate entries; RunPod config sends glossary and server applies it."""
        with open("SpGlos.txt", "r", encoding="utf-8") as f:
            raw = f.read().strip()
        entries = [e.strip() for e in raw.split(",")]
        self.assertTrue(all(len(e) > 0 for e in entries), f"Empty entries found in SpGlos.txt: {entries}")
        lowered = [e.lower() for e in entries]
        self.assertEqual(len(lowered), len(set(lowered)), f"Duplicate entries found in SpGlos.txt: {entries}")

        # Verify required church/biblical terms (38-term SpGlos.txt) and Whisper 224-token initial_prompt budget
        required_terms = [
            "Here Jezus", "Heere", "Heilige Geest", "Messias", "Redder", "Verlosser",
            "Schepper", "Immanuël", "genade", "barmhartigheid", "vergeving", "Sela",
            "diaconie", "kindernevendienst", "collecte", "collectes", "gaat voor", "keycord",
            "biddend", "de engel", "Israël", "Jeruzalem", "David", "Jesaja", "Lucas", "Johannes",
            "Matteüs", "Advent", "Schootse Kerk", "Schootskwartier", "Schoorsveld", "Red een Kind",
        ]
        for term in required_terms:
            self.assertIn(term, entries, f"Required term '{term}' missing from SpGlos.txt")
        self.assertEqual(len(entries), 38, f"Expected 38 terms in SpGlos.txt, got {len(entries)}")
        self.assertNotIn("lijden", lowered, "Biased term 'lijden' must be excluded from SpGlos.txt")
        self.assertLessEqual(len(raw), 420, f"SpGlos.txt too long ({len(raw)} chars > 420)")
        est_tokens = len(raw.split()) * 2
        self.assertLessEqual(est_tokens, 150, f"SpGlos.txt estimated tokens too high ({est_tokens} > 150)")

        # Verify runpod_server combines glossary_text + last_transcript and filters isolated glossary hallucinations
        mod, ws_disconnect_cls = _load_runpod_server_for_phase3()

        class FakeSeg:
            def __init__(self, text):
                self.text = text

        captured_prompts = []
        outputs = iter(["Here Jezus", "De Here Jezus opent onze ogen vandaag.", "Wij danken U voor Uw genade."])

        def fake_transcribe(audio_np, **kwargs):
            captured_prompts.append(kwargs.get("initial_prompt", ""))
            return [FakeSeg(next(outputs))], MagicMock()

        mod.model.transcribe = MagicMock(side_effect=fake_transcribe)
        mod.translate_text = AsyncMock(return_value="translated")

        incoming = [
            {
                "text": json.dumps({
                    "action": "config",
                    "source_lang": "nl",
                    "target_lang_1": "en",
                    "target_lang_2": "",
                    "enable_trans_3": False,
                    "enable_trans_4": False,
                    "glossary_text": "Here Jezus, genade",
                    "glossary_phrases": ["Here Jezus", "genade"],
                })
            },
            {"text": json.dumps({"action": "audio_meta", "seg_id": "seg_glos_1", "status": "final"})},
            {"bytes": b"\x00\x00\x00\x00" * 160},
            {"text": json.dumps({"action": "audio_meta", "seg_id": "seg_glos_2", "status": "final"})},
            {"bytes": b"\x00\x00\x00\x00" * 160},
            {"text": json.dumps({"action": "audio_meta", "seg_id": "seg_glos_3", "status": "final"})},
            {"bytes": b"\x00\x00\x00\x00" * 160},
        ]
        sent = []

        class MockWS:
            async def accept(self):
                pass

            async def receive(self):
                if incoming:
                    return incoming.pop(0)
                await asyncio.sleep(0.05)
                raise ws_disconnect_cls()

            async def send_json(self, payload):
                sent.append(payload)

        asyncio.run(mod.websocket_endpoint(MockWS()))

        col1_texts = [m["col1_text"] for m in sent if "col1_text" in m]
        # Isolated "Here Jezus" (2 words matching glossary_phrases) must be filtered out!
        self.assertNotIn("Here Jezus", col1_texts)
        self.assertEqual(col1_texts, ["De Here Jezus opent onze ogen vandaag.", "Wij danken U voor Uw genade."])
        # Prompt 1 includes core/glossary terms; Prompt 3 combines glossary + last_transcript within 220 tokens
        self.assertIn("Here Jezus", captured_prompts[0])
        self.assertIn("genade", captured_prompts[0])
        self.assertIn("Here Jezus", captured_prompts[2])
        self.assertIn("genade", captured_prompts[2])
        self.assertIn("De Here Jezus opent onze ogen vandaag.", captured_prompts[2])

    def test_m3_telemetry_html_vu_meter_scaling(self):
        """M3: templates/telemetry.html scales int16 RMS by / 2000 * 100 instead of * 400."""
        with open("templates/telemetry.html", "r", encoding="utf-8") as f:
            html = f.read()
        self.assertIn("Math.min(100, Math.max(0, Math.round((rms / 2000) * 100)))", html)
        self.assertNotIn("rms * 400", html)

    def test_m4_vban_socket_cleanup_and_is_connected_gating(self):
        """M4: _read_vban_loop closes UDP socket in finally and gates queueing on is_connected."""
        stream = AudioStream()
        stream.running = True
        stream.is_connected = False

        # Build a valid VBAN packet (16kHz = index 8 in SR_LIST, 1 channel -> chans=0, 480 int16 samples = 960 bytes)
        vban_header = struct.pack("<4sBBBB16sI", b"VBAN", 8, 255, 0, 1, b"ringleiding\x00\x00\x00\x00\x00", 1)
        vban_packet = vban_header + (b"\x01\x00" * 480)

        call_num = 0

        class FakeSocket:
            def __init__(self):
                self.closed = False

            def setsockopt(self, *args):
                pass

            def bind(self, addr):
                self.bound_addr = addr

            def settimeout(self, t):
                pass

            def recvfrom(self, bufsize):
                nonlocal call_num
                call_num += 1
                if call_num == 1:
                    # While disconnected: must NOT queue
                    return vban_packet, ("127.0.0.1", 6981)
                elif call_num == 2:
                    # Now connected: MUST queue
                    stream.is_connected = True
                    return vban_packet, ("127.0.0.1", 6981)
                else:
                    stream.running = False
                    raise socket.timeout()

            def close(self):
                self.closed = True

        fake_sock = FakeSocket()
        with patch("core.audio.socket.socket", return_value=fake_sock):
            stream._read_vban_loop()

        self.assertTrue(fake_sock.closed, "VBAN UDP socket must be closed in finally block")
        self.assertEqual(stream.queue.qsize(), 1, "Only the packet received while is_connected=True should be queued")

    def test_m5_index_html_device_index_zero_guard(self):
        """M5: templates/index.html must handle device_index === 0 without falsy skip."""
        with open("templates/index.html", "r", encoding="utf-8") as f:
            html = f.read()
        self.assertIn("if (data.device_index !== undefined && data.device_index !== null)", html)
        self.assertNotIn("if (data.device_index) {", html)

    def test_m6_session_window_minutes_telemetry_sync(self):
        """M6: get_telemetry_snapshot reports initial_session_window_minutes and telemetry.html updates initialWindowSeconds."""
        with patch.dict(os.environ, {"PIPELINE_MODE": "local", "INITIAL_SESSION_WINDOW_MINUTES": "45"}):
            engine = TranscriptionEngine(broadcast_callback=MagicMock())
            snap = engine.get_telemetry_snapshot()
            self.assertEqual(snap["session_window_minutes"], 45.0)

        with open("templates/telemetry.html", "r", encoding="utf-8") as f:
            html = f.read()
        self.assertIn("data.session_window_minutes", html)
        self.assertIn("initialWindowSeconds = Math.max(60,", html)

    def test_m7_local_stt_engine_passes_is_same_segment(self):
        """M7: LocalSTTEngine.transcribe_buffer forwards is_same_segment to filter_anti_hallucination."""
        with patch.dict(os.environ, {"PIPELINE_MODE": "local"}):
            engine = TranscriptionEngine(broadcast_callback=MagicMock())
            stt = LocalSTTEngine(engine)
            stt.audio_buffer = bytearray(b"\x01\x00" * 1600)
            stt.last_transcript = "De Heer is mijn herder."

            fake_mlx = MagicMock()
            fake_mlx.transcribe.return_value = {"text": "De Heer is mijn herder."}

            with patch("core.stt.local_engine.mlx_whisper", fake_mlx):
                # When is_same_segment=False, exact prompt leakage is filtered to None
                res_diff = stt.transcribe_buffer(is_same_segment=False)
                self.assertIsNone(res_diff)

                # When is_same_segment=True, same segment re-transcription is NOT dropped as prompt leakage
                res_same = stt.transcribe_buffer(is_same_segment=True)
                self.assertEqual(res_same, "De Heer is mijn herder.")

        # Also verify run() computes is_same_segment from active_seg_id and last_interim_s
        import inspect
        run_src = inspect.getsource(LocalSTTEngine.run)
        self.assertIn("is_same_segment = bool(self.active_seg_id and self.last_interim_s > 0)", run_src)

    def test_low1_and_low2_dynamic_ws_dom_cap_and_graphql_auth_header(self):
        """Low-1: dynamic ws:/wss: + MAX_SEGMENTS=200 in index.html & viewer.html; Low-2: no ?api_key= in runpod_engine.py."""
        for tpl in ("templates/index.html", "templates/viewer.html"):
            with open(tpl, "r", encoding="utf-8") as f:
                html = f.read()
            self.assertIn("window.location.protocol === 'https:' ? 'wss:' : 'ws:'", html, f"{tpl} must use dynamic ws:/wss:")
            self.assertIn("const MAX_SEGMENTS = 200;", html, f"{tpl} must define MAX_SEGMENTS = 200")
            self.assertIn("listEl.children.length > MAX_SEGMENTS", html, f"{tpl} must enforce rolling DOM cap")

        with open("core/stt/runpod_engine.py", "r", encoding="utf-8") as f:
            rp_src = f.read()
        self.assertNotIn("graphql?api_key=", rp_src, "GraphQL calls must use Authorization: Bearer header, not ?api_key= query param")


if __name__ == "__main__":
    unittest.main()
