"""Tests for 3 default direct target languages (EN, RU, FA) and selectable back-translation source."""

import asyncio
import importlib
import json
import os
import sys
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from core.engine import TranscriptionEngine


def _load_runpod_server_stub():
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


class TestThreeDirectTargetsAndBackTransSource(unittest.TestCase):
    """Verify EN/RU/FA direct translation defaults and selectable back_trans_source routing."""

    def test_engine_defaults_and_back_trans_source_update(self):
        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in (
                "TARGET_LANG_1", "TARGET_LANG_2", "TARGET_LANG_3", "TARGET_LANG_4",
                "ENABLE_TRANS_3", "ENABLE_TRANS_4", "BACK_TRANS_SOURCE",
            )
        }
        clean_env["PIPELINE_MODE"] = "runpod"
        with patch.dict(os.environ, clean_env, clear=True):
            engine = TranscriptionEngine(broadcast_callback=AsyncMock())
            self.assertEqual(engine.target_lang_1, "en")
            self.assertEqual(engine.target_lang_2, "ru")
            self.assertEqual(engine.target_lang_3, "fa")
            self.assertTrue(engine.enable_trans_3)
            self.assertFalse(engine.enable_trans_4)
            self.assertEqual(engine.back_trans_source, "trans1")
            self.assertEqual(engine.get_telemetry_snapshot()["back_trans_source"], "trans1")

            # Valid update marks config_dirty
            engine.stt_engine.config_dirty = False
            engine.update_config({"back_trans_source": "trans3", "enable_trans_4": True})
            self.assertEqual(engine.back_trans_source, "trans3")
            self.assertTrue(engine.enable_trans_4)
            self.assertTrue(engine.stt_engine.config_dirty)

            # Invalid value is ignored
            engine.update_config({"back_trans_source": "invalid_col"})
            self.assertEqual(engine.back_trans_source, "trans3")

    def test_runpod_server_three_direct_targets_and_selectable_back_translation(self):
        """runpod_server translates EN/RU/FA directly with prev_ctx and routes trans4 from selected source."""
        for back_src, expected_back_from_lang in (("trans1", "en"), ("trans2", "ru"), ("trans3", "fa")):
            with self.subTest(back_trans_source=back_src):
                mod, ws_disconnect_cls = _load_runpod_server_stub()

                class FakeSeg:
                    def __init__(self, text):
                        self.text = text

                transcripts = iter(["Eerste zin.", "Tweede zin."])
                mod.model.transcribe = MagicMock(side_effect=lambda audio_np, **kw: ([FakeSeg(next(transcripts))], MagicMock()))

                calls = []

                async def fake_translate(text, target_lang, source_lang, prev_context=""):
                    calls.append((text, target_lang, source_lang, prev_context))
                    return f"[{source_lang}->{target_lang}:{text}]"

                mod.translate_text = fake_translate

                incoming = [
                    {
                        "text": json.dumps({
                            "action": "config",
                            "source_lang": "nl",
                            "target_lang_1": "en",
                            "target_lang_2": "ru",
                            "target_lang_3": "fa",
                            "target_lang_4": "nl",
                            "enable_trans_3": True,
                            "enable_trans_4": True,
                            "back_trans_source": back_src,
                        })
                    },
                    {"text": json.dumps({"action": "audio_meta", "seg_id": "seg_1", "status": "final"})},
                    {"bytes": b"\x00\x00\x00\x00" * 160},
                    {"text": json.dumps({"action": "audio_meta", "seg_id": "seg_2", "status": "final"})},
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

                # All 3 direct columns emitted for seg_2
                seg2_msgs = [m for m in sent if m.get("id") == "seg_2"]
                self.assertTrue(any("col2_text" in m for m in seg2_msgs), "Missing col2_text (EN)")
                self.assertTrue(any("col3_text" in m for m in seg2_msgs), "Missing col3_text (RU)")
                self.assertTrue(any("col4_text" in m for m in seg2_msgs), "Missing col4_text (FA)")
                self.assertTrue(any("col5_text" in m for m in seg2_msgs), "Missing col5_text (Back-trans)")

                # Verify all 3 direct translations for seg_2 came from "nl" with prev_context="Eerste zin."
                direct_seg2 = [c for c in calls if c[0] == "Tweede zin." and c[2] == "nl"]
                self.assertEqual({c[1] for c in direct_seg2}, {"en", "ru", "fa"})
                for c in direct_seg2:
                    self.assertEqual(c[3], "Eerste zin.")

                # Verify back-translation came ONLY from expected_back_from_lang with empty prev_context
                back_calls = [c for c in calls if c[1] == "nl"]
                self.assertEqual(len(back_calls), 2)
                for bc in back_calls:
                    self.assertEqual(bc[2], expected_back_from_lang)
                    self.assertEqual(bc[3], "")

    def test_templates_default_farsi_rtl_and_back_trans_source_selector(self):
        with open("templates/index.html", "r", encoding="utf-8") as f:
            idx_html = f.read()
        with open("templates/viewer.html", "r", encoding="utf-8") as f:
            vwr_html = f.read()

        self.assertIn('<option value="fa" selected>Farsi (فارسی)</option>', idx_html)
        self.assertIn('id="back-trans-source"', idx_html)
        self.assertIn("back_trans_source:", idx_html)
        self.assertIn("clean.startsWith('fa') || clean.startsWith('ar')", idx_html)
        self.assertIn("listEl.dir = isRtl ? 'rtl' : 'ltr';", idx_html)

        self.assertIn("let serverEnabled = { trans3: true, trans4: false };", vwr_html)
        self.assertIn("clean.startsWith('fa') || clean.startsWith('ar')", vwr_html)
        self.assertIn("listEl.dir = isRtl ? 'rtl' : 'ltr';", vwr_html)


if __name__ == "__main__":
    unittest.main()
