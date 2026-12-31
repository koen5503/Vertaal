"""Unit and integration tests for Fase 1 quality improvements (Spec 1A, 1B, 2, 3)."""

import asyncio
import importlib
import json
import os
import sys
import threading
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from core.engine import TranscriptionEngine
from core.glossary import (
    MAX_GLOSSARY_CHARS,
    deduplicate_against_base,
    extract_glossary_fallback,
    extract_text_from_pdf_bytes,
    merge_glossary_text,
    parse_glossary_terms,
    truncate_glossary_text,
)
from core.translation import build_translation_system_prompt


def _load_runpod_server_for_fase1():
    """Import runpod_server hermetically with lightweight stubs."""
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

    _orig_thread_start = threading.Thread.start

    def _safe_thread_start(thread_self):
        target = getattr(thread_self, "_target", None)
        if getattr(target, "__name__", "") == "auto_shutdown":
            return None
        return _orig_thread_start(thread_self)

    patched_modules = {
        "faster_whisper": fake_fw,
        "ollama": fake_ollama,
        "fastapi": fake_fastapi,
        "uvicorn": fake_uvicorn,
    }
    with patch.dict(sys.modules, patched_modules), \
         patch("urllib.request.urlopen", return_value=fake_resp), \
         patch("threading.Thread.start", autospec=True, side_effect=_safe_thread_start):
        if "runpod_server" in sys.modules:
            del sys.modules["runpod_server"]
        mod = importlib.import_module("runpod_server")
    return mod, _FakeWebSocketDisconnect


class TestFase1QualityImprovements(unittest.TestCase):
    """Tests for Spec 1A (SpGlos), Spec 1B (Liturgy Glossary), Spec 2 (Untranslated Retry), Spec 3 (RU Prayer & Idioms)."""

    # ------------------------------------------------------------------
    # Spec 1A & 1B: SpGlos.txt, Glossary Fallback, PDF, & 620-char Guard
    # ------------------------------------------------------------------
    def test_spglos_fase1a_budget_and_terms(self):
        """SpGlos.txt has 38 deduplicated terms, <= 420 chars, includes collectes & gaat voor, and leaves room under 620 chars."""
        with open("SpGlos.txt", "r", encoding="utf-8") as f:
            raw = f.read().strip()
        entries = [e.strip() for e in raw.split(",") if e.strip()]
        self.assertEqual(len(entries), 38)
        self.assertLessEqual(len(raw), 420)
        self.assertEqual(len(entries), len({e.lower() for e in entries}))
        self.assertNotIn("lijden", {e.lower() for e in entries})
        for expected in (
            "Sela", "Israël", "David", "Heere", "Verlosser", "Schepper", "vergeving",
            "diaconie", "kindernevendienst", "Immanuël", "Jeruzalem", "Advent",
            "collecte", "collectes", "gaat voor",
        ):
            self.assertIn(expected, entries)

    def test_glossary_fallback_deduplication_and_budget(self):
        """Local fallback extracts proper names & rare terms, deduplicates against SpGlos.txt, and respects 620-char cap."""
        with open("SpGlos.txt", "r", encoding="utf-8") as f:
            base_glos = f.read().strip()

        liturgy = (
            "Welkom in de Schootse Kerk om 10:00 uur.\n"
            "Voorganger: ds. Van der Ham\n"
            "Schriftlezing: Johannes 1:19-29 over Johannes de Doper bij Bethanië aan de Jordaan.\n"
            "Thema: Zie het Lam van God\n"
            "De priesters en Levieten en Farizeeën vroegen of hij Elia was.\n"
            "Collecte voor de diaconie en de Oudjaarsavond.\n"
            "Psalm 23 vers 1. Amen."
        )
        terms = extract_glossary_fallback(liturgy, base_glossary_text=base_glos, max_terms=12)
        self.assertTrue(len(terms) >= 4, f"Expected >= 4 fallback terms, got {terms}")
        self.assertLessEqual(len(terms), 12)
        low_terms = {t.lower() for t in terms}
        # Noise, songbook abbreviations, and base glossary terms must be excluded
        for excluded in ("welkom", "collecte", "psalm", "amen", "diaconie", "johannes", "schootse kerk"):
            self.assertNotIn(excluded, low_terms)

        # Songbook abbreviations must be filtered by both deduplicate_against_base and extract_glossary_fallback
        songbook_filtered = deduplicate_against_base(
            ["LvdK", "KOPW", "OPW", "DNP", "Ps", "HH", "LB", "Gz", "NGB", "WK", "Bethanië"],
            base_glossary_text=base_glos,
            max_terms=15,
        )
        self.assertEqual(songbook_filtered, ["Bethanië"])

        songbook_liturgy = (
            "Zingen: LvdK 416, KOPW 12, OPW 687, DNP 121, Ps 23, HH 42, LB 301, Gz 15, NGB 1, WK 8.\n"
            "Voorganger: ds. Van der Ham over Bethanië."
        )
        fb_songbook = extract_glossary_fallback(songbook_liturgy, base_glossary_text=base_glos, max_terms=12)
        fb_low = {t.lower() for t in fb_songbook}
        for abbr in ("lvdk", "kopw", "opw", "dnp", "ps", "hh", "lb", "gz", "ngb", "wk"):
            self.assertNotIn(abbr, fb_low, f"Songbook abbreviation '{abbr}' must not leak into fallback terms: {fb_songbook}")
        # Key liturgy proper names must be extracted
        self.assertTrue(
            any("van der ham" in t.lower() for t in terms),
            f"Expected 'Van der Ham' in fallback terms: {terms}",
        )
        self.assertTrue(
            any("bethanië" in t.lower() or "jordaan" in t.lower() or "lam van god" in t.lower() for t in terms),
            f"Expected key biblical/theme term in fallback terms: {terms}",
        )

        # Merge & hard 620-char budget guard
        huge_extra = [f"BijzondereTerm{i}LangWoord" for i in range(40)]
        merged_text, merged_phrases = merge_glossary_text(base_glos, huge_extra, max_chars=MAX_GLOSSARY_CHARS)
        self.assertLessEqual(len(merged_text), MAX_GLOSSARY_CHARS)
        self.assertFalse(merged_text.endswith(","))
        self.assertGreater(len(merged_phrases), 36)

        # Standalone truncation guard
        trunc = truncate_glossary_text(", ".join(f"Woord{i}" for i in range(200)), max_chars=620)
        self.assertLessEqual(len(trunc), 620)

    def test_pdf_extraction_real_file_or_clean_missing_pypdf_error(self):
        """PDF extraction works on real 27-12-2026-10-00.pdf if pypdf is installed, and gives a clean error if missing."""
        pdf_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "27-12-2026-10-00.pdf")
        try:
            import pypdf  # noqa: F401
            has_pypdf = True
        except ImportError:
            has_pypdf = False

        if has_pypdf and os.path.exists(pdf_path):
            with open(pdf_path, "rb") as f:
                text = extract_text_from_pdf_bytes(f.read())
            self.assertGreater(len(text), 100)
            fallback_terms = extract_glossary_fallback(text, max_terms=12)
            self.assertGreater(len(fallback_terms), 0)
        else:
            # Verify clean RuntimeError when pypdf is unavailable
            with patch.dict(sys.modules, {"pypdf": None}):
                with self.assertRaises(RuntimeError) as ctx:
                    extract_text_from_pdf_bytes(b"%PDF-1.4 fake")
                self.assertIn("pypdf", str(ctx.exception))

            # Verify PdfReader happy path with lightweight stub
            fake_pypdf = types.ModuleType("pypdf")
            fake_page = MagicMock()
            fake_page.extract_text.return_value = "Voorganger: ds. Van der Ham\nThema: Zie het Lam van God"
            fake_reader = MagicMock()
            fake_reader.pages = [fake_page]
            fake_pypdf.PdfReader = MagicMock(return_value=fake_reader)
            with patch.dict(sys.modules, {"pypdf": fake_pypdf}):
                extracted = extract_text_from_pdf_bytes(b"%PDF-1.4 stub")
            self.assertIn("Van der Ham", extracted)
            self.assertIn("Lam van God", extracted)

    def test_runpod_server_extract_glossary_endpoint_and_620_char_cap(self):
        """POST /extract-glossary uses gemma3:12b with deduplication, falls back on error, and initial_prompt caps glossary_text to 620 chars."""
        mod, ws_disconnect_cls = _load_runpod_server_for_fase1()
        base_glos = "Here Jezus, Johannes, diaconie"

        # 1. Ollama success path
        captured_system_prompts = []

        async def fake_chat_ok(model, messages, options=None, keep_alive=None):
            self.assertEqual(options["temperature"], 0.0)
            captured_system_prompts.append(messages[0]["content"])
            return {
                "message": {
                    "content": "Van der Ham, Lam van God, Johannes de Doper, Bethanië, Jordaan, Elia, Johannes, Welkom, Collecte"
                }
            }

        mod.client = MagicMock()
        mod.client.chat = fake_chat_ok
        res_ok = asyncio.run(mod.api_extract_glossary({
            "liturgy_text": "Voorganger: ds. Van der Ham. Schriftlezing: Johannes 1:19-29. Thema: Lam van God.",
            "base_glossary": base_glos,
            "max_terms": 15,
        }))
        self.assertEqual(len(captured_system_prompts), 1)
        sys_prompt = captured_system_prompts[0]
        self.assertIn("Verzin of kopieer NOOIT", sys_prompt)
        self.assertIn("liedbundel-afkortingen", sys_prompt)
        self.assertIn("datums", sys_prompt)
        for forbidden_example in (
            "Van der Ham", "Arie van Vught", "Kefas", "Izaäk",
            "Oudjaarsavond", "Bethanië", "Farizeeën", "Grote Verzoendag",
            "Lam van God", "Jordaan", "Elia", "Levieten", "Johannes 1:19-29", "1 Korinthe 15",
        ):
            self.assertNotIn(
                forbidden_example,
                sys_prompt,
                f"Forbidden hardcoded example '{forbidden_example}' must not appear in /extract-glossary system_prompt",
            )
        self.assertEqual(res_ok["status"], "ok")
        self.assertEqual(res_ok["source"], "ollama")
        self.assertIn("Van der Ham", res_ok["terms"])
        self.assertIn("Lam van God", res_ok["terms"])
        self.assertIn("Bethanië", res_ok["terms"])
        # Base glossary and liturgy noise must be filtered out
        self.assertNotIn("Johannes", res_ok["terms"])
        self.assertNotIn("Welkom", res_ok["terms"])
        self.assertNotIn("Collecte", res_ok["terms"])

        # 2. Ollama failure -> local fallback
        async def fake_chat_fail(**kwargs):
            raise RuntimeError("Ollama offline")

        mod.client.chat = fake_chat_fail
        res_fb = asyncio.run(mod.api_extract_glossary({
            "liturgy_text": "Voorganger: ds. Van der Ham\nLezing over Bethanië en de Jordaan en Levieten.",
            "base_glossary": base_glos,
            "max_terms": 15,
        }))
        self.assertEqual(res_fb["status"], "ok")
        self.assertEqual(res_fb["source"], "fallback")
        self.assertTrue(len(res_fb["terms"]) >= 1)

        # 3. Hard 620-char cap on glossary_text in initial_prompt (combined with 300-char last_transcript <= 921 chars)
        captured_prompts = []

        class FakeSeg:
            def __init__(self, text):
                self.text = text

        def fake_transcribe(audio_np, **kwargs):
            captured_prompts.append(kwargs.get("initial_prompt", ""))
            return [FakeSeg("Dit is een testzin voor de kerkdienst vandaag.")], MagicMock()

        mod.model.transcribe = MagicMock(side_effect=fake_transcribe)
        mod.translate_text = AsyncMock(return_value="This is a test sentence.")

        oversized_glossary = ", ".join(f"KerkTermNummer{i}" for i in range(100))
        self.assertGreater(len(oversized_glossary), 1000)

        incoming = [
            {
                "text": json.dumps({
                    "action": "config",
                    "source_lang": "nl",
                    "target_lang_1": "en",
                    "target_lang_2": "",
                    "enable_trans_3": False,
                    "enable_trans_4": False,
                    "glossary_text": oversized_glossary,
                    "glossary_phrases": [],
                })
            },
            {"text": json.dumps({"action": "audio_meta", "seg_id": "seg_cap_1", "status": "final"})},
            {"bytes": b"\x00\x00\x00\x00" * 160},
            {"text": json.dumps({"action": "audio_meta", "seg_id": "seg_cap_2", "status": "final"})},
            {"bytes": b"\x00\x00\x00\x00" * 160},
        ]

        class MockWS:
            async def accept(self):
                pass

            async def receive(self):
                if incoming:
                    return incoming.pop(0)
                raise ws_disconnect_cls()

            async def send_json(self, msg):
                pass

        asyncio.run(mod.websocket_endpoint(MockWS()))
        self.assertEqual(len(captured_prompts), 2)
        self.assertLessEqual(len(captured_prompts[0]), 620)
        self.assertLessEqual(len(captured_prompts[1]), 620 + 1 + 300)

    def test_engine_automatic_liturgy_upgrade_on_pod_connect(self):
        """Uploading liturgy while pod is booting activates fallback, then auto-upgrades via RunPod on connect."""
        broadcasts = []

        async def mock_broadcast(msg):
            broadcasts.append(msg)

        with patch.dict(os.environ, {"PIPELINE_MODE": "runpod"}):
            engine = TranscriptionEngine(mock_broadcast)

        # Simulate pod offline initially
        engine.stt_engine.extract_glossary_from_pod = AsyncMock(return_value=None)
        st1 = asyncio.run(engine.process_liturgy("Voorganger: ds. Van der Ham. Thema: Zie het Lam van God.", filename="dienst.pdf"))
        self.assertEqual(st1["source"], "fallback")
        self.assertTrue(st1["pending_pod_extraction"])
        self.assertTrue(engine.stt_engine.config_dirty)
        self.assertGreater(st1["count"], 0)

        # Simulate pod coming online and _sync_pending_liturgy_on_connect running
        engine.stt_engine.config_dirty = False
        engine.stt_engine.extract_glossary_from_pod = AsyncMock(return_value=["Van der Ham", "Lam van God", "Bethanië", "Jordaan"])
        asyncio.run(engine.stt_engine._sync_pending_liturgy_on_connect())
        st2 = engine.get_liturgy_status()
        self.assertEqual(st2["source"], "ollama")
        self.assertFalse(st2["pending_pod_extraction"])
        self.assertTrue(engine.stt_engine.config_dirty)
        self.assertEqual(st2["terms"], ["Van der Ham", "Lam van God", "Bethanië", "Jordaan"])
        self.assertIn("Bethanië", engine.glossary_text)
        self.assertLessEqual(len(engine.glossary_text), 620)

    def test_index_html_contains_compact_liturgy_controls(self):
        """templates/index.html exposes compact PDF button, + Liturgie toggle, and active terms badge."""
        with open("templates/index.html", "r", encoding="utf-8") as f:
            html = f.read()
        self.assertIn("📄 Liturgie PDF", html)
        self.assertIn("+ Liturgie", html)
        self.assertIn("termen actief", html)
        self.assertIn("/api/liturgy/upload", html)
        self.assertIn("/api/liturgy/terms", html)
        self.assertIn("/api/liturgy/status", html)

    # ------------------------------------------------------------------
    # Spec 2: NL-in-EN Untranslated-Text Retry-Check
    # ------------------------------------------------------------------
    def test_looks_untranslated_detection_and_zero_false_positives(self):
        """_looks_untranslated catches real Dutch leaks in EN while allowing normal EN/RU/FA/NL outputs."""
        mod, _ = _load_runpod_server_for_fase1()
        fn = mod._looks_untranslated

        # Real failure cases from dienst261227.txt
        self.assertTrue(fn(
            "Al zou heel de wereld behouden moeten worden door de genade van God",
            "Al zou heel de wereld behouden moeten worden door de genade van God",
            "en",
        ))
        self.assertTrue(fn(
            "Men altijd bidden moet en niet verslappen in het geloof",
            "Men altijd bidden moet and not lose heart in faith",
            "en",
        ))
        self.assertTrue(fn(
            "Dat niet alleen maar ook voor de hele wereld behouden worden",
            "That het een van dat niet maar zijn voor de wereld",
            "en",
        ))

        # Zero false positives on normal English, Russian, Farsi, short utterances, and NL target
        self.assertFalse(fn(
            "Al zou heel de wereld behouden moeten worden door de genade van God",
            "Even if the whole world had to be saved by the grace of God",
            "en",
        ))
        self.assertFalse(fn(
            "Men altijd bidden moet en niet verslappen in het geloof",
            "One must always pray and not lose heart in faith",
            "en",
        ))
        self.assertFalse(fn(
            "Al zou heel de wereld behouden moeten worden door de genade van God",
            "Даже если весь мир должен быть спасён благодатью Божьей",
            "ru",
        ))
        self.assertFalse(fn(
            "Al zou heel de wereld behouden moeten worden door de genade van God",
            "حتی اگر تمام جهان باید با فیض خدا نجات یابد",
            "fa",
        ))
        # Short < 5 words must not trigger
        self.assertFalse(fn("Amen en vrede", "Amen en vrede", "en"))
        # Target language Dutch must not trigger
        self.assertFalse(fn(
            "Al zou heel de wereld behouden moeten worden",
            "Al zou heel de wereld behouden moeten worden",
            "nl",
        ))

    def test_translate_text_retries_on_untranslated_dutch_in_english(self):
        """translate_text triggers 1x retry with temperature=0.2 and explicit instruction when NL leaks into EN."""
        mod, _ = _load_runpod_server_for_fase1()
        calls = []

        async def fake_chat(model, messages, options=None, keep_alive=None):
            calls.append({"messages": messages, "options": options})
            if len(calls) == 1:
                return {"message": {"content": "Al zou heel de wereld behouden moeten worden door God."}}
            return {"message": {"content": "Even if the whole world were to be saved by God."}}

        mod.client = MagicMock()
        mod.client.chat = fake_chat
        mod.ollama_ready = True

        result = asyncio.run(mod.translate_text(
            "Al zou heel de wereld behouden moeten worden door God.",
            "en",
            "nl",
        ))
        self.assertEqual(result, "Even if the whole world were to be saved by God.")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["options"]["temperature"], 0)
        self.assertEqual(calls[1]["options"]["temperature"], 0.2)
        self.assertIn("CRITICAL: Your previous output still contained Dutch.", calls[1]["messages"][1]["content"])
        self.assertIn("Translate EVERY Dutch word into natural English now.", calls[1]["messages"][1]["content"])

    # ------------------------------------------------------------------
    # Spec 3: Russian Prayer Register (Ты) & Church Idioms
    # ------------------------------------------------------------------
    def test_prompt_contains_ru_prayer_few_shots_and_church_idioms(self):
        """System prompt includes RU prayer few-shot examples (Ты, no Хотите ли Вы) and voorgaan/voederbak rules."""
        for target in ("English", "Russian"):
            prompt = build_translation_system_prompt("Dutch", target)
            self.assertNotIn("literal", prompt.lower())
            self.assertIn("Верный Боже, утешь и сохрани нас.", prompt)
            self.assertIn("Останови эту агрессию и даруй мир.", prompt)
            self.assertIn("Хотите ли Вы", prompt)
            self.assertIn("voorgaan", prompt)
            self.assertIn("lead the service", prompt)
            self.assertIn("вести богослужение", prompt)
            self.assertIn("voederbak", prompt)
            self.assertIn("manger", prompt)
            self.assertIn("ясли", prompt)

    def test_runpod_engine_imports_any_and_ensure_template_http_ports_succeeds(self):
        """Regression test: core.stt.runpod_engine imports typing.Any so ensure_template_http_ports works on Python 3.11/3.12."""
        import core.stt.runpod_engine as runpod_mod

        self.assertTrue(hasattr(runpod_mod, "Any"), "core.stt.runpod_engine must import Any from typing")
        stt = runpod_mod.RunPodSTTEngine(engine=MagicMock())
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "id": "tmpl-any-check",
            "ports": ["8000/http"],
            "disk": 40,
        }
        with patch.object(runpod_mod, "_runpod_request", return_value=mock_resp) as mock_req:
            ok = stt.ensure_template_http_ports("fake-key", "tmpl-any-check")
        self.assertTrue(ok)
        mock_req.assert_called_once()


if __name__ == "__main__":
    unittest.main()
