"""Comprehensive unit and simulation tests for Phase 1 (Translation Quality & Gemma 3 12B)
and Phase 2 (Critical Runtime & UI Bugs H1-H6)."""

import asyncio
import importlib
import json
import os
import re
import sys
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from core.audio import evaluate_chunk_ceiling
from core.engine import TranscriptionEngine
from core.stt.runpod_engine import RunPodSTTEngine, condense_runpod_logs
from core.translation import (
    Translator,
    _trim_prev_context,
    build_translation_system_prompt,
    build_translation_user_message,
    clean_translation_meta,
    compute_num_predict,
    is_expansion_anomaly,
)


def _load_runpod_server_module():
    """Import runpod_server with lightweight mocked GPU/Whisper/Ollama/FastAPI dependencies."""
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

    env_clean = {k: v for k, v in os.environ.items() if k != "OLLAMA_MODEL"}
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

    with patch.dict(os.environ, env_clean, clear=True), \
         patch.dict(sys.modules, patched_modules), \
         patch("urllib.request.urlopen", return_value=fake_resp), \
         patch("threading.Thread.start", autospec=True, side_effect=_safe_thread_start):
        if "runpod_server" in sys.modules:
            del sys.modules["runpod_server"]
        mod = importlib.import_module("runpod_server")
    return mod, _FakeWebSocketDisconnect


class TestPhase1TranslationQuality(unittest.TestCase):
    """Tests for centralized translation prompting, sliding context, num_predict, and anti-completion guards."""

    def test_build_translation_system_prompt_contains_all_directives(self):
        prompt = build_translation_system_prompt("Dutch", "English")
        self.assertIn("Dutch", prompt)
        self.assertIn("English", prompt)
        self.assertIn("ANTI-COMPLETION", prompt)
        self.assertIn("Johannes 3 vers 16", prompt)
        self.assertIn("LEADING & TRAILING FRAGMENTS", prompt)
        self.assertIn("om jou of mij draait.", prompt)
        self.assertIn("CONTEXT USAGE", prompt)
        self.assertIn("READ-ONLY BACKGROUND", prompt)
        self.assertIn("GRAMMATICAL ROLES & VOICE", prompt)
        self.assertIn("je God niet meer in de weg zit", prompt)
        self.assertIn("without omissions", prompt)
        self.assertIn("omit proper names", prompt)
        self.assertIn("biblical figures (e.g. David, Jesus, Moses, Paul)", prompt)

        # No "literally" or "literal" anywhere in the system prompt
        self.assertNotIn("literally", prompt.lower())
        self.assertNotIn("literal", prompt.lower())

        # New directives: idiomatic target language, Dutch V2 inversion & declarative-vs-question guard,
        # consistent church register, and standard biblical terminology & names
        self.assertIn("De Heer wil ik dienen", prompt)
        self.assertIn("Zal zij bij het kruis staan", prompt)
        self.assertIn("Is er een kleine, jonge, kwetsbare dame", prompt)
        self.assertIn("NATURAL IDIOMATIC TARGET LANGUAGE", prompt)
        self.assertIn("huisje, boompje, beestje", prompt)
        self.assertIn("CONSISTENT CHURCH REGISTER", prompt)
        self.assertIn("вы", prompt)
        self.assertIn("ваш", prompt)
        self.assertIn("ты", prompt)
        self.assertIn("شما", prompt)
        self.assertIn("تو", prompt)
        self.assertIn("STANDARD BIBLICAL TERMINOLOGY & NAMES", prompt)
        for term in ("Mary", "Gabriel", "Congregation", "Мария", "Гавриил", "служение", "مریم", "جبرئیل", "محصول"):
            self.assertIn(term, prompt, f"Expected biblical/church term '{term}' in system prompt")

        # Prayer petitions, false-friend idioms, local proper names, Russian prayer vs congregation register, and Russian preposition guard
        for target_lang in ("English", "Russian"):
            p = build_translation_system_prompt("Dutch", target_lang)
            self.assertNotIn("literal", p.lower())
            self.assertIn("Wilt u", p)
            self.assertIn("Schootskwartier", p)
            self.assertIn("Schootse Kerk", p)
            self.assertIn("iemand aanschieten", p)
            self.assertIn("Ты", p)
            self.assertIn("вы", p)
            self.assertIn("беременная от Иисуса", p)

        # Short context appended to system prompt
        prompt_ctx = build_translation_system_prompt("Dutch", "English", prev_context="Het gaat er niet om dat het")
        self.assertIn('READ-ONLY BACKGROUND (previous context — DO NOT translate or repeat this in your output): "Het gaat er niet om dat het"', prompt_ctx)
        self.assertNotIn("literal", prompt_ctx.lower())

        # Long context > 380 chars trims cleanly at word boundary in system prompt
        long_ctx = " ".join(f"woord{i}" for i in range(100))
        self.assertGreater(len(long_ctx), 380)
        prompt_long = build_translation_system_prompt("Dutch", "English", prev_context=long_ctx)
        m = re.search(r'READ-ONLY BACKGROUND \(previous context — DO NOT translate or repeat this in your output\): "(.*)"$', prompt_long)
        self.assertIsNotNone(m)
        ctx_out = m.group(1)
        self.assertLessEqual(len(ctx_out), 380)
        self.assertGreater(len(ctx_out), 300)
        self.assertTrue(ctx_out.endswith("woord99"))
        first_token = ctx_out.split()[0]
        self.assertTrue(first_token.startswith("woord"), f"Expected whole word boundary, got '{first_token}'")

    def test_trim_prev_context_default_380_word_boundary(self):
        """_trim_prev_context trims cleanly at word boundaries using default max_chars=380."""
        short = "Korte vorige zin."
        self.assertEqual(_trim_prev_context(short), short)

        long_ctx = " ".join(f"segment{i}" for i in range(80))
        self.assertGreater(len(long_ctx), 380)
        trimmed = _trim_prev_context(long_ctx)
        self.assertLessEqual(len(trimmed), 380)
        self.assertGreater(len(trimmed), 300)
        self.assertTrue(trimmed.endswith("segment79"))
        self.assertTrue(trimmed.split()[0].startswith("segment"))

    def test_no_literal_in_retry_prompts(self):
        """Neither 'literally' nor 'literal' appears in retry prompts of core/translation.py or runpod_server.py."""
        for path in ("core/translation.py", "runpod_server.py"):
            with open(path, "r", encoding="utf-8") as f:
                src = f.read()
            self.assertIn("Translate ONLY the spoken content in <text>.", src, f"{path} missing updated retry prompt")
            self.assertNotIn("Translate ONLY the literal words in <text>.", src, f"{path} still has 'literal' retry prompt")

    def test_build_translation_user_message_formatting_and_trimming(self):
        # User message always contains strictly <text>...</text> (context lives in system prompt)
        self.assertEqual(build_translation_user_message("Hallo wereld."), "<text>Hallo wereld.</text>")
        self.assertEqual(build_translation_user_message("Hallo wereld.", "   "), "<text>Hallo wereld.</text>")
        self.assertEqual(
            build_translation_user_message("om jou of mij draait.", "Het gaat er niet om dat het"),
            "<text>om jou of mij draait.</text>",
        )

    def test_compute_num_predict_latin_and_non_latin(self):
        # Short Latin
        self.assertEqual(compute_num_predict("Amen.", "en"), 48)
        # Medium Latin (20 words -> int(20*3.5)+24 = 94)
        src_20 = " ".join(["woord"] * 20)
        self.assertEqual(compute_num_predict(src_20, "en"), 94)
        # Short Non-Latin (Russian)
        self.assertEqual(compute_num_predict("Amen.", "ru"), 64)
        # Medium Non-Latin (20 words -> int(20*5.0)+32 = 132)
        self.assertEqual(compute_num_predict(src_20, "ru"), 132)
        self.assertEqual(compute_num_predict(src_20, "fa-IR"), 132)
        # Upper clamp at 512
        huge = " ".join(["woord"] * 300)
        self.assertEqual(compute_num_predict(huge, "en"), 512)
        self.assertEqual(compute_num_predict(huge, "ru"), 512)

    def test_is_expansion_anomaly_detection(self):
        self.assertFalse(is_expansion_anomaly("", "anything", "en"))
        self.assertFalse(is_expansion_anomaly("Johannes 3 vers 16.", "", "en"))
        # Faithful short translation -> False
        self.assertFalse(is_expansion_anomaly("Johannes 3 vers 16.", "John 3 verse 16.", "en"))
        # Runaway Bible-verse completion -> True
        hallucinated = (
            "John 3 verse 16: For God so loved the world that he gave his one and only Son, "
            "that whoever believes in him shall not perish but have eternal life."
        )
        self.assertTrue(is_expansion_anomaly("Johannes 3 vers 16.", hallucinated, "en"))
        # Non-Latin script allows slightly higher char ratio (3.2 vs 2.6)
        src = "Wij danken U Heer voor uw genade en vrede."  # 42 chars, 9 words
        # 125 chars (< 140) and 15 words (< 22) -> False
        trans_ru_ok = "Мы благодарим Тебя Господь за Твою благодать и мир в наших сердцах сегодня."
        self.assertFalse(is_expansion_anomaly(src, trans_ru_ok, "ru"))

    def test_clean_translation_meta_strips_context_and_text_tags(self):
        raw = "<context>Vorige zin\n\nmet witregel</context>\n\n<text>This is the real translation.</text>"
        self.assertEqual(clean_translation_meta(raw), "This is the real translation.")

        raw_case = "<CONTEXT>Old</CONTEXT>\n<TEXT>Hello world.</TEXT>"
        self.assertEqual(clean_translation_meta(raw_case), "Hello world.")

        # Preserves existing meta stripping
        raw_meta = "<text>Over. Note: without more context this could mean several things.</text>"
        self.assertEqual(clean_translation_meta(raw_meta), "Over.")

        # Multi-paragraph legitimate translation is preserved and joined with a space
        multi_legit = "First sentence here.\n\nSecond sentence continues the thought."
        self.assertEqual(clean_translation_meta(multi_legit), "First sentence here. Second sentence continues the thought.")

        # Multi-paragraph with trailing disclaimer drops only the disclaimer paragraph
        multi_with_note = "First sentence here.\n\nNote: This is a literal translation without full context."
        self.assertEqual(clean_translation_meta(multi_with_note), "First sentence here.")

    def test_evaluate_chunk_ceiling_soft_and_hard_boundaries(self):
        """evaluate_chunk_ceiling enforces 23.0s + 90ms soft ceiling and 26.5s hard ceiling."""
        self.assertEqual(evaluate_chunk_ceiling(22.9, 90, 25.0), (False, False))
        self.assertEqual(evaluate_chunk_ceiling(23.0, 60, 25.0), (False, False))
        self.assertEqual(evaluate_chunk_ceiling(23.0, 90, 25.0), (True, False))
        self.assertEqual(evaluate_chunk_ceiling(25.0, 0, 25.0), (False, False))
        self.assertEqual(evaluate_chunk_ceiling(26.5, 0, 25.0), (False, True))

    def test_clean_translation_meta_strips_truncated_closing_text_tags(self):
        """clean_translation_meta strips truncated </text closing tags on EN, RU, and FA outputs."""
        self.assertEqual(clean_translation_meta("Господь с вами.</text"), "Господь с вами.")
        self.assertEqual(clean_translation_meta("Господь с вами.</tex"), "Господь с вами.")
        self.assertEqual(clean_translation_meta("خداوند با شماست </"), "خداوند با شماست")
        self.assertEqual(clean_translation_meta("خداوند با شماست </te  "), "خداوند با شماست")
        self.assertEqual(clean_translation_meta("Peace be with you.</t"), "Peace be with you.")
        self.assertEqual(clean_translation_meta("Peace be with you.</TEXT  "), "Peace be with you.")
        # Clean text untouched
        self.assertEqual(clean_translation_meta("Peace be with you."), "Peace be with you.")
        self.assertEqual(clean_translation_meta("Господь с вами."), "Господь с вами.")
        self.assertEqual(clean_translation_meta("خداوند با شماست."), "خداوند با شماست.")

    def test_runpod_server_initial_prompt_caps_last_transcript_to_300_chars(self):
        """runpod_server caps last_transcript in Whisper initial_prompt to <= 300 chars while preserving full glossary."""
        mod, ws_disconnect_cls = _load_runpod_server_module()

        class FakeSeg:
            def __init__(self, text):
                self.text = text

        long_seg_1 = " ".join(f"preekwoord{i}" for i in range(80))
        self.assertGreater(len(long_seg_1), 900)
        glossary = "Here Jezus, Gabriël, de engel, Matteüs, Lucas"

        captured_prompts = []
        outputs = iter([long_seg_1, "Tweede korte zin over de engel en Matteüs."])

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
                    "glossary_text": glossary,
                    "glossary_phrases": ["Here Jezus", "Gabriël", "de engel", "Matteüs", "Lucas"],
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
                await asyncio.sleep(0.05)
                raise ws_disconnect_cls()

            async def send_json(self, payload):
                pass

        asyncio.run(mod.websocket_endpoint(MockWS()))

        self.assertEqual(len(captured_prompts), 2)
        for term in ("Here Jezus", "Gabriël", "de engel", "Matteüs", "Lucas"):
            self.assertIn(term, captured_prompts[0])
        second_prompt = captured_prompts[1]
        for term in ("Here Jezus", "Gabriël", "de engel", "Matteüs", "Lucas"):
            self.assertIn(term, second_prompt)
        # Dynamic prompt enforces <= 220 tokens total so long_seg_1 (>900 chars) is trimmed cleanly
        from core.glossary import MAX_WHISPER_PROMPT_TOKENS, count_prompt_tokens
        self.assertLessEqual(count_prompt_tokens(second_prompt), MAX_WHISPER_PROMPT_TOKENS)
        self.assertIn("preekwoord79", second_prompt)
        self.assertTrue(second_prompt.endswith("preekwoord79"))
        self.assertNotIn("preekwoord0 ", second_prompt)

    def test_translator_local_retries_strictly_on_bible_expansion_hallucination(self):
        calls = []

        class FakeAsyncClient:
            def __init__(self, host=None):
                self.host = host

            async def chat(self, model, messages, options=None, keep_alive=None):
                calls.append({"model": model, "messages": messages, "options": options, "keep_alive": keep_alive})
                if len(calls) == 1:
                    return {
                        "message": {
                            "content": (
                                "John 3 verse 16. For God so loved the world that he gave his one and only Son, "
                                "that whoever believes in him shall not perish but have eternal life."
                            )
                        }
                    }
                return {"message": {"content": "<text>John 3 verse 16.</text>"}}

        fake_ollama = types.ModuleType("ollama")
        fake_ollama.AsyncClient = FakeAsyncClient

        translator = Translator(pipeline_mode="local", source_lang="nl-NL", ollama_model="gemma3:12b")
        with patch.dict(sys.modules, {"ollama": fake_ollama}):
            result = asyncio.run(
                translator.translate_text_async(
                    "Johannes 3 vers 16.",
                    "en",
                    source_lang="nl-NL",
                    prev_context="We lezen samen uit het evangelie.",
                )
            )

        self.assertEqual(result, "John 3 verse 16.")
        self.assertEqual(len(calls), 2)
        # First call had context in system prompt (NOT user message) and num_ctx=2048
        self.assertIn('READ-ONLY BACKGROUND (previous context — DO NOT translate or repeat this in your output): "We lezen samen uit het evangelie."', calls[0]["messages"][0]["content"])
        self.assertEqual(calls[0]["messages"][1]["content"], "<text>Johannes 3 vers 16.</text>")
        self.assertEqual(calls[0]["options"]["num_ctx"], 2048)
        self.assertEqual(calls[0]["keep_alive"], -1)
        # Second call dropped context from system prompt, added CRITICAL reminder, and tightened num_predict
        self.assertNotIn("We lezen samen uit het evangelie.", calls[1]["messages"][0]["content"])
        self.assertEqual(calls[1]["messages"][1]["content"], "<text>Johannes 3 vers 16.</text>")
        self.assertIn("CRITICAL: Previous attempt expanded beyond source text.", calls[1]["messages"][0]["content"])
        self.assertNotIn("literal", calls[1]["messages"][0]["content"].lower())
        self.assertLess(calls[1]["options"]["num_predict"], calls[0]["options"]["num_predict"])

    def test_runpod_server_translate_text_retry_and_defaults(self):
        mod, _ = _load_runpod_server_module()
        self.assertEqual(mod.OLLAMA_MODEL, "gemma3:12b")

        calls = []

        async def fake_chat(model, messages, options=None, keep_alive=None):
            calls.append({"model": model, "messages": messages, "options": options, "keep_alive": keep_alive})
            if len(calls) == 1:
                return {
                    "message": {
                        "content": (
                            "Psalm 23: The Lord is my shepherd, I lack nothing. He makes me lie down in green pastures, "
                            "he leads me beside quiet waters, he refreshes my soul."
                        )
                    }
                }
            return {"message": {"content": "Psalm 23."}}

        mod.client = MagicMock()
        mod.client.chat = fake_chat

        res = asyncio.run(mod.translate_text("Psalm 23.", "en", "nl", prev_context="Laten we lezen uit"))
        self.assertEqual(res, "Psalm 23.")
        self.assertEqual(len(calls), 2)
        self.assertIn('READ-ONLY BACKGROUND (previous context — DO NOT translate or repeat this in your output): "Laten we lezen uit"', calls[0]["messages"][0]["content"])
        self.assertEqual(calls[0]["messages"][1]["content"], "<text>Psalm 23.</text>")
        self.assertEqual(calls[0]["options"]["num_ctx"], 2048)
        self.assertIs(calls[0]["options"]["use_mmap"], False)
        self.assertNotIn("Laten we lezen uit", calls[1]["messages"][0]["content"])
        self.assertEqual(calls[1]["messages"][1]["content"], "<text>Psalm 23.</text>")
        self.assertIn("CRITICAL: Previous attempt expanded beyond source text.", calls[1]["messages"][0]["content"])
        self.assertNotIn("literal", calls[1]["messages"][0]["content"].lower())
        self.assertIs(calls[1]["options"]["use_mmap"], False)

        # Verify warmup_ollama sends real translation system prompt, <text> user message, num_predict=16, use_mmap=False, and num_ctx=2048
        captured_req = {}

        def fake_urlopen(req, timeout=None):
            captured_req["body"] = json.loads(req.data.decode("utf-8"))
            resp = MagicMock()
            resp.status = 200
            resp.__enter__.return_value = resp
            resp.__exit__.return_value = False
            return resp

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            ok = mod.warmup_ollama("gemma3:12b", host="http://127.0.0.1:11434", max_retries=1)
        self.assertTrue(ok)
        self.assertEqual(captured_req["body"]["options"]["num_ctx"], 2048)
        self.assertEqual(captured_req["body"]["options"]["num_predict"], 16)
        self.assertIs(captured_req["body"]["options"]["use_mmap"], False)
        warmup_msgs = captured_req["body"]["messages"]
        self.assertEqual(len(warmup_msgs), 2)
        self.assertEqual(warmup_msgs[0]["role"], "system")
        self.assertEqual(warmup_msgs[0]["content"], build_translation_system_prompt("Dutch", "English"))
        self.assertEqual(warmup_msgs[1]["role"], "user")
        self.assertEqual(warmup_msgs[1]["content"], build_translation_user_message("Goedemorgen."))

    def test_condense_runpod_logs_recognizes_gemma3(self):
        stage, _ = condense_runpod_logs("Loaded gemma3:12b weights into cache")
        self.assertEqual(stage, "AI-modellen laden in GPU VRAM (large-v3 / aya-expanse)")

    def test_runpod_server_rolling_3_segment_prev_context(self):
        """websocket_endpoint passes a rolling 3-segment prev_ctx across 5 final segments, rolling out seg 1 on seg 5."""
        mod, ws_disconnect_cls = _load_runpod_server_module()

        class FakeSeg:
            def __init__(self, text):
                self.text = text

        seg_texts = [
            "Segment een begint.",
            "Segment twee gaat door.",
            "Segment drie vervolgt.",
            "Segment vier sluit aan.",
            "Segment vijf komt daarna.",
        ]
        transcripts = iter(seg_texts)
        mod.model.transcribe = MagicMock(side_effect=lambda audio_np, **kw: ([FakeSeg(next(transcripts))], MagicMock()))

        translate_calls = []

        async def fake_translate(text, target_lang, source_lang, prev_context=""):
            translate_calls.append((text, target_lang, source_lang, prev_context))
            return f"[{target_lang}:{text}]"

        mod.translate_text = fake_translate

        incoming = [
            {"text": json.dumps({
                "action": "config",
                "source_lang": "nl",
                "target_lang_1": "en",
                "target_lang_2": "",
                "target_lang_3": "",
                "target_lang_4": "nl",
                "enable_trans_3": False,
                "enable_trans_4": True,
                "back_trans_source": "trans1",
            })},
        ]
        for idx in range(1, 6):
            incoming.append({"text": json.dumps({"action": "audio_meta", "seg_id": f"seg_{idx}", "status": "final"})})
            incoming.append({"bytes": (b"\x00\x00\x00\x00" * 160)})

        class MockWebSocket:
            async def accept(self):
                pass

            async def receive(self):
                if incoming:
                    return incoming.pop(0)
                await asyncio.sleep(0.08)
                raise ws_disconnect_cls()

            async def send_json(self, payload):
                pass

        asyncio.run(mod.websocket_endpoint(MockWebSocket()))

        en_calls = [c for c in translate_calls if c[1] == "en"]
        back_calls = [c for c in translate_calls if c[1] == "nl"]
        self.assertEqual(len(en_calls), 5)
        self.assertEqual(en_calls[0][3], "")
        self.assertEqual(en_calls[1][3], "Segment een begint.")
        self.assertEqual(en_calls[2][3], "Segment een begint. Segment twee gaat door.")
        self.assertEqual(en_calls[3][3], "Segment een begint. Segment twee gaat door. Segment drie vervolgt.")
        # On segment 5, segment 1 must have rolled out of deque(maxlen=3)
        self.assertEqual(en_calls[4][3], "Segment twee gaat door. Segment drie vervolgt. Segment vier sluit aan.")
        self.assertNotIn("Segment een begint.", en_calls[4][3])

        self.assertEqual(len(back_calls), 5)
        for bc in back_calls:
            self.assertEqual(bc[3], "", "Back-translations must always receive empty prev_context")


class TestPhase2RuntimeAndUIBugs(unittest.TestCase):
    """Tests for H1-H6 runtime and UI bug fixes."""

    def test_h1_live_config_sync_sets_dirty_flag_and_sends_over_ws(self):
        """H1: update_config marks config_dirty and RunPodSTTEngine sends updated config over active WS."""
        with patch.dict(os.environ, {"PIPELINE_MODE": "runpod"}):
            engine = TranscriptionEngine(broadcast_callback=AsyncMock())
            self.assertIsInstance(engine.stt_engine, RunPodSTTEngine)
            self.assertFalse(engine.stt_engine.config_dirty)

            engine.update_config({"target_lang_1": "fr", "enable_trans_3": True})
            self.assertTrue(engine.stt_engine.config_dirty)
            self.assertEqual(engine.target_lang_1, "fr")

        # Simulate active WebSocket loop syncing config_dirty
        sent_messages = []

        class FakeWS:
            async def send(self, msg):
                sent_messages.append(msg)

            def __aiter__(self):
                return self

            async def __anext__(self):
                await asyncio.sleep(5)
                raise StopAsyncIteration

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc_val, exc_tb):
                return False

        async def run_sim():
            with patch.dict(os.environ, {"PIPELINE_MODE": "runpod", "AUTO_DEPLOY_RUNPOD": "false", "RUNPOD_WSS_URL": "ws://127.0.0.1:9999/stream"}):
                eng = TranscriptionEngine(broadcast_callback=AsyncMock())
                eng.audio_stream.running = True
                eng.audio_stream.start = MagicMock()
                call_count = 0

                def fake_read_chunk():
                    nonlocal call_count
                    call_count += 1
                    if call_count == 1:
                        # Trigger live config change mid-session
                        eng.update_config({"target_lang_1": "es", "target_lang_2": "de"})
                    elif call_count >= 3:
                        eng.restart_required = True
                    return b""

                eng.audio_stream.read_chunk = fake_read_chunk
                eng.stt_engine.discover_runpod_url = MagicMock(return_value="ws://127.0.0.1:9999/stream")

                with patch("core.stt.runpod_engine.websockets") as mock_ws_mod:
                    mock_ws_mod.connect = MagicMock(return_value=FakeWS())
                    task = asyncio.create_task(eng.stt_engine.run())
                    # Wait until live config is synced and loop exits
                    for _ in range(50):
                        if len(sent_messages) >= 2 and eng.restart_required is False and call_count >= 3:
                            break
                        await asyncio.sleep(0.02)
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass

        asyncio.run(run_sim())
        config_msgs = [json.loads(m) for m in sent_messages if isinstance(m, str) and '"action": "config"' in m]
        self.assertGreaterEqual(len(config_msgs), 2, f"Expected initial + live synced config, got: {config_msgs}")
        self.assertEqual(config_msgs[-1]["target_lang_1"], "es")
        self.assertEqual(config_msgs[-1]["target_lang_2"], "de")

    def test_h2_and_h6_runpod_server_ws_send_lock_and_empty_bytes(self):
        """H2: all WS sends serialized via safe_send_json + dead code removed; H6: empty bytes frame skipped cleanly."""
        with open("runpod_server.py", "r", encoding="utf-8") as f:
            src = f.read()

        self.assertIn("ws_send_lock = asyncio.Lock()", src)
        self.assertIn("async def safe_send_json(payload: dict):", src)
        self.assertNotIn("is_superseded_back", src)

        # Ensure raw websocket.send_json only appears inside safe_send_json
        ws_start = src.find("async def websocket_endpoint")
        ws_body = src[ws_start:]
        occurrences = [m.start() for m in re.finditer(r"await\s+websocket\.send_json\(", ws_body)]
        self.assertEqual(len(occurrences), 1, "Only safe_send_json should call await websocket.send_json")

        # Live simulation of websocket_endpoint with empty bytes frame (H6) + real frame + sliding context
        mod, ws_disconnect_cls = _load_runpod_server_module()

        class FakeSeg:
            def __init__(self, text):
                self.text = text

        transcripts = iter(["Eerste zin.", "Tweede zin."])
        mod.model.transcribe = MagicMock(side_effect=lambda audio_np, **kw: ([FakeSeg(next(transcripts))], MagicMock()))

        translate_calls = []

        async def fake_translate(text, target_lang, source_lang, prev_context=""):
            translate_calls.append((text, target_lang, source_lang, prev_context))
            return f"[{target_lang}:{text}]"

        mod.translate_text = fake_translate

        incoming = [
            {"text": json.dumps({"action": "config", "source_lang": "nl", "target_lang_1": "en", "target_lang_2": "", "target_lang_3": "", "target_lang_4": "nl", "enable_trans_3": False, "enable_trans_4": True, "back_trans_source": "trans1"})},
            {"bytes": b""},  # H6: empty binary frame must NOT crash with UnboundLocalError
            {"text": json.dumps({"action": "audio_meta", "seg_id": "seg_1", "status": "final"})},
            {"bytes": (b"\x00\x00\x00\x00" * 160)},  # 160 float32 samples
            {"text": json.dumps({"action": "audio_meta", "seg_id": "seg_2", "status": "final"})},
            {"bytes": (b"\x00\x00\x00\x00" * 160)},
        ]
        sent = []
        concurrent_sends = 0
        max_concurrent_sends = 0

        class MockWebSocket:
            async def accept(self):
                pass

            async def receive(self):
                if incoming:
                    return incoming.pop(0)
                await asyncio.sleep(0.05)
                raise ws_disconnect_cls()

            async def send_json(self, payload):
                nonlocal concurrent_sends, max_concurrent_sends
                concurrent_sends += 1
                max_concurrent_sends = max(max_concurrent_sends, concurrent_sends)
                await asyncio.sleep(0.005)
                sent.append(payload)
                concurrent_sends -= 1

        asyncio.run(mod.websocket_endpoint(MockWebSocket()))

        self.assertEqual(max_concurrent_sends, 1, "ws_send_lock must serialize concurrent WebSocket sends")
        col1_msgs = [m for m in sent if "col1_text" in m]
        self.assertEqual([m["col1_text"] for m in col1_msgs], ["Eerste zin.", "Tweede zin."])
        # Verify sliding context: seg_1 primary has "", seg_2 primary has "Eerste zin.", back-translations have ""
        en_calls = [c for c in translate_calls if c[1] == "en"]
        back_calls = [c for c in translate_calls if c[1] == "nl"]
        self.assertEqual(len(en_calls), 2)
        self.assertEqual(en_calls[0][3], "")
        self.assertEqual(en_calls[1][3], "Eerste zin.")
        for bc in back_calls:
            self.assertEqual(bc[3], "", "Back-translations must receive empty prev_context")

    def test_h3_ws_receiver_preserves_server_status_over_stale_pending_status(self):
        """H3: explicit server status ('final'/'interim') must not be overwritten by stale pending_status."""
        broadcasts = []

        async def mock_broadcast(msg):
            broadcasts.append(msg)

        async def run_sim():
            with patch.dict(os.environ, {"PIPELINE_MODE": "runpod", "AUTO_DEPLOY_RUNPOD": "false", "RUNPOD_WSS_URL": "ws://127.0.0.1:9999/stream"}):
                eng = TranscriptionEngine(broadcast_callback=mock_broadcast)
                eng.audio_stream.running = True
                eng.audio_stream.start = MagicMock()
                eng.audio_stream.read_chunk = MagicMock(return_value=b"")
                eng.stt_engine.discover_runpod_url = MagicMock(return_value="ws://127.0.0.1:9999/stream")

                server_msgs = [
                    # Server explicitly says interim even though client pending_status is "final"
                    json.dumps({"id": "seg_a", "status": "interim", "is_delta": False, "col1_text": "Hallo broeders"}),
                    # Server omits status -> should fall back to pending_status ("final")
                    json.dumps({"id": "seg_b", "is_delta": False, "col1_text": "Goedemorgen allemaal"}),
                ]

                class FakeWS:
                    async def send(self, msg):
                        pass

                    def __aiter__(self):
                        return self

                    async def __anext__(self):
                        if server_msgs:
                            return server_msgs.pop(0)
                        eng.restart_required = True
                        raise StopAsyncIteration

                    async def __aenter__(self):
                        return self

                    async def __aexit__(self, exc_type, exc_val, exc_tb):
                        return False

                with patch("core.stt.runpod_engine.websockets") as mock_ws_mod:
                    mock_ws_mod.connect = MagicMock(return_value=FakeWS())
                    task = asyncio.create_task(eng.stt_engine.run())
                    for _ in range(50):
                        if len([b for b in broadcasts if "col1_text" in b]) >= 2:
                            break
                        await asyncio.sleep(0.02)
                    eng.restart_required = True
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass

        asyncio.run(run_sim())
        stt_msgs = [b for b in broadcasts if "col1_text" in b]
        self.assertEqual(len(stt_msgs), 2)
        self.assertEqual(stt_msgs[0]["status"], "interim")
        self.assertEqual(stt_msgs[1]["status"], "final")

    def test_h4_index_html_auto_paused_sets_local_isPaused_and_generic_message(self):
        """H4: templates/index.html must set isPaused = true (not window.isPaused) and avoid hardcoded 30-min text."""
        with open("templates/index.html", "r", encoding="utf-8") as f:
            html = f.read()

        self.assertNotIn("window.isPaused = true", html)
        idx = html.find("if (data.action === 'auto_paused')")
        self.assertNotEqual(idx, -1)
        block = html[idx:idx + 400]
        self.assertIn("isPaused = true;", block)
        self.assertNotIn("after 30 minutes", block)

    def test_h5_handle_translation_does_not_cancel_previous_final_segment(self):
        """H5: handle_translation must NEVER cancel an in-flight final translation of a previous segment."""
        broadcasts = []

        async def mock_broadcast(msg):
            broadcasts.append(msg)

        engine = TranscriptionEngine(broadcast_callback=mock_broadcast)

        async def run_test():
            seg1_started = asyncio.Event()

            async def mock_translate(text, target_lang, source_lang=None):
                if text == "seg1_final":
                    seg1_started.set()
                    await asyncio.sleep(0.08)
                    return "TRANS_SEG1_FINAL"
                return f"TRANS_{text}"

            engine.translate_text_async = mock_translate

            # Start final translation for seg_1
            t1 = asyncio.create_task(
                engine.handle_translation("seg_1", "seg1_final", "en", "trans1", is_interim=False)
            )
            await seg1_started.wait()

            # Start interim translation for seg_2 on same column -> MUST NOT cancel t1
            t2 = asyncio.create_task(
                engine.handle_translation("seg_2", "seg2_interim", "en", "trans1", is_interim=True)
            )
            await asyncio.gather(t1, t2)

            self.assertFalse(t1.cancelled())
            texts = [m["text"] for m in broadcasts if m.get("action") == "update_translation"]
            self.assertIn("TRANS_SEG1_FINAL", texts)
            self.assertIn("TRANS_seg2_interim", texts)
            self.assertEqual(engine.active_translation_tasks, {})
            self.assertEqual(engine.active_translation_meta, {})

        asyncio.run(run_test())

    def test_ollama_single_flight_warmup_timeout_and_health(self):
        """runpod_server uses 1000s AsyncClient timeout, single-flight lazy warmup, and reports ollama_ready in /health."""
        import time as _time

        mod, _ = _load_runpod_server_module()

        # 1. Verify AsyncClient initialized with timeout=1000.0
        mod.ollama.AsyncClient.assert_called_once_with(host=mod.OLLAMA_URL, timeout=1000.0)

        # 2. Verify /health includes ollama_ready
        self.assertTrue(mod.ollama_ready)
        self.assertEqual(
            mod.health_check(),
            {"status": "ok", "whisper_ready": True, "ollama_ready": True},
        )

        # 3. Simulate failed initial warmup and 3 concurrent translate_text calls (en, ru, fa)
        mod.ollama_ready = False
        self.assertEqual(
            mod.health_check(),
            {"status": "ok", "whisper_ready": True, "ollama_ready": False},
        )

        warmup_calls = []

        def fake_warmup(model_name, host="http://127.0.0.1:11434", max_retries=2):
            warmup_calls.append((model_name, host, max_retries))
            _time.sleep(0.05)
            return True

        async def fake_chat(model, messages, options=None, keep_alive=None):
            sys_prompt = messages[0]["content"]
            if "Translate from Dutch to English." in sys_prompt:
                return {"message": {"content": "Grace and peace."}}
            if "Translate from Dutch to Russian." in sys_prompt:
                return {"message": {"content": "Благодать и мир."}}
            if "Translate from Dutch to Farsi." in sys_prompt:
                return {"message": {"content": "فیض و سلامتی."}}
            return {"message": {"content": "Translated."}}

        mod.client = MagicMock()
        mod.client.chat = fake_chat

        async def run_concurrent():
            with patch.object(mod, "warmup_ollama", side_effect=fake_warmup):
                return await asyncio.gather(
                    mod.translate_text("Genade en vrede.", "en", "nl"),
                    mod.translate_text("Genade en vrede.", "ru", "nl"),
                    mod.translate_text("Genade en vrede.", "fa", "nl"),
                )

        res_en, res_ru, res_fa = asyncio.run(run_concurrent())

        self.assertEqual(len(warmup_calls), 1, f"Expected single-flight warmup_ollama call, got {len(warmup_calls)}")
        self.assertTrue(mod.ollama_ready)
        self.assertEqual(
            mod.health_check(),
            {"status": "ok", "whisper_ready": True, "ollama_ready": True},
        )
        self.assertEqual(res_en, "Grace and peace.")
        self.assertEqual(res_ru, "Благодать и мир.")
        self.assertEqual(res_fa, "فیض و سلامتی.")

    def test_optie3a_dynamic_use_mmap_parallel_init_and_log_badges(self):
        """Optie 3A: dynamic OLLAMA_USE_MMAP env toggle, parallel Whisper+Ollama startup, and NVMe/VRAM log badges."""
        import threading
        import time as _time

        # 1. Default OLLAMA_USE_MMAP is False when unset
        env_clean = {k: v for k, v in os.environ.items() if k != "OLLAMA_USE_MMAP"}
        with patch.dict(os.environ, env_clean, clear=True):
            mod_default, _ = _load_runpod_server_module()
            self.assertIs(mod_default.OLLAMA_USE_MMAP, False)

        # 2. OLLAMA_USE_MMAP=true propagates to warmup_ollama and translate_text, and Whisper + Ollama init run concurrently
        overlap_events = {"whisper_started": threading.Event(), "ollama_started": threading.Event(), "overlapped": False}
        warmup_payloads = []
        chat_calls = []

        def fake_urlopen(req, timeout=None):
            warmup_payloads.append(json.loads(req.data.decode("utf-8")))
            overlap_events["ollama_started"].set()
            if overlap_events["whisper_started"].wait(timeout=1.0):
                overlap_events["overlapped"] = True
            resp = MagicMock()
            resp.status = 200
            resp.__enter__.return_value = resp
            resp.__exit__.return_value = False
            return resp

        fake_fw = types.ModuleType("faster_whisper")

        def fake_whisper_ctor(*args, **kwargs):
            overlap_events["whisper_started"].set()
            if overlap_events["ollama_started"].wait(timeout=1.0):
                overlap_events["overlapped"] = True
            m = MagicMock()
            m.transcribe.return_value = ([], MagicMock())
            return m

        fake_fw.WhisperModel = fake_whisper_ctor

        class FakeAsyncClient:
            def __init__(self, *args, **kwargs):
                pass

            async def chat(self, **kwargs):
                chat_calls.append(kwargs)
                return {"message": {"content": "Good morning."}}

        fake_ollama = types.ModuleType("ollama")
        fake_ollama.AsyncClient = FakeAsyncClient

        fake_fastapi = types.ModuleType("fastapi")

        class _FakeFastAPI:
            def get(self, *args, **kwargs):
                return lambda fn: fn

            def post(self, *args, **kwargs):
                return lambda fn: fn

            def websocket(self, *args, **kwargs):
                return lambda fn: fn

        fake_fastapi.FastAPI = _FakeFastAPI
        fake_fastapi.WebSocket = object
        fake_fastapi.WebSocketDisconnect = type("WebSocketDisconnect", (Exception,), {})
        fake_uvicorn = types.ModuleType("uvicorn")
        fake_uvicorn.run = MagicMock()

        patched_modules = {
            "faster_whisper": fake_fw,
            "ollama": fake_ollama,
            "fastapi": fake_fastapi,
            "uvicorn": fake_uvicorn,
        }
        _orig_thread_start = threading.Thread.start

        def _safe_thread_start(thread_self):
            target = getattr(thread_self, "_target", None)
            if getattr(target, "__name__", "") == "auto_shutdown":
                return None
            return _orig_thread_start(thread_self)

        with patch.dict(os.environ, {"OLLAMA_USE_MMAP": "true"}), \
             patch.dict(sys.modules, patched_modules), \
             patch("urllib.request.urlopen", side_effect=fake_urlopen), \
             patch("threading.Thread.start", autospec=True, side_effect=_safe_thread_start):
            if "runpod_server" in sys.modules:
                del sys.modules["runpod_server"]
            mod_nvme = importlib.import_module("runpod_server")

        self.assertIs(mod_nvme.OLLAMA_USE_MMAP, True)
        self.assertTrue(overlap_events["overlapped"], "Whisper load and Ollama warmup must run in parallel on startup")
        self.assertEqual(len(warmup_payloads), 1)
        self.assertIs(warmup_payloads[0]["options"]["use_mmap"], True)

        out = asyncio.run(mod_nvme.translate_text("Goedemorgen.", "en", "nl"))
        self.assertEqual(out, "Good morning.")
        self.assertEqual(len(chat_calls), 1)
        self.assertIs(chat_calls[0]["options"]["use_mmap"], True)

        # 3. condense_runpod_logs detects Optie 3A NVMe download and Ollama GPU VRAM loading badges
        nvme_dl_logs = "\n".join([
            "=== [7/8] Staging Models & Exporting Environment ===",
            "[Boot] Local NVMe pull enabled (32GB free on /root >= 18GB guard).",
            "=== [8/8] Starting Services ===",
            "[Boot] Downloading models to local NVMe SSD in parallel (Ollama gemma3:12b + Faster-Whisper large-v3)...",
        ])
        stage_dl, _ = condense_runpod_logs(nvme_dl_logs)
        self.assertIn("Modellen downloaden naar lokale NVMe SSD", stage_dl)

        vram_logs = "\n".join([
            "=== [8/8] Starting Services ===",
            "[Boot] Ollama gemma3:12b downloaded to local NVMe SSD (OLLAMA_USE_MMAP=true).",
            "time=2026-12-26T15:00:00Z level=INFO source=server.go:100 msg=\"llm server loading model\"",
            "load_tensors: offloaded 49/49 layers to GPU",
        ])
        stage_vram, _ = condense_runpod_logs(vram_logs)
        self.assertIn("Ollama (gemma3:12b) in GPU VRAM laden", stage_vram)


if __name__ == "__main__":
    unittest.main()
