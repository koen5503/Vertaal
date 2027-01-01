"""Regression & simulation tests for external church word bank and BPE-token-budgeted Whisper initial_prompt."""

import asyncio
import json
import os
import re
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock

from core.glossary import (
    DEFAULT_WORD_BANK,
    MAX_WHISPER_PROMPT_TOKENS,
    build_dynamic_whisper_prompt,
    count_prompt_tokens,
    fit_terms_to_tokens,
    load_word_bank,
    select_dynamic_module,
    trim_prev_context_to_tokens,
)
from core.stt.runpod_engine import RunPodSTTEngine


class _FakeBPEEncoding:
    def __init__(self, ids):
        self.ids = ids


class _RealisticBPETokenizer:
    """Deterministic subword tokenizer (~3-char chunks + punctuation) mimicking Whisper's hf_tokenizer."""

    def encode(self, text: str, add_special_tokens: bool = False):
        chunks = re.findall(r"[A-Za-zÀ-ÿ]{1,3}|[0-9]+|[^\sA-Za-zÀ-ÿ0-9]|\s+", text)
        return _FakeBPEEncoding(list(range(len(chunks))))


class _TiktokenStyleTokenizer:
    """Tokenizer supporting only encode(text) without add_special_tokens kwarg."""

    def encode(self, text: str):
        chunks = re.findall(r"[A-Za-zÀ-ÿ]{1,3}|[0-9]+|[^\sA-Za-zÀ-ÿ0-9]|\s+", text)
        return list(range(len(chunks)))


class TestDynamicWhisperPrompt(unittest.TestCase):
    """Tests for kerk_woordenbank.json, BPE token budgeting (<= 220), dynamic module switching, and RunPod integration."""

    def test_load_word_bank_valid_missing_and_corrupt(self):
        """load_word_bank loads root kerk_woordenbank.json and safely falls back on missing or corrupt files."""
        wb = load_word_bank("kerk_woordenbank.json")
        self.assertIn("core", wb)
        self.assertIn("bible_books_nl", wb)
        self.assertIn("modules", wb)
        self.assertGreaterEqual(len(wb["bible_books_nl"]), 66)
        self.assertIn("votum en groet", wb["modules"]["opening_liturgie"]["terms"])
        self.assertIn("Emmaüskerk", wb["modules"]["opening_liturgie"]["terms"])
        self.assertIn("Genezaret", wb["modules"]["schrift_evangelie"]["terms"])
        self.assertIn("Jona", wb["modules"]["schrift_evangelie"]["terms"])
        self.assertIn("Ga met God", wb["modules"]["gebed_zegen"]["terms"])

        # Missing file -> DEFAULT_WORD_BANK fallback
        wb_missing = load_word_bank("/nonexistent/path/kerk_woordenbank.json")
        self.assertEqual(wb_missing["core"], DEFAULT_WORD_BANK["core"])
        self.assertEqual(set(wb_missing["modules"].keys()), set(DEFAULT_WORD_BANK["modules"].keys()))

        # Corrupt JSON file -> DEFAULT_WORD_BANK fallback
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            tmp.write("{not valid json!!!")
            corrupt_path = tmp.name
        try:
            wb_corrupt = load_word_bank(corrupt_path)
            self.assertEqual(wb_corrupt["core"], DEFAULT_WORD_BANK["core"])
        finally:
            os.unlink(corrupt_path)

    def test_hard_220_token_invariant_under_extreme_inputs(self):
        """Prompt NEVER exceeds 220 tokens with huge PDF terms + 1200-char last_transcript (both BPE and fallback)."""
        wb = load_word_bank("kerk_woordenbank.json")
        huge_pdf_terms = [f"BijzondereKerkelijkeNaam{i}" for i in range(60)]
        huge_prev = " ".join(f"preekfragmentwoord{i}" for i in range(120))
        self.assertGreater(len(huge_prev), 1200)

        for tok_label, tok in [
            ("fallback_estimator", None),
            ("hf_bpe_tokenizer", _RealisticBPETokenizer()),
            ("tiktoken_style", _TiktokenStyleTokenizer()),
        ]:
            prompt, mod, stats = build_dynamic_whisper_prompt(
                extra_glossary_terms=huge_pdf_terms,
                last_transcript=huge_prev,
                recent_texts=[huge_prev],
                current_module="opening_liturgie",
                word_bank=wb,
                tokenizer=tok,
                max_tokens=MAX_WHISPER_PROMPT_TOKENS,
            )
            actual_tokens = count_prompt_tokens(prompt, tokenizer=tok)
            self.assertLessEqual(
                actual_tokens,
                MAX_WHISPER_PROMPT_TOKENS,
                f"[{tok_label}] Prompt overflowed 220 tokens: {actual_tokens}",
            )
            self.assertEqual(stats["total_tokens"], actual_tokens)
            self.assertGreaterEqual(
                stats["prev_tokens"],
                40,
                f"[{tok_label}] Expected substantial prev_context budget, got {stats}",
            )
            # Most recent tail word must be preserved
            self.assertIn("preekfragmentwoord119", prompt)
            self.assertNotIn("preekfragmentwoord0 ", prompt)

    def test_opening_module_contains_votum_en_groet_and_emmauskerk(self):
        """Default opening_liturgie module includes 'votum en groet' and 'Emmaüskerk'."""
        wb = load_word_bank("kerk_woordenbank.json")
        prompt, active_mod, stats = build_dynamic_whisper_prompt(
            extra_glossary_terms=[],
            last_transcript="Welkom allemaal in deze gezamenlijke dienst met de zusterkerken.",
            recent_texts=[],
            current_module="opening_liturgie",
            word_bank=wb,
            tokenizer=_RealisticBPETokenizer(),
        )
        self.assertEqual(active_mod, "opening_liturgie")
        self.assertIn("votum en groet", prompt)
        self.assertIn("Emmaüskerk", prompt)
        self.assertLessEqual(stats["total_tokens"], MAX_WHISPER_PROMPT_TOKENS)

    def test_full_service_phase_transitions_and_jonah_pinning(self):
        """Simulates a full church service transition: opening -> schrift_evangelie (Genezaret + Jona pin) -> preek_theologie -> gebed_zegen (Ga met God)."""
        wb = load_word_bank("kerk_woordenbank.json")
        tok = _RealisticBPETokenizer()

        # Phase 1: Opening
        prompt1, mod1, stats1 = build_dynamic_whisper_prompt(
            last_transcript="Welkom bij deze dienst, de mededelingen en collectes van de diaconie.",
            recent_texts=["Welkom bij deze dienst, de mededelingen en collectes van de diaconie."],
            current_module="opening_liturgie",
            word_bank=wb,
            tokenizer=tok,
        )
        self.assertEqual(mod1, "opening_liturgie")
        self.assertIn("votum en groet", prompt1)
        self.assertLessEqual(stats1["total_tokens"], MAX_WHISPER_PROMPT_TOKENS)

        # Phase 2: Schriftlezing (with 'jonah' English whisper slip -> pins Dutch 'Jona' + Genezaret)
        schrift_text = "We lezen uit het evangelie van Marcus bij het meer over de boot, de storm, de golven en de profeet Jonah."
        prompt2, mod2, stats2 = build_dynamic_whisper_prompt(
            last_transcript=schrift_text,
            recent_texts=[schrift_text],
            current_module=mod1,
            word_bank=wb,
            tokenizer=tok,
        )
        self.assertEqual(mod2, "schrift_evangelie")
        self.assertIn("Genezaret", prompt2)
        self.assertIn("Jona", prompt2)
        self.assertIn("Marcus", prompt2)
        self.assertLessEqual(stats2["total_tokens"], MAX_WHISPER_PROMPT_TOKENS)

        # Verify select_dynamic_module pins Jona right at the front when 'jonah' appears
        sel_mod, dyn_terms = select_dynamic_module(wb, ["De profeet jonah in het schip tijdens de storm op het meer."], current_module="opening_liturgie")
        self.assertEqual(sel_mod, "schrift_evangelie")
        self.assertEqual(dyn_terms[0], "Jona")

        # Phase 3: Preek / Theologie
        preek_text = "In deze verkondiging gaat het over geloof en ongeloof, vertrouwen in angst, het koninkrijk en onze Redder en Verlosser."
        prompt3, mod3, stats3 = build_dynamic_whisper_prompt(
            last_transcript=preek_text,
            recent_texts=[preek_text],
            current_module=mod2,
            word_bank=wb,
            tokenizer=tok,
        )
        self.assertEqual(mod3, "preek_theologie")
        self.assertIn("Messias", prompt3)
        self.assertIn("barmhartigheid", prompt3)
        self.assertLessEqual(stats3["total_tokens"], MAX_WHISPER_PROMPT_TOKENS)

        # Phase 4: Gebed & Zegen
        gebed_text = "Laten we bidden en danken in voorbede tot onze Vader in de hemel, amen, en staande het slotlied zingen voor de zegen."
        prompt4, mod4, stats4 = build_dynamic_whisper_prompt(
            last_transcript=gebed_text,
            recent_texts=[gebed_text],
            current_module=mod3,
            word_bank=wb,
            tokenizer=tok,
        )
        self.assertEqual(mod4, "gebed_zegen")
        self.assertIn("Ga met God", prompt4)
        self.assertLessEqual(stats4["total_tokens"], MAX_WHISPER_PROMPT_TOKENS)

    def test_helper_functions_token_boundaries(self):
        """fit_terms_to_tokens and trim_prev_context_to_tokens respect token budgets cleanly."""
        tok = _RealisticBPETokenizer()
        fitted = fit_terms_to_tokens(["Here Jezus", "here jezus", "Genezaret", "Emmaüskerk"], max_tokens=15, tokenizer=tok)
        self.assertLessEqual(count_prompt_tokens(fitted, tokenizer=tok), 15)
        self.assertEqual(fitted.lower().count("here jezus"), 1)

        trimmed = trim_prev_context_to_tokens("een twee drie vier vijf zes zeven acht negen tien", max_tokens=8, tokenizer=tok)
        self.assertLessEqual(count_prompt_tokens(trimmed, tokenizer=tok), 8)
        self.assertTrue(trimmed.endswith("tien"))

    def test_runpod_engine_config_payload_includes_extra_glossary_terms(self):
        """RunPodSTTEngine sends extra_glossary_terms in both initial and live-sync WebSocket config payloads."""
        with open("core/stt/runpod_engine.py", "r", encoding="utf-8") as f:
            src = f.read()
        self.assertGreaterEqual(
            src.count('"extra_glossary_terms":'),
            2,
            "RunPodSTTEngine must include extra_glossary_terms in both initial and live config payloads",
        )


if __name__ == "__main__":
    unittest.main()
