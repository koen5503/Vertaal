"""Translation services for local (Ollama) and cloud (Google Cloud Translate) pipelines."""

import asyncio
import logging
import os
import re
from typing import Optional

try:
    from core.utils import resource_path
except ImportError:
    def resource_path(relative_path: str) -> str:
        return relative_path

LANG_NAMES = {
    "en": "English", "fr": "French", "de": "German", "ru": "Russian",
    "uk": "Ukrainian", "fa": "Farsi", "ar": "Arabic", "nl": "Dutch",
    "es": "Spanish", "pt": "Portuguese", "it": "Italian", "zh": "Chinese",
    "ja": "Japanese", "ko": "Korean", "tr": "Turkish", "pl": "Polish",
}

NON_LATIN_LANGS = {"ru", "uk", "fa", "ar", "zh", "ja", "ko"}


def _trim_prev_context(prev_context: str, max_chars: int = 380) -> str:
    """Trim previous context to at most max_chars, preferring a word boundary."""
    ctx = (prev_context or "").strip()
    if len(ctx) > max_chars:
        if ctx[-(max_chars + 1)].isspace():
            ctx = ctx[-max_chars:].strip()
        else:
            trimmed = ctx[-max_chars:]
            space_idx = trimmed.find(" ")
            if space_idx != -1 and space_idx < len(trimmed) - 1:
                trimmed = trimmed[space_idx + 1:]
            ctx = trimmed.strip()
    return ctx


def build_translation_system_prompt(
    source_lang_name: str,
    target_lang_name: str,
    prev_context: str = "",
) -> str:
    """Build strict system prompt for real-time church subtitle translation."""
    prompt = (
        f"You are an automated real-time speech subtitle translation engine for church services.\n"
        f"Translate from {source_lang_name} to {target_lang_name}.\n\n"
        "CORE DIRECTIVES:\n"
        "1. You are a silent translation machine, not an assistant. You have no personality and never converse. "
        f"Output ONLY the raw translated text of <text>...</text> in {target_lang_name}. "
        "Zero explanations, notes, intros, or conversation.\n"
        "2. ANTI-COMPLETION / SCRIPTURE GUARD: Translate ONLY the spoken content inside <text>...</text>. "
        "NEVER quote, recite, complete, or expand Bible verses, scripture passages, psalms, hymns, or prayers from memory. "
        "If the speaker only mentions a reference (e.g. 'Johannes 3 vers 16') or starts a partial quote, "
        "translate ONLY those exact spoken words and stop immediately.\n"
        "3. LEADING & TRAILING FRAGMENTS: Input is live spoken audio and frequently starts OR ends mid-sentence "
        "(e.g. leading continuation like 'om jou of mij draait.' or trailing words like 'over.', 'en.', 'maar.'). "
        "You MUST translate both leading and trailing fragments faithfully — NEVER drop an opening or closing fragment to form a complete sentence.\n"
        "4. CONTEXT USAGE: If READ-ONLY BACKGROUND is provided below in this system prompt, use it ONLY to resolve grammar, "
        "pronouns, gender, plurality, and sentence continuations. NEVER translate or repeat anything from READ-ONLY BACKGROUND in your output.\n"
        "5. GRAMMATICAL ROLES & VOICE: Preserve exact grammatical roles (subject vs. object — who acts upon whom) "
        "and active vs. passive voice. Never invert agency or turn an active Dutch clause into a passive one that reverses meaning "
        "(e.g., Dutch 'je God niet meer in de weg zit' means 'you are no longer in God's way', NOT 'you are no longer obstructed by God'). "
        "Never invert subject and object under Dutch fronting/V2 inversion "
        "(e.g., 'De Heer wil ik dienen' means 'I want to serve the Lord', NEVER 'the Lord wants to serve'). "
        "Do NOT turn a declarative clause with Dutch verb-subject inversion "
        "(e.g., 'Zal zij bij het kruis staan', 'Is er een kleine, jonge, kwetsbare dame') "
        "into a question when READ-ONLY BACKGROUND shows it is a continuing declarative sentence.\n"
        f"6. NATURAL IDIOMATIC TARGET LANGUAGE: Use natural, idiomatic phrasing and word order in {target_lang_name} — "
        "never word-for-word calques of Dutch syntax or idioms "
        "(e.g., 'huisje, boompje, beestje', 'enthousiasme aanpraten', 'lees het maar na', 'invulling van je leven'). "
        "Dutch prayer requests with 'Wilt u...' / 'Gaat u...' are reverent petitions ('Please...' / 'Will You...'), "
        "NEVER word-for-word 'Do you want to...' / 'Вы хотите...'. "
        "Never render idioms or false friends word-for-word "
        "('iemand aanschieten' = approach/talk to someone, NEVER 'shoot someone'; 'geregeld' = arranged/sorted, NEVER 'regularly'). "
        "Keep local Dutch church/venue proper names untranslated "
        "(e.g., 'Schootse Kerk', 'Schootskwartier', NEVER 'Scottish Church' / 'Scottish quarter'). "
        "Church idioms: Dutch 'voorgaan' (leading worship) = 'lead the service' (EN) / 'вести богослужение' (RU), "
        "NEVER 'go before' / 'для пастора'; Dutch 'voederbak' (nativity/Jesus context) = 'manger' (EN) / 'ясли' (RU), "
        "NEVER 'feeding trough'.\n"
        f"7. CONSISTENT CHURCH REGISTER: Maintain one consistent, respectful church-service register in {target_lang_name} "
        "(Russian: consistently polite 'вы'/'ваш' when addressing the congregation, never mix with 'ты'; "
        "when addressing God/Lord/Father in prayer, NEVER use 'Вы'/'Ваш'/'Хотите ли Вы' — always use reverent 'Ты'/'Твой' + imperative "
        "('утешь', 'благослови', 'останови', 'даруй'), e.g. "
        "'Trouwe God, wilt U ons troosten en beschermen?' -> 'Верный Боже, утешь и сохрани нас.' and "
        "'Wilt U deze agressie stoppen en vrede geven?' -> 'Останови эту агрессию и даруй мир.'; "
        "Farsi: consistently polite 'شما', never mix with 'تو').\n"
        f"8. STANDARD BIBLICAL TERMINOLOGY & NAMES: Use standard, recognized biblical names and church terminology in {target_lang_name} "
        "(English: 'Mary', 'Gabriel', 'Congregation'; "
        "Russian: 'Мария' with correct feminine grammatical gender, 'Гавриил', 'Анна', '1-я книга Царств', "
        "'служение' instead of 'услужение', and 'zwanger van Jezus' = 'беременная Иисусом' / 'носящая Иисуса', "
        "NEVER 'беременная от Иисуса'; "
        "Farsi: 'مریم', 'جبرئیل', 'عیسی مسیح', 'کتاب مقدس', 'محصول' for 'oogst' instead of 'درخت').\n"
        "9. Translate accurately and without omissions. Do not summarize, condense, simplify, or omit proper names, "
        "biblical figures (e.g. David, Jesus, Moses, Paul), locations, numbers, or clauses.\n"
    )
    ctx = _trim_prev_context(prev_context, max_chars=380)
    if ctx:
        prompt += f'\nREAD-ONLY BACKGROUND (previous context — DO NOT translate or repeat this in your output): "{ctx}"'
    return prompt


def build_translation_user_message(text: str, prev_context: str = "") -> str:
    """Format user message containing strictly the <text> to translate."""
    return f"<text>{text}</text>"


def compute_num_predict(text: str, target_lang: str = "en") -> int:
    """Compute a safe dynamic Ollama num_predict token cap to prevent runaway completions."""
    lang_code = target_lang.split("-")[0].lower() if target_lang else "en"
    word_count = max(1, len((text or "").split()))
    if lang_code in NON_LATIN_LANGS:
        return min(512, max(64, int(word_count * 5.0) + 32))
    return min(512, max(48, int(word_count * 3.5) + 24))


def is_expansion_anomaly(source_text: str, translated_text: str, target_lang: str = "en") -> bool:
    """Detect runaway LLM completion or Bible-verse hallucination beyond source length."""
    if not source_text or not translated_text:
        return False
    lang_code = target_lang.split("-")[0].lower() if target_lang else "en"
    src_words = max(1, len(source_text.split()))
    trans_words = len(translated_text.split())
    char_ratio_limit = 3.2 if lang_code in NON_LATIN_LANGS else 2.6
    return (
        len(translated_text) > max(140, len(source_text) * char_ratio_limit)
        or trans_words > max(22, int(src_words * 2.6))
    )

META_PATTERNS = [
    # English
    r'(?i)\bthe word\s+["\'«„\w]+.*?\btranslates\b.*',
    r'(?i)\bhowever,?\s+without\s+context\b.*',
    r'(?i)\bplease\s+provide\s+(?:the\s+)?(?:full|more|additional)\b.*',
    r'(?i)\bwithout\s+(?:more\s+)?context\b.*',
    r'(?i)\bas\s+per\s+your\s+strict\s+requirements\b.*',
    r'(?i)\bfor\s+example,?\s+if\s+the\s+full\s+sentence\b.*',
    # French
    r'(?i)\ble mot\s+[«"\'\w]+.*?\bse traduit\b.*',
    r'(?i)\bcependant,?\s+sans\s+contexte\b.*',
    r'(?i)\bsans\s+(?:plus\s+de\s+)?contexte\b.*',
    r'(?i)\bveuillez\s+fournir\b.*',
    r'(?i)\bselon\s+vos\s+exigences\s+strictes\b.*',
    r'(?i)\bpar\s+exemple,?\s+si\s+la\s+phrase\b.*',
    # Dutch
    r'(?i)\bhet woord\s+["\'\w]+.*?\bvertaalt\b.*',
    r'(?i)\bechter,?\s+zonder\s+context\b.*',
    r'(?i)\bzonder\s+(?:nadere\s+)?context\b.*',
    r'(?i)\bgeef\s+alstublieft\b.*',
    r'(?i)\bvolgens\s+uw\s+strikte\s+eisen\b.*',
    r'(?i)\bbijvoorbeeld,?\s+als\s+de\b.*',
    # German
    r'(?i)\bdas wort\s+["\'„\w]+.*?\bübersetzt\b.*',
    r'(?i)\bjedoch,?\s+ohne\s+kontext\b.*',
    r'(?i)\bohne\s+(?:weiteren\s+)?kontext\b.*',
    # Russian
    r'(?i)\bслово\s+[«"\'\w]+.*?\bпереводится\b.*',
    r'(?i)\bоднако,?\s+без\s+контекста\b.*',
    r'(?i)\bбез\s+(?:дополнительного\s+)?контекста\b.*',
    # Generic note markers across languages
    r'(?i)\b(?:note|remarque|hinweis|opmerking|примечание|explanation|explication|erklärung|uitleg)\s*:.*',
    r'(?i)\b(?:here\s+is\s+the\s+translation|voici\s+la\s+traduction|hier\s+is\s+de\s+vertaling|hier\s+ist\s+die\s+übersetzung|вот\s+перевод)\s*:?\s*',
]


def clean_translation_meta(text: str) -> str:
    """Strip conversational disclaimers, lecturing, and metadata from LLM translations."""
    if not text:
        return ""
    cleaned = text.strip()

    # Strip any echoed <context>...</context> blocks and <text>/</text> wrapper tags
    cleaned = re.sub(r'(?is)<context>.*?</context>', '', cleaned).strip()
    cleaned = re.sub(r'(?i)</?text>', '', cleaned).strip()
    cleaned = re.sub(r'(?i)</(?:t(?:e(?:x(?:t)?)?)?)?\s*$', '', cleaned).strip()

    # If the LLM output multiple paragraphs, keep legitimate translation paragraphs
    # and stop at the first paragraph that contains meta-commentary or disclaimers.
    if "\n\n" in cleaned:
        paragraphs = [p.strip() for p in re.split(r'\n\s*\n', cleaned) if p.strip()]
        kept_paragraphs = []
        for idx, para in enumerate(paragraphs):
            if idx > 0:
                is_meta_para = (
                    bool(re.match(
                        r'^\s*(?:\(|\[|\*+\s*(?:note|remarque|hinweis|opmerking|примечание|disclaimer|explanation)|note\s*:|disclaimer\s*:)',
                        para,
                        re.IGNORECASE,
                    ))
                    or any(re.search(pat, para) for pat in META_PATTERNS)
                )
                if is_meta_para:
                    break
            kept_paragraphs.append(para)
        cleaned = " ".join(kept_paragraphs).strip()

    # Strip introductory markers
    cleaned = re.sub(
        r'(?i)^(?:here\s+is\s+the\s+translation:?\s*|voici\s+la\s+traduction:?\s*|translation:?\s*|traduction:?\s*|vertaling:?\s*|translated\s+text:?\s*)',
        '',
        cleaned
    ).strip()

    # Find earliest trailing meta-commentary pattern
    earliest_idx = len(cleaned)
    for pat in META_PATTERNS:
        if "here" in pat or "voici" in pat or "hier" in pat:
            continue
        m = re.search(pat, cleaned)
        if m and m.start() < earliest_idx:
            earliest_idx = m.start()

    if earliest_idx < len(cleaned):
        cleaned = cleaned[:earliest_idx].strip()

    # Strip surrounding quotes if wrapped (including French « » and German „ “)
    if (cleaned.startswith('"') and cleaned.endswith('"')) or (cleaned.startswith("'") and cleaned.endswith("'")):
        cleaned = cleaned[1:-1].strip()
    elif cleaned.startswith('«') and cleaned.endswith('»'):
        cleaned = cleaned[1:-1].strip()
    elif cleaned.startswith('„') and cleaned.endswith('“'):
        cleaned = cleaned[1:-1].strip()

    return cleaned


class Translator:
    """Manages translations across Cloud (Google) and Local (Ollama) modes."""

    def __init__(
        self,
        pipeline_mode: str = "local",
        source_lang: str = "nl-NL",
        ollama_model: Optional[str] = None,
        ollama_url: Optional[str] = None,
        credentials_path: Optional[str] = None,
        project_id: Optional[str] = None,
    ):
        self.pipeline_mode = pipeline_mode.lower()
        self.source_lang = source_lang
        self.ollama_model = ollama_model or os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
        self.ollama_url = ollama_url or os.getenv("OLLAMA_URL", "http://localhost:11434")

        self.translate_client = None
        self.parent = None

        if self.pipeline_mode == "cloud":
            creds = credentials_path or resource_path(os.getenv("GOOGLE_APPLICATION_CREDENTIALS", ""))
            proj = project_id or os.getenv("GOOGLE_PROJECT_ID")
            if creds and os.path.exists(creds) and proj:
                try:
                    from google.cloud import translate
                    self.translate_client = translate.TranslationServiceClient.from_service_account_json(creds)
                    self.parent = f"projects/{proj}/locations/global"
                except ImportError:
                    print("Warning: google-cloud-translate not installed.")

    async def translate_text_async(
        self,
        text: str,
        target_lang: str,
        source_lang: Optional[str] = None,
        prev_context: str = "",
    ) -> str:
        """Translate text using cloud or local backend."""
        if not text or "***" in text:
            return text
        if not target_lang:
            return ""

        source_code = source_lang.split("-")[0] if source_lang else self.source_lang.split("-")[0]
        if target_lang == source_code:
            return text

        if self.pipeline_mode == "cloud":
            return await self._translate_cloud(text, target_lang, source_lang)
        else:
            return await self._translate_local(text, target_lang, source_lang, prev_context=prev_context)

    async def _translate_cloud(self, text: str, target_lang: str, source_lang: Optional[str] = None) -> str:
        """Google Cloud Translate."""
        if not self.translate_client or not self.parent:
            return text

        loop = asyncio.get_running_loop()
        source_code = source_lang.split("-")[0] if source_lang else self.source_lang.split("-")[0]

        def _call():
            try:
                response = self.translate_client.translate_text(
                    request={
                        "parent": self.parent,
                        "contents": [text],
                        "mime_type": "text/plain",
                        "source_language_code": source_code,
                        "target_language_code": target_lang,
                    }
                )
                return response.translations[0].translated_text
            except Exception as e:
                print(f"Translation Error ({target_lang}): {e}")
                return text

        return await loop.run_in_executor(None, _call)

    async def _translate_local(
        self,
        text: str,
        target_lang: str,
        source_lang: Optional[str] = None,
        prev_context: str = "",
    ) -> str:
        """Ollama AsyncClient translation."""
        lang_code = target_lang.split("-")[0].lower() if target_lang else "en"
        lang_name = LANG_NAMES.get(lang_code, target_lang)
        source_code = (source_lang.split("-")[0] if source_lang else self.source_lang.split("-")[0]).lower()
        source_lang_name = LANG_NAMES.get(source_code, source_code)

        system_prompt = build_translation_system_prompt(source_lang_name, lang_name, prev_context=prev_context)
        user_message = build_translation_user_message(text)
        num_predict = compute_num_predict(text, lang_code)

        try:
            from ollama import AsyncClient
            client = AsyncClient(host=self.ollama_url)
            response = await client.chat(
                model=self.ollama_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                options={"temperature": 0, "num_ctx": 2048, "num_predict": num_predict},
                keep_alive=-1,
            )
            raw = response["message"]["content"].strip()
            cleaned = clean_translation_meta(raw)

            if is_expansion_anomaly(text, cleaned, lang_code):
                logging.warning(
                    f"[Translator] Expansion anomaly detected ({source_code}->{lang_code}): "
                    f"src_len={len(text)}, trans_len={len(cleaned)}. Retrying strictly without context."
                )
                retry_num_predict = max(32, int(max(1, len(text.split())) * 2.2) + 12)
                retry_system_prompt = (
                    build_translation_system_prompt(source_lang_name, lang_name, prev_context="")
                    + "\nCRITICAL: Previous attempt expanded beyond source text. "
                    "Translate ONLY the spoken content in <text>. Do NOT quote or add Bible verses."
                )
                retry_user_message = build_translation_user_message(text)
                retry_resp = await client.chat(
                    model=self.ollama_model,
                    messages=[
                        {"role": "system", "content": retry_system_prompt},
                        {"role": "user", "content": retry_user_message},
                    ],
                    options={"temperature": 0, "num_ctx": 2048, "num_predict": retry_num_predict},
                    keep_alive=-1,
                )
                retry_raw = retry_resp["message"]["content"].strip()
                retry_cleaned = clean_translation_meta(retry_raw)
                if retry_cleaned:
                    return retry_cleaned

            return cleaned
        except Exception as e:
            print(f"Translation Error ({target_lang}): {e}")
            return text
