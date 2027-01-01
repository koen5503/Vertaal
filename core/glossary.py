"""Liturgy PDF extraction, local fallback glossary mining, and Whisper prompt budget guards."""

import copy
import io
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

try:
    from core.utils import resource_path
except ImportError:
    def resource_path(relative_path: str) -> str:
        return relative_path

MAX_GLOSSARY_CHARS = 620
MAX_WHISPER_PROMPT_TOKENS = 220

DEFAULT_WORD_BANK: Dict[str, Any] = {
    "version": "1.0",
    "description": "Externe Nederlandse kerkelijke en Bijbelse woordenbank voor dynamische Whisper prompt-selectie (<= 220 BPE-tokens totaal).",
    "token_budget": {
        "max_whisper_tokens": 220,
        "core_max_tokens": 45,
        "pdf_max_tokens": 45,
        "dynamic_max_tokens": 48,
        "min_prev_context_tokens": 80,
    },
    "core": [
        "Here Jezus",
        "Heere",
        "Heer",
        "Heilige Geest",
        "genade",
        "bidden",
        "aanbidden",
        "collecte",
        "collectes",
        "gaat voor",
        "dominee",
        "verkondiging",
        "Schootse Kerk",
    ],
    "bible_books_nl": [
        "Genesis", "Exodus", "Leviticus", "Numeri", "Deuteronomium",
        "Jozua", "Rechters", "Richteren", "Ruth", "1 Samuël", "2 Samuël",
        "1 Koningen", "2 Koningen", "1 Kronieken", "2 Kronieken",
        "Ezra", "Nehemia", "Ester", "Job", "Psalmen", "Psalm", "Spreuken",
        "Prediker", "Hooglied", "Jesaja", "Jeremia", "Klaagliederen",
        "Ezechiël", "Daniël", "Hosea", "Joël", "Amos", "Obadja", "Jona",
        "Micha", "Nahum", "Habakuk", "Sefanja", "Haggai", "Zacharia", "Maleachi",
        "Matteüs", "Marcus", "Lucas", "Johannes", "Handelingen", "Romeinen",
        "1 Korintiërs", "2 Korintiërs", "Galaten", "Efeziërs", "Filippenzen",
        "Kolossenzen", "1 Tessalonicenzen", "2 Tessalonicenzen",
        "1 Timoteüs", "2 Timoteüs", "Titus", "Filemon", "Hebreeën",
        "Jakobus", "1 Petrus", "2 Petrus", "1 Johannes", "2 Johannes",
        "3 Johannes", "Judas", "Openbaring",
    ],
    "modules": {
        "opening_liturgie": {
            "description": "Opening, welkom, mededelingen, collecte, zusterkerken, votum en groet (standaard actief bij start dienst).",
            "triggers": [
                "welkom", "avond", "morgen", "gezamenlijke", "dienst", "mededeling",
                "mededelingen", "diaconie", "collecte", "collectes", "collectezak",
                "voorgaan", "stilte", "groet", "votum", "zuster", "kerkenraad", "orgel",
            ],
            "terms": [
                "votum en groet",
                "diaconie",
                "collectezak",
                "Emmaüskerk",
                "Jacobuskerk",
                "kerkenraad",
                "ouderling",
                "diaken",
                "kindernevendienst",
                "Schootskwartier",
                "Schoorsveld",
                "Red een Kind",
                "voorganger",
                "gezegende dienst",
            ],
        },
        "schrift_evangelie": {
            "description": "Schriftlezing, Bijbelboeken, Bijbelse geografie en kernbegrippen uit het evangelie.",
            "triggers": [
                "lees", "lezen", "psalm", "marcus", "matteüs", "lucas", "johannes",
                "jona", "jesaja", "schriftlezing", "bijbel", "evangelie", "meer",
                "boot", "schip", "golven", "storm", "discipelen", "leerlingen",
                "meester", "kussen", "water", "wind", "profeet",
            ],
            "terms": [
                "Genezaret",
                "Galilea",
                "Kapernaüm",
                "discipelen",
                "Meester",
                "Farizeeën",
                "schriftgeleerden",
                "gelijkenis",
                "Israël",
                "Jeruzalem",
                "Jona",
                "voorsteven",
                "gehoorzamen",
                "wonder",
            ],
        },
        "preek_theologie": {
            "description": "Verkondiging en theologische kernbegrippen.",
            "triggers": [
                "preek", "verkondiging", "geloof", "ongeloof", "hoop", "liefde",
                "koninkrijk", "eeuwig", "troon", "zonde", "kruis", "opstanding",
                "angst", "angstig", "schrik", "vertrouwen", "redder", "verlosser",
            ],
            "terms": [
                "Messias",
                "Redder",
                "Verlosser",
                "Schepper",
                "Immanuël",
                "barmhartigheid",
                "vergeving",
                "trouw",
                "gerechtigheid",
                "heiligheid",
                "almachtig",
                "ontferming",
                "schepping",
                "verbond",
            ],
        },
        "gebed_zegen": {
            "description": "Gebed, voorbede, Onze Vader, zegen en slotlied.",
            "triggers": [
                "bidden", "gebed", "danken", "dank", "voorbede", "vader", "hemel",
                "brood", "vergeef", "amen", "zegen", "slotlied", "laatste", "lied",
                "zingen", "prijzen", "aanbidden", "staande",
            ],
            "terms": [
                "Ga met God",
                "biddend",
                "voorbede",
                "dankgebed",
                "Onze Vader",
                "nodig hebben",
                "vergeving",
                "zegenen",
                "opwekking",
                "pastoraat",
                "troost",
                "nabijheid",
                "eenheid",
            ],
        },
    },
}

# Standard liturgy noise and high-frequency Dutch words that should not occupy Whisper prompt budget
LITURGY_NOISE_WORDS = {
    "welkom", "collecte", "liedboek", "psalm", "psalmen", "vers", "verzen", "amen",
    "liturgie", "zondag", "dienst", "kerkdienst", "kerk", "gemeente", "mededelingen",
    "voorganger", "schriftlezing", "thema", "lezing", "gebed", "zegen", "orgel",
    "piano", "lied", "gezang", "gezangen", "opwekking", "kindernevendienst",
    "intochtslied", "slotlied", "opening", "sluiting", "votum", "groet", "kyrie",
    "gloria", "epistel", "evangelie", "preek", "verkondiging", "dankgebed",
    "voorbede", "voorbeden", "stilte", "muziek", "koor", "band", "piano",
    "ochtenddienst", "avonddienst", "middagdienst", "eindhoven", "schootse",
    "bijbel", "nbv", "nbv21", "hsv", "bgt", "willibrord", "statenvertaling",
    "januari", "februari", "maart", "april", "mei", "juni", "juli", "augustus",
    "september", "oktober", "november", "december", "maandag", "dinsdag",
    "woensdag", "donderdag", "vrijdag", "zaterdag",
    # Nederlandse liedbundel-afkortingen
    "lvdk", "kopw", "opw", "dnp", "hh", "lb", "ps", "gz", "ngb", "wk",
}

DUTCH_COMMON_LONG_WORDS = {
    "nederlandse", "christelijke", "protestantse", "gereformeerde", "verschillende",
    "belangrijke", "bijzondere", "verschillend", "mogelijkheid", "werkelijkheid",
    "samenleving", "verantwoordelijk", "gemeenschap", "ontwikkeling", "geschiedenis",
    "natuurlijk", "eigenlijk", "misschien", "bijvoorbeeld", "vervolgens", "inmiddels",
    "uiteindelijk", "ondertussen", "desondanks", "bovendien", "daarentegen",
    "voornamelijk", "oorspronkelijk", "gezamenlijk", "dagelijkse", "persoonlijke",
    "menselijke", "wereldwijde", "plaatselijke", "landelijke", "toekomstige",
    "aanwezigen", "betrokkenen", "medewerkers", "vrijwilligers", "organisatie",
    "informatie", "activiteiten", "bijeenkomst", "samenkomst", "herinnering",
    "verwachting", "dankbaarheid", "verbondenheid", "betekenis", "vertrouwen",
    "luisteren", "antwoorden", "herkennen", "veranderen", "beschermen", "ontvangen",
    "verkondigen", "voorbereiden", "ondersteunen", "organiseren", "uitnodigen",
}


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extract plain text from a KerkBeamer (or generic) PDF byte stream using pypdf."""
    if not pdf_bytes:
        return ""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "PDF-ondersteuning (pypdf) is niet geïnstalleerd. "
            "Installeer pypdf via 'pip install pypdf' of plak de liturgie als tekst."
        ) from exc

    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages_text: List[str] = []
    for page in reader.pages:
        try:
            txt = page.extract_text() or ""
            if txt.strip():
                pages_text.append(txt.strip())
        except Exception:
            continue
    return "\n\n".join(pages_text).strip()


def parse_glossary_terms(raw_text: str) -> List[str]:
    """Parse a comma/semicolon/newline-separated list of terms cleanly, deduplicated."""
    if not raw_text:
        return []
    cleaned = raw_text.strip()
    # Strip markdown fences or leading explanatory lines if an LLM emitted any
    cleaned = re.sub(r"```[a-zA-Z]*", "", cleaned).replace("```", "")
    parts = re.split(r"[,;\n]+", cleaned)
    terms: List[str] = []
    seen = set()
    for part in parts:
        # Strip bullets, numbering like "1. ", quotes, whitespace
        item = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", part).strip()
        item = item.strip("\"'`()[]{}<>.: ")
        if not item or len(item) < 2 or len(item) > 50:
            continue
        if re.fullmatch(r"[\d\s:.\-/]+", item):
            continue
        key = item.lower()
        if key not in seen:
            seen.add(key)
            terms.append(item)
    return terms


def deduplicate_against_base(
    extra_terms: List[str],
    base_glossary_text: str = "",
    max_terms: int = 15,
) -> List[str]:
    """Filter out duplicates, base glossary terms, and standard liturgy noise."""
    base_set = {t.strip().lower() for t in (base_glossary_text or "").split(",") if t.strip()}
    result: List[str] = []
    seen = set(base_set)
    for term in extra_terms:
        clean = term.strip()
        if not clean:
            continue
        low = clean.lower()
        if low in seen or low in LITURGY_NOISE_WORDS:
            continue
        # Skip single-token pure numbers or timestamps
        if re.fullmatch(r"[\d:.\-/]+", low):
            continue
        seen.add(low)
        result.append(clean)
        if len(result) >= max_terms:
            break
    return result


def extract_glossary_fallback(
    liturgy_text: str,
    base_glossary_text: str = "",
    max_terms: int = 12,
) -> List[str]:
    """Fast local Python fallback (<5 ms) extracting proper names and long rare words from liturgy text."""
    if not liturgy_text or not liturgy_text.strip():
        return []

    candidates: List[str] = []

    # 1. Explicit labeled lines: Voorganger / Thema / Schriftlezing / Collecte
    for line in liturgy_text.splitlines():
        line_s = line.strip()
        if not line_s:
            continue
        m_pred = re.search(
            r"(?i)\b(?:voorganger|predikant|dominee|ds\.?)\s*:?\s*((?:ds\.?[ \t]+)?[A-ZÀ-Ý][\wÀ-ÿ.\-]+(?:[ \t]+(?:(?:van|der|den|de|het|'t|ter|ten)\b|[A-ZÀ-Ý][\wÀ-ÿ.\-]+)){0,4})",
            line_s,
        )
        if m_pred:
            name = re.sub(r"(?i)^ds\.?\s+", "", m_pred.group(1)).strip(" .,;:")
            if name and len(name) >= 3:
                candidates.append(name)

        m_thema = re.search(r"(?i)\bthema\s*:\s*(.+)", line_s)
        if m_thema:
            thema_val = m_thema.group(1).strip(" \"'.,;:")
            # Keep short theme phrases directly or extract capitalized phrases from them
            if 3 <= len(thema_val) <= 32:
                candidates.append(thema_val)

    # 2. Multi-word / mid-sentence capitalized proper names (e.g. "Johannes de Doper", "Lam van God", "Bethanië")
    proper_pattern = re.compile(
        r"(?<=[a-zà-ÿ0-9,;:\(\)\-][ \t])"
        r"([A-ZÀ-Ý][a-zà-ÿëïöüéèêáàâóòôúùûç'-]{2,}"
        r"(?:[ \t]+(?:der|den|de|van|het|ter|ten|op)[ \t]+[A-ZÀ-Ý][a-zà-ÿëïöüéèêáàâóòôúùûç'-]{2,}"
        r"|[ \t]+[A-ZÀ-Ý][a-zà-ÿëïöüéèêáàâóòôúùûç'-]{2,}){0,2})"
    )
    for m in proper_pattern.finditer(liturgy_text):
        phrase = m.group(1).strip(" .,;:!?\"'()")
        if phrase:
            candidates.append(phrase)

    # 3. Long rare words (>= 10 chars) not in common Dutch words or liturgy noise
    word_counts = {}
    for w in re.findall(r"\b[A-Za-zÀ-ÿ][a-zà-ÿëïöüéèêáàâóòôúùûç'-]{9,}\b", liturgy_text):
        low = w.lower()
        if low in LITURGY_NOISE_WORDS or low in DUTCH_COMMON_LONG_WORDS:
            continue
        if low not in word_counts:
            word_counts[low] = [w, 0]
        word_counts[low][1] += 1

    # Prefer words occurring more than once, then longer words
    sorted_long = sorted(
        word_counts.values(),
        key=lambda item: (-item[1], -len(item[0])),
    )
    for word, _ in sorted_long:
        candidates.append(word)

    return deduplicate_against_base(candidates, base_glossary_text=base_glossary_text, max_terms=max_terms)


def truncate_glossary_text(glossary_text: str, max_chars: int = MAX_GLOSSARY_CHARS) -> str:
    """Truncate a comma-separated glossary string cleanly to <= max_chars on a comma or word boundary."""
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

    # Fallback if a single entry exceeds max_chars
    cut = text[:max_chars]
    last_space = cut.rfind(" ")
    if last_space > 0:
        return cut[:last_space].strip(" ,")
    return cut.strip(" ,")


def merge_glossary_text(
    base_glossary_text: str,
    extra_terms: List[str],
    max_chars: int = MAX_GLOSSARY_CHARS,
) -> Tuple[str, List[str]]:
    """Combine base SpGlos.txt with deduplicated extra terms within max_chars budget."""
    base_terms = [p.strip() for p in (base_glossary_text or "").split(",") if p.strip()]
    clean_extra = deduplicate_against_base(extra_terms, base_glossary_text=base_glossary_text, max_terms=20)
    combined = base_terms + clean_extra
    merged_text = truncate_glossary_text(", ".join(combined), max_chars=max_chars)
    merged_phrases = [p.strip() for p in merged_text.split(",") if p.strip()]
    return merged_text, merged_phrases


# ==============================================================================
# External Church Word Bank & Dynamic BPE-Token-Budgeted Whisper Prompt Builder
# ==============================================================================

_BIBLE_BOOK_ALIASES = {
    "jonah": "Jona",
}


def load_word_bank(path: str = "kerk_woordenbank.json") -> Dict[str, Any]:
    """Load external church word bank JSON with safe fallback to DEFAULT_WORD_BANK."""
    candidates: List[str] = []
    if path:
        candidates.append(path)
        if not os.path.isabs(path):
            candidates.append(resource_path(path))
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            candidates.append(os.path.join(project_root, path))

    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            try:
                with open(candidate, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and isinstance(data.get("core"), list) and isinstance(data.get("modules"), dict):
                    merged = copy.deepcopy(DEFAULT_WORD_BANK)
                    merged.update(data)
                    if isinstance(data.get("token_budget"), dict):
                        tb = copy.deepcopy(DEFAULT_WORD_BANK["token_budget"])
                        tb.update(data["token_budget"])
                        merged["token_budget"] = tb
                    return merged
            except Exception:
                continue

    return copy.deepcopy(DEFAULT_WORD_BANK)


def count_prompt_tokens(text: str, tokenizer=None) -> int:
    """Count BPE tokens using model.hf_tokenizer / tiktoken, or conservative Dutch fallback (ceil(len/2.4))."""
    if not text:
        return 0
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        for kwargs in ({"add_special_tokens": False}, {}):
            try:
                enc = tokenizer.encode(text, **kwargs)
                ids = enc.ids if hasattr(enc, "ids") else enc
                if isinstance(ids, (list, tuple)) and len(ids) > 0:
                    return len(ids)
            except TypeError:
                continue
            except Exception:
                break
    return math.ceil(len(text) / 2.4)


def fit_terms_to_tokens(terms: List[str], max_tokens: int, tokenizer=None) -> str:
    """Deduplicate terms case-insensitively and join with ', ' cleanly within max_tokens."""
    if not terms or max_tokens <= 0:
        return ""
    kept: List[str] = []
    seen = set()
    for raw_term in terms:
        term = str(raw_term or "").strip()
        if not term:
            continue
        low = term.lower()
        if low in seen:
            continue
        candidate = ", ".join(kept + [term])
        if count_prompt_tokens(candidate, tokenizer=tokenizer) <= max_tokens:
            kept.append(term)
            seen.add(low)
        else:
            break
    return ", ".join(kept)


def trim_prev_context_to_tokens(text: str, max_tokens: int, tokenizer=None) -> str:
    """Keep the most recent words of text that fit cleanly within max_tokens on a word boundary."""
    clean = (text or "").strip()
    if not clean or max_tokens <= 0:
        return ""
    if count_prompt_tokens(clean, tokenizer=tokenizer) <= max_tokens:
        return clean

    words = clean.split()
    if not words:
        return ""

    # Binary search for the maximum suffix length (in words) that fits within max_tokens
    lo, hi = 1, len(words)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = " ".join(words[-mid:])
        if count_prompt_tokens(cand, tokenizer=tokenizer) <= max_tokens:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def select_dynamic_module(
    word_bank: Dict[str, Any],
    recent_texts: Optional[List[str]],
    current_module: str = "opening_liturgie",
) -> Tuple[str, List[str]]:
    """Select the most relevant liturgical module from recent speech and pin mentioned Dutch Bible books."""
    modules = (word_bank or DEFAULT_WORD_BANK).get("modules") or DEFAULT_WORD_BANK["modules"]
    if not modules:
        return current_module, []

    fallback_mod = current_module if current_module in modules else next(iter(modules.keys()))
    window = " ".join(t for t in (recent_texts or []) if t).lower()
    window_words = set(re.findall(r"[a-zà-ÿ0-9']+", window))

    best_module = fallback_mod
    best_score = -1.0

    for mod_name, mod_cfg in modules.items():
        score = 0.5 if mod_name == fallback_mod else 0.0
        for trig in mod_cfg.get("triggers", []):
            t_low = str(trig).lower().strip()
            if not t_low:
                continue
            if " " in t_low:
                if t_low in window:
                    score += 1.0
            else:
                if t_low in window_words:
                    score += 1.0
        if score > best_score:
            best_score = score
            best_module = mod_name

    # Pin any mentioned Dutch Bible book (including aliases like jonah -> Jona) at the front
    pinned_books: List[str] = []
    pinned_lower = set()
    if window:
        for alias, canonical in _BIBLE_BOOK_ALIASES.items():
            if alias in window_words and canonical.lower() not in pinned_lower:
                pinned_books.append(canonical)
                pinned_lower.add(canonical.lower())
        for book in (word_bank or DEFAULT_WORD_BANK).get("bible_books_nl", []):
            b_str = str(book).strip()
            b_low = b_str.lower()
            if not b_low or b_low in pinned_lower:
                continue
            if " " in b_low:
                if re.search(rf"\b{re.escape(b_low)}\b", window):
                    pinned_books.append(b_str)
                    pinned_lower.add(b_low)
            else:
                if b_low in window_words:
                    pinned_books.append(b_str)
                    pinned_lower.add(b_low)

    mod_terms = [str(t).strip() for t in modules[best_module].get("terms", []) if str(t).strip()]
    dynamic_terms: List[str] = list(pinned_books)
    for term in mod_terms:
        if term.lower() not in pinned_lower:
            dynamic_terms.append(term)
            pinned_lower.add(term.lower())

    return best_module, dynamic_terms


def build_dynamic_whisper_prompt(
    extra_glossary_terms: Optional[List[str]] = None,
    base_glossary_text: str = "",
    last_transcript: str = "",
    recent_texts: Optional[List[str]] = None,
    current_module: str = "opening_liturgie",
    word_bank: Optional[Dict[str, Any]] = None,
    tokenizer=None,
    max_tokens: int = MAX_WHISPER_PROMPT_TOKENS,
) -> Tuple[str, str, Dict[str, Any]]:
    """Build a BPE-token-budgeted Whisper initial_prompt guaranteed to stay <= max_tokens (default 220)."""
    wb = word_bank or DEFAULT_WORD_BANK
    tb = wb.get("token_budget") or DEFAULT_WORD_BANK["token_budget"]
    core_max = int(tb.get("core_max_tokens", 45))
    pdf_max = int(tb.get("pdf_max_tokens", 45))
    dynamic_max = int(tb.get("dynamic_max_tokens", 48))
    min_prev = int(tb.get("min_prev_context_tokens", 80))

    # 1. Compact fixed core
    core_terms = [str(t).strip() for t in wb.get("core", DEFAULT_WORD_BANK["core"]) if str(t).strip()]
    core_str = fit_terms_to_tokens(core_terms, core_max, tokenizer=tokenizer)
    used_lower = {t.strip().lower() for t in core_str.split(",") if t.strip()}

    # 2. PDF / manual extra terms (with backwards-compat fallback to non-core terms in base_glossary_text)
    raw_extra: List[str] = [str(t).strip() for t in (extra_glossary_terms or []) if str(t).strip()]
    if not raw_extra and base_glossary_text:
        raw_extra = [p.strip() for p in base_glossary_text.split(",") if p.strip()]
    pdf_candidates = [t for t in raw_extra if t.lower() not in used_lower]
    pdf_str = fit_terms_to_tokens(pdf_candidates, pdf_max, tokenizer=tokenizer)
    for t in pdf_str.split(","):
        if t.strip():
            used_lower.add(t.strip().lower())

    # 3. Dynamic module selection based on recent speech + last_transcript
    context_texts: List[str] = [t for t in (recent_texts or []) if t]
    if last_transcript and (not context_texts or context_texts[-1] != last_transcript):
        context_texts.append(last_transcript)
    active_module, dynamic_candidates = select_dynamic_module(wb, context_texts, current_module=current_module)
    dyn_filtered = [t for t in dynamic_candidates if t.lower() not in used_lower]
    dyn_str = fit_terms_to_tokens(dyn_filtered, dynamic_max, tokenizer=tokenizer)

    # Combine glossary sections and guarantee >= min_prev tokens remain for prev_context
    glossary_terms_combined: List[str] = []
    for section in (core_str, pdf_str, dyn_str):
        if section:
            glossary_terms_combined.extend([p.strip() for p in section.split(",") if p.strip()])

    glossary_budget_cap = max(0, max_tokens - min_prev - 1) if max_tokens > min_prev + 1 else max_tokens
    glossary_str = fit_terms_to_tokens(glossary_terms_combined, glossary_budget_cap, tokenizer=tokenizer)
    glossary_tokens = count_prompt_tokens(glossary_str, tokenizer=tokenizer)

    # 4. Remaining budget for last_transcript (guaranteed >= min_prev when glossary <= glossary_budget_cap)
    sep_tokens = 1 if glossary_str else 0
    prev_budget = max(0, max_tokens - glossary_tokens - sep_tokens)
    prev_str = trim_prev_context_to_tokens(last_transcript, prev_budget, tokenizer=tokenizer)

    prompt_text = f"{glossary_str} {prev_str}".strip() if (glossary_str and prev_str) else (glossary_str or prev_str)

    # Hard invariant guard: handle any BPE boundary merge adding +1 token across join
    while prompt_text and count_prompt_tokens(prompt_text, tokenizer=tokenizer) > max_tokens:
        if prev_str:
            prev_words = prev_str.split()
            prev_str = " ".join(prev_words[1:]) if len(prev_words) > 1 else ""
            prompt_text = f"{glossary_str} {prev_str}".strip() if (glossary_str and prev_str) else (glossary_str or prev_str)
        elif glossary_str:
            g_parts = [p.strip() for p in glossary_str.split(",") if p.strip()]
            glossary_str = ", ".join(g_parts[:-1]) if len(g_parts) > 1 else ""
            prompt_text = glossary_str
        else:
            break

    glossary_tokens = count_prompt_tokens(glossary_str, tokenizer=tokenizer)
    prev_tokens = count_prompt_tokens(prev_str, tokenizer=tokenizer)
    total_tokens = count_prompt_tokens(prompt_text, tokenizer=tokenizer)

    stats = {
        "glossary_tokens": glossary_tokens,
        "prev_tokens": prev_tokens,
        "total_tokens": total_tokens,
        "module": active_module,
    }
    return prompt_text, active_module, stats
