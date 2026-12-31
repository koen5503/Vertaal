"""Liturgy PDF extraction, local fallback glossary mining, and Whisper prompt budget guards."""

import io
import re
from typing import List, Tuple

MAX_GLOSSARY_CHARS = 620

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
