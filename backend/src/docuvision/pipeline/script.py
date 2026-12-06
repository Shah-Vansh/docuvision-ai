"""Script detection from recognised text, by Unicode block.

Only valid for text that already exists (a PDF text layer or OCR output). Choosing the
recogniser before OCR needs an image classifier, which arrives in a later phase.
"""

from collections import Counter

from docuvision.pipeline.schemas import Script

_LANGUAGE_BY_SCRIPT: dict[Script, str] = {"latin": "en", "devanagari": "hi", "gujarati": "gu"}


def char_script(ch: str) -> Script | None:
    code = ord(ch)
    if 0x0900 <= code <= 0x097F or 0xA8E0 <= code <= 0xA8FF:
        return "devanagari"
    if 0x0A80 <= code <= 0x0AFF:
        return "gujarati"
    if ch.isascii() and ch.isalpha():
        return "latin"
    return None  # digits, punctuation and spaces belong to every script


def detect_script(text: str) -> Script:
    counts = Counter(s for s in map(char_script, text) if s is not None)
    if not counts:
        return "unknown"
    return counts.most_common(1)[0][0]


def languages_for(scripts: set[Script]) -> list[str]:
    """Language codes for the scripts seen (Devanagari is reported as Hindi)."""
    return sorted(_LANGUAGE_BY_SCRIPT[s] for s in scripts if s in _LANGUAGE_BY_SCRIPT)
