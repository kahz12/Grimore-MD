"""Name the language of a note or a question from its function words.

Small models follow an explicit language far better than "the same language
as the note" or "the language of the question": with English instructions,
qwen2.5:3b drifted to English for Spanish notes and Spanish questions alike.
These helpers supply the name so prompts can say it outright. Only Spanish
and English are told apart; anything else is ``None`` and callers fall back
to their generic rule.
"""
from __future__ import annotations

import re
from typing import Optional

# Words shared by both languages ("a", "no") are left out.
_FUNCTION_WORDS = {
    "Spanish": frozenset(
        "el la los las de del que y en un una por para con es se su al lo como más "
        "pero sus ya este esta entre cuando muy sin sobre también hasta hay donde "
        "desde son fue o ni".split()),
    "English": frozenset(
        "the of and to in is that for it as was with be by on this are or from at "
        "which but have an they were there been all their can has more would its "
        "also than what when who will into".split()),
}
# Questions are short, so they also count the words questions are made of.
_QUESTION_WORDS = {
    "Spanish": frozenset(
        "qué cuál cuáles cómo cuándo cuánto cuántos dónde quién quiénes mi mis tu tus "
        "tengo tienen tratan habla hablan sé".split()),
    "English": frozenset(
        "how where why whom whose my your do does did i about".split()),
}
_PROSE_WORD = re.compile(r"[a-záéíóúüñ]+")


def _pick(counts: dict[str, int], minimum: int) -> Optional[str]:
    best = max(counts, key=counts.__getitem__)
    others = sum(counts.values()) - counts[best]
    if counts[best] < minimum or counts[best] < 2 * others:
        return None
    return best


def note_language(text: str) -> Optional[str]:
    """Name the note's language when its function words clearly say so."""
    words = _PROSE_WORD.findall(text.lower())
    return _pick({name: sum(w in vocab for w in words) for name, vocab in _FUNCTION_WORDS.items()}, 5)


def question_language(text: str) -> Optional[str]:
    """Name a short question's language; an opening ¿ or ¡ counts for Spanish."""
    words = _PROSE_WORD.findall(text.lower())
    counts = {
        name: sum(w in _FUNCTION_WORDS[name] or w in _QUESTION_WORDS[name] for w in words)
        for name in _FUNCTION_WORDS
    }
    if "¿" in text or "¡" in text:
        counts["Spanish"] += 2
    return _pick(counts, 2)
