"""What the vault is about, from what Grimore already indexed.

``ask`` answers from the few passages most similar to a question, so it
cannot answer "what are my notes about?": no five passages summarise a
vault. The overview answers it from the metadata instead: categories with
note counts, the most-used tags and each shown note's one-line summary.
It needs no model call, so it is instant and never fails on weak hardware.

Categories and tags come from the index. Summaries are not stored there;
they are read from the note's frontmatter (Markdown) or its sidecar (other
formats), and only for the notes the overview shows.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import frontmatter

from grimore.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class OverviewNote:
    title: str
    summary: str
    format: str


@dataclass(frozen=True)
class OverviewCategory:
    """``name`` is the category path; ``""`` holds the uncategorised notes."""

    name: str
    count: int
    notes: list[OverviewNote] = field(default_factory=list)


@dataclass(frozen=True)
class VaultOverview:
    total: int
    formats: dict[str, int]
    categories: list[OverviewCategory]
    top_tags: list[tuple[str, int]]
    distinct_tags: int

    @property
    def uncategorised(self) -> int:
        return next((c.count for c in self.categories if not c.name), 0)


# Whole questions about the vault as a whole, after normalising (lowercase, no
# accents, punctuation as spaces). Matching the whole question keeps
# precision high: "que hay en mis notas sobre ranas" names a topic and still
# goes to ask. A miss costs nothing worse than today's ask answer.
_NOTES = r"(?:todas )?(?:mis|las) notas"
_VAULT = r"(?:mi|el) (?:vault|boveda|obsidian)"
_VAULT_QUESTIONS = [re.compile(rf"^{pattern}$") for pattern in (
    rf"(?:de |sobre )?que (?:tratan|trata|van|hablan|son|contienen|cubren) {_NOTES}",
    rf"(?:que|cuales) (?:temas|cosas) (?:hay|tengo|tratan|cubren|tocan|guardo) (?:en )?{_NOTES}",
    rf"que (?:hay|tengo|guardo) en (?:{_NOTES}|{_VAULT})",
    rf"de que (?:va|trata) {_VAULT}",
    rf"(?:dame |haz |hazme )?(?:un |una )?(?:resumen|panorama|vista general) de (?:{_NOTES}|{_VAULT})",
    rf"resume(?:me)? (?:{_NOTES}|{_VAULT})",
    r"what (?:are|do) (?:all )?my notes (?:about|cover|contain)",
    r"what (?:s|is) in my (?:vault|notes)",
    r"what topics (?:are in|do) my notes(?: cover)?",
    r"(?:give me )?(?:an |a )?(?:overview|summary) of (?:all )?my (?:notes|vault)",
    r"summari[sz]e (?:all )?my (?:notes|vault)",
)]


def is_vault_question(text: str) -> bool:
    """True for questions about the whole vault, which ``overview`` answers."""
    folded = unicodedata.normalize("NFKD", text.lower())
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    words = " ".join(re.sub(r"[^a-z0-9]+", " ", folded).split())
    return any(pattern.match(words) for pattern in _VAULT_QUESTIONS)


def _summary(path: Optional[str]) -> str:
    """The ``summary`` field of a note's frontmatter, or ``""``."""
    if not path:
        return ""
    try:
        value = frontmatter.load(Path(path)).metadata.get("summary")
    except Exception as exc:  # unreadable, moved or not YAML: show no summary
        logger.debug("overview_summary_unavailable", path=path, error=str(exc))
        return ""
    return " ".join(value.split()) if isinstance(value, str) else ""


def build_overview(db, *, per_category: int = 5, top_tags: int = 15) -> VaultOverview:
    """Summarise the indexed vault; show at most ``per_category`` notes each."""
    rows = db.get_overview_rows()

    formats: dict[str, int] = {}
    grouped: dict[str, list[tuple]] = {}
    for title, category, fmt, path, sidecar in rows:
        formats[fmt] = formats.get(fmt, 0) + 1
        grouped.setdefault(category, []).append((title, fmt, path, sidecar))

    # Largest categories first; the uncategorised group always goes last.
    order = sorted(grouped, key=lambda name: (name == "", -len(grouped[name]), name.lower()))
    categories = []
    for name in order:
        members = grouped[name]
        shown = [
            OverviewNote(
                title=title or Path(path).stem,
                summary=_summary(path if fmt == "md" else sidecar),
                format=fmt,
            )
            for title, fmt, path, sidecar in members[:max(per_category, 0)]
        ]
        categories.append(OverviewCategory(name=name, count=len(members), notes=shown))

    return VaultOverview(
        total=len(rows),
        formats=dict(sorted(formats.items(), key=lambda item: (-item[1], item[0]))),
        categories=categories,
        top_tags=db.get_tag_frequency(limit=top_tags) if top_tags > 0 else [],
        distinct_tags=db.get_tag_count(),
    )
