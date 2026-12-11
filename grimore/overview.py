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
