"""Tags reuse the vault's vocabulary so they connect notes.

In one test vault the tagger produced 86 distinct tags for 13 notes; nearly
all labelled a single note, and a tag on one note connects nothing. Several
also just repeated the category ("history" on notes filed under History).
"""
from __future__ import annotations

from types import SimpleNamespace

from grimore.cognition.tagger import Tagger, known_tags_for, tag_document
from grimore.ingest.adapters.base import ExtractedSection
from grimore.memory.db import Database
from grimore.memory.taxonomy import Taxonomy, VaultTaxonomy


class _Router:
    """Answers every tagging call with ``response`` and records the prompts."""

    def __init__(self, response):
        self.response = response
        self.prompts: list[str] = []

    def complete(self, prompt, system_prompt=""):
        self.prompts.append(prompt)
        if prompt.startswith("Combine the section summaries"):
            return {"summary": "Combined", "sources": ["s1"]}
        return dict(self.response)


def _tagger(response, taxonomy: VaultTaxonomy | None = None):
    router = _Router(response)
    return Tagger(None, router, taxonomy or VaultTaxonomy()), router


def test_the_prompt_offers_the_known_tags():
    tagger, router = _tagger({"tags": ["rome"], "summary": "S", "category": "History"})

    tagger.tag_note("A short note about Rome.", known_tags=["roman-empire", "philosophy"])

    assert "Tags already used in this vault" in router.prompts[0]
    assert "roman-empire, philosophy" in router.prompts[0]


def test_no_known_tags_means_no_vocabulary_line():
    tagger, router = _tagger({"tags": ["rome"], "summary": "S", "category": "History"})

    tagger.tag_note("A short note about Rome.")

    assert "Tags already used" not in router.prompts[0]


def test_a_plural_variant_takes_the_vaults_spelling():
    tagger, _ = _tagger({"tags": ["frog", "amphibians", "mucus"], "summary": "S", "category": "Science"})

    result = tagger.tag_note("Frogs.", known_tags=["frogs", "amphibian"])

    assert result["tags"] == ["frogs", "amphibian", "mucus"]


def test_tags_that_repeat_the_category_are_dropped():
    tagger, _ = _tagger({"tags": ["history", "roman-empire", "History"], "summary": "S", "category": "History"})

    result = tagger.tag_note("Rome.")

    assert result["category"] == "History"
    assert result["tags"] == ["roman-empire"]


def test_every_level_of_a_category_path_counts():
    taxonomy = VaultTaxonomy()
    taxonomy.categories.add("Science/Biology")
    tagger, _ = _tagger(
        {"tags": ["science", "biology", "frogs"], "summary": "S", "category": "Science/Biology"},
        taxonomy,
    )

    result = tagger.tag_note("Frogs.")

    assert result["tags"] == ["frogs"]


def test_long_notes_drop_the_final_category_after_voting():
    tagger, router = _tagger({"tags": ["history", "rome", "army"], "summary": "S", "category": "History"})
    note = SimpleNamespace(sections=[
        ExtractedSection(f"part {index} " * 400, page=index + 1) for index in range(4)
    ])

    result = tag_document(tagger, note, "part " * 4000, known_tags=["rome"])

    assert result["category"] == "History"
    assert "history" not in result["tags"]
    assert result["tags"][:2] == ["rome", "army"]
    assert all("Tags already used in this vault" in p for p in router.prompts if p.startswith("Content:"))


def test_known_tags_put_the_controlled_vocabulary_first(tmp_path):
    db = Database(str(tmp_path / "grimore.db"))
    for index, tags in enumerate([["frogs", "biology"], ["frogs"], ["rome"]]):
        note_id = db.upsert_note(str(tmp_path / f"n{index}.md"), f"N{index}", f"h{index}")
        db.upsert_tags(note_id, tags)
    taxonomy = VaultTaxonomy(tags=Taxonomy(["philosophy", "frogs"]))

    known = known_tags_for(db, taxonomy, limit=4)

    assert known == ["philosophy", "frogs", "biology", "rome"]


def test_known_tags_are_best_effort():
    class BrokenDB:
        def get_tag_frequency(self, limit):
            raise RuntimeError("locked")

    assert known_tags_for(BrokenDB(), VaultTaxonomy(tags=Taxonomy(["philosophy"]))) == ["philosophy"]
    assert known_tags_for(None, None) == []
