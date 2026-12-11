"""Grimore's own Suggested Connections section is never read back as content.

If it were, other notes' titles would leak into the note's summary and tags,
its embedding would drift towards the notes it already links to (so
``connect`` keeps suggesting them), and every ``connect`` run would change the
content hash and force a re-tag on the next scan.
"""
from __future__ import annotations

from grimore.ingest.parser import MarkdownParser
from grimore.output.link_injector import LinkInjector, strip_injected_links

_BODY = "# Rome\n\nThe Empire and its frontier.\n\n## Limes\n\nWalls and camps.\n"


def _inject(path, titles):
    LinkInjector().inject_links(
        path, [{"title": title, "reason": "High semantic similarity."} for title in titles],
        dry_run=False,
    )


def test_injected_links_change_neither_content_nor_hash(tmp_path):
    note_path = tmp_path / "rome.md"
    note_path.write_text("---\ntags: [rome]\n---\n" + _BODY, encoding="utf-8")
    before = MarkdownParser().parse_file(note_path)

    _inject(note_path, ["Socrates", "Gothic Architecture"])
    assert "Suggested Connections" in note_path.read_text(encoding="utf-8")
    after = MarkdownParser().parse_file(note_path)

    assert after.content_hash == before.content_hash
    assert "Socrates" not in after.content
    assert all("Socrates" not in section.text for section in after.sections)
    assert [section.heading for section in after.sections] == [
        section.heading for section in before.sections
    ]


def test_reinjection_keeps_the_hash_stable(tmp_path):
    note_path = tmp_path / "rome.md"
    note_path.write_text(_BODY, encoding="utf-8")
    _inject(note_path, ["Socrates"])
    first = MarkdownParser().parse_file(note_path).content_hash

    _inject(note_path, ["Artificial Intelligence", "Gothic Architecture"])

    assert MarkdownParser().parse_file(note_path).content_hash == first


def test_user_text_after_the_section_is_kept():
    text = "Intro.\n\n## 🔗 Suggested Connections\n- [[A]] — x\n\nMy own closing words."

    assert strip_injected_links(text) == "Intro.\n\nMy own closing words."


def test_a_note_without_the_section_is_untouched():
    text = "Intro.\n\n## Connections I wrote myself\n- [[A]]\n"

    assert strip_injected_links(text) == text


def test_a_section_at_the_start_of_the_body_is_removed():
    assert strip_injected_links("## 🔗 Suggested Connections\n- [[A]] — x\n") == ""
