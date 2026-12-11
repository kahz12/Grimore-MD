"""
Sidecar / inline routing tests for FrontmatterWriter and LinkInjector.

Pins down: Markdown notes are written inline in the source file; every other
format routes through a mirrored sidecar tree at
``<vault>/<sidecar_dir>/<rel>.md``; ``write_sidecars=false`` is a clean
no-op; dry-run never touches disk; reruns merge cleanly without losing
user edits to sidecar bodies.
"""
from __future__ import annotations

from pathlib import Path

import frontmatter
import pytest

from grimore.ingest.parser import ParsedNote
from grimore.output.change_journal import ChangeJournal
from grimore.output.frontmatter_writer import FrontmatterWriter, SIDECAR_FLAG_KEY
from grimore.output.link_injector import LinkInjector


def _note(path: Path, *, fmt: str, title: str = "T",
          content: str = "body", content_hash: str = "ch",
          file_hash: str = "fh") -> ParsedNote:
    return ParsedNote(
        path=path,
        title=title,
        metadata={},
        content=content,
        content_hash=content_hash,
        format=fmt,
        file_hash=file_hash,
    )


# ── FrontmatterWriter ────────────────────────────────────────────────────


@pytest.mark.parametrize("fmt", ["md", "txt"])
def test_metadata_write_errors_reach_the_indexer(tmp_path, monkeypatch, fmt):
    src = tmp_path / f"note.{fmt}"
    src.write_text("Original document.\n")
    before = src.read_bytes()

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("grimore.output.frontmatter_writer.atomic_write", fail_write)
    with pytest.raises(OSError, match="disk full"):
        FrontmatterWriter().write_metadata(
            _note(src, fmt=fmt), {"tags": ["new"]},
            vault_root=tmp_path, dry_run=False,
        )
    assert src.read_bytes() == before


class TestFrontmatterWriterInline:
    def test_md_routes_to_source_file(self, tmp_path):
        src = tmp_path / "note.md"
        src.write_text("---\ntitle: T\n---\nbody\n")
        note = _note(src, fmt="md")
        target = FrontmatterWriter().write_metadata(
            note, {"tags": ["a", "b"]},
            vault_root=tmp_path, dry_run=False,
        )
        assert target == src
        # Frontmatter merged in place; body preserved.
        post = frontmatter.load(src)
        assert post.metadata["tags"] == ["a", "b"]
        assert "body" in post.content
        # No sidecar created for MD.
        sidecar_root = tmp_path / ".grimore" / "sidecars"
        assert not sidecar_root.exists()

    def test_md_dry_run_returns_none(self, tmp_path):
        src = tmp_path / "note.md"
        src.write_text("---\n---\nbody\n")
        target = FrontmatterWriter().write_metadata(
            _note(src, fmt="md"), {"tags": ["x"]},
            vault_root=tmp_path, dry_run=True,
        )
        assert target is None
        # Source untouched.
        post = frontmatter.load(src)
        assert "tags" not in post.metadata

    def test_preview_describes_target_and_fields_without_writing(self, tmp_path):
        src = tmp_path / "note.md"
        src.write_text("---\ntags: [old]\n---\nbody\n", encoding="utf-8")
        note = _note(src, fmt="md")
        note.metadata = {"tags": ["old"]}
        before = src.read_bytes()

        preview = FrontmatterWriter().preview_metadata(
            note, {"tags": ["new"], "summary": "draft"},
            vault_root=tmp_path,
        )

        assert preview == {
            "target": str(src),
            "action": "update",
            "fields": [
                {"name": "tags", "before": ["old"], "after": ["new"]},
                {"name": "summary", "before": None, "after": "draft"},
            ],
        }
        assert src.read_bytes() == before

    def test_journal_restores_writer_change_from_copy(self, tmp_path):
        vault = tmp_path / "vault"
        vault.mkdir()
        src = vault / "note.md"
        src.write_text("---\ntags: [old]\n---\nbody\n", encoding="utf-8")
        before = src.read_bytes()
        journal = ChangeJournal(vault, storage_root=tmp_path / "history")
        change_id = journal.start("scan")

        FrontmatterWriter().write_metadata(
            _note(src, fmt="md"), {"tags": ["new"]},
            vault_root=vault, dry_run=False, change_journal=journal,
        )
        journal.finish()
        assert frontmatter.load(src).metadata["tags"] == ["new"]

        journal.restore(change_id)
        assert src.read_bytes() == before


class TestFrontmatterWriterSidecar:
    def test_extraction_refresh_does_not_create_partial_sidecar(self, tmp_path):
        source = tmp_path / "book.pdf"
        source.write_bytes(b"placeholder")
        note = _note(source, fmt="pdf")

        result = FrontmatterWriter().refresh_extraction_metadata(
            note, {"status": "partial", "issues": []},
            vault_root=tmp_path, dry_run=False,
        )

        assert result is None
        assert not (tmp_path / ".grimore" / "sidecars" / "book.pdf.md").exists()

    def test_sidecar_preview_includes_managed_fields(self, tmp_path):
        source = tmp_path / "Books" / "spec.pdf"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"%PDF-1.4 fake")
        note = _note(source, fmt="pdf")

        preview = FrontmatterWriter().preview_metadata(
            note, {"summary": "draft"}, vault_root=tmp_path,
        )

        assert preview["action"] == "create"
        fields = {item["name"]: item["after"] for item in preview["fields"]}
        assert fields["summary"] == "draft"
        assert fields["source"] == str(source)
        assert fields["format"] == "pdf"
        assert fields["content_hash"] == note.content_hash
        assert fields["grimore_sidecar"] is True
        assert fields["title"] == note.title

    def test_non_md_creates_sidecar_in_mirrored_tree(self, tmp_path):
        src = tmp_path / "Books" / "spec.pdf"
        src.parent.mkdir(parents=True)
        src.write_bytes(b"%PDF-1.4 fake")
        note = _note(src, fmt="pdf", title="Spec", content_hash="ch1", file_hash="fh1")

        target = FrontmatterWriter().write_metadata(
            note, {"tags": ["specs"]},
            vault_root=tmp_path, dry_run=False,
        )
        expected = tmp_path / ".grimore" / "sidecars" / "Books" / "spec.pdf.md"
        assert target == expected
        assert expected.exists()

        post = frontmatter.load(expected)
        assert post.metadata["tags"] == ["specs"]
        assert post.metadata["source"] == str(src)
        assert post.metadata["format"] == "pdf"
        assert post.metadata["content_hash"] == "ch1"
        assert post.metadata["file_hash"] == "fh1"
        assert post.metadata[SIDECAR_FLAG_KEY] is True
        assert "body" in post.content

    def test_non_md_dry_run_creates_nothing(self, tmp_path):
        src = tmp_path / "a.pdf"
        src.write_bytes(b"%PDF")
        target = FrontmatterWriter().write_metadata(
            _note(src, fmt="pdf"), {"tags": ["t"]},
            vault_root=tmp_path, dry_run=True,
        )
        assert target is None
        assert not (tmp_path / ".grimore" / "sidecars").exists()

    def test_write_sidecars_false_returns_none(self, tmp_path):
        src = tmp_path / "a.pdf"
        src.write_bytes(b"%PDF")
        target = FrontmatterWriter().write_metadata(
            _note(src, fmt="pdf"), {"tags": ["t"]},
            vault_root=tmp_path, write_sidecars=False, dry_run=False,
        )
        assert target is None
        assert not (tmp_path / ".grimore" / "sidecars").exists()

    def test_rerun_merges_without_losing_user_body(self, tmp_path):
        src = tmp_path / "doc.docx"
        src.write_bytes(b"PK\x03\x04 fake")
        note = _note(src, fmt="docx", title="Doc")
        sidecar = FrontmatterWriter().write_metadata(
            note, {"tags": ["v1"]}, vault_root=tmp_path, dry_run=False,
        )

        # Simulate a user editing the sidecar body to add notes.
        post = frontmatter.load(sidecar)
        post.content = post.content + "\n\nUser-added notes go here.\n"
        sidecar.write_text(frontmatter.dumps(post))

        # Second scan with updated tags.
        FrontmatterWriter().write_metadata(
            note, {"tags": ["v2"], "summary": "fresh"},
            vault_root=tmp_path, dry_run=False,
        )
        post2 = frontmatter.load(sidecar)
        assert post2.metadata["tags"] == ["v2"]
        assert post2.metadata["summary"] == "fresh"
        # User text survives the merge.
        assert "User-added notes" in post2.content

    def test_rerun_refreshes_extracted_text_without_losing_user_text(self, tmp_path):
        src = tmp_path / "doc.pdf"
        src.write_bytes(b"%PDF")
        writer = FrontmatterWriter()
        sidecar = writer.write_metadata(
            _note(src, fmt="pdf", content="old extracted"),
            {"tags": ["v1"]}, vault_root=tmp_path, dry_run=False,
        )
        post = frontmatter.load(sidecar)
        post.content += "\n\nMy annotation"
        sidecar.write_text(frontmatter.dumps(post), encoding="utf-8")

        writer.write_metadata(
            _note(src, fmt="pdf", content="new extracted"),
            {"tags": ["v2"]}, vault_root=tmp_path, dry_run=False,
        )

        refreshed = frontmatter.load(sidecar).content
        assert "new extracted" in refreshed
        assert "old extracted" not in refreshed
        assert "My annotation" in refreshed

    def test_missing_vault_root_for_non_md_raises(self, tmp_path):
        src = tmp_path / "a.pdf"
        src.write_bytes(b"%PDF")
        with pytest.raises(ValueError, match="vault_root"):
            FrontmatterWriter().write_metadata(
                _note(src, fmt="pdf"), {"tags": ["t"]},
                vault_root=None, dry_run=False,
            )


# ── LinkInjector ─────────────────────────────────────────────────────────


class TestLinkInjectorSidecarMode:
    def test_md_writes_into_source(self, tmp_path):
        src = tmp_path / "n.md"
        src.write_text("body\n")
        injector = LinkInjector()
        target = injector.inject_for(
            source_path=src, format="md",
            connections=[{"title": "Other", "reason": "rel"}],
            vault_root=tmp_path, dry_run=False,
        )
        assert target == src
        text = src.read_text()
        assert "Suggested Connections" in text
        assert "[[Other]]" in text

    def test_non_md_writes_into_existing_sidecar(self, tmp_path):
        # Materialise sidecar first via the writer.
        src = tmp_path / "Books" / "x.pdf"
        src.parent.mkdir(parents=True)
        src.write_bytes(b"%PDF")
        sidecar = FrontmatterWriter().write_metadata(
            _note(src, fmt="pdf"), {"tags": ["t"]},
            vault_root=tmp_path, dry_run=False,
        )
        assert sidecar is not None and sidecar.exists()

        target = LinkInjector().inject_for(
            source_path=src, format="pdf",
            connections=[{"title": "Sibling"}],
            sidecar_path=sidecar, dry_run=False,
        )
        assert target == sidecar
        body = sidecar.read_text()
        assert "Suggested Connections" in body
        assert "[[Sibling]]" in body
        # Original binary must NOT have been touched.
        assert src.read_bytes() == b"%PDF"

    def test_non_md_skips_when_sidecar_absent(self, tmp_path):
        src = tmp_path / "x.pdf"
        src.write_bytes(b"%PDF")
        target = LinkInjector().inject_for(
            source_path=src, format="pdf",
            connections=[{"title": "Y"}],
            vault_root=tmp_path, dry_run=False,
        )
        assert target is None  # logged as link_inject_skipped
        assert not (tmp_path / ".grimore").exists()

    def test_dry_run_writes_nothing(self, tmp_path):
        src = tmp_path / "n.md"
        src.write_text("body\n")
        before = src.read_text()
        LinkInjector().inject_for(
            source_path=src, format="md",
            connections=[{"title": "Other"}],
            vault_root=tmp_path, dry_run=True,
        )
        assert src.read_text() == before


# ── Diagnostics stay out of the user's Markdown ──────────────────────────


def test_markdown_frontmatter_never_gets_diagnostics(tmp_path):
    src = tmp_path / "note.md"
    src.write_text(
        "---\ntags: [old]\nmine: keep\nsection_analysis:\n  analyzed_parts: 12\n---\nBody.\n"
    )
    updates = {
        "tags": ["new"], "summary": "S", "category": "History",
        "section_analysis": {"analyzed_parts": 4},
        "extraction": {"status": "partial", "issues": []},
    }

    FrontmatterWriter().write_metadata(
        _note(src, fmt="md"), updates, vault_root=tmp_path, dry_run=False,
    )

    meta = frontmatter.load(src).metadata
    assert meta["tags"] == ["new"]
    assert meta["mine"] == "keep"
    assert "section_analysis" not in meta
    assert "extraction" not in meta


def test_sidecars_keep_the_diagnostics(tmp_path):
    src = tmp_path / "doc.txt"
    src.write_text("Text.\n")

    sidecar = FrontmatterWriter().write_metadata(
        _note(src, fmt="txt"),
        {"tags": ["t"], "section_analysis": {"analyzed_parts": 4}},
        vault_root=tmp_path, dry_run=False,
    )

    assert frontmatter.load(sidecar).metadata["section_analysis"] == {"analyzed_parts": 4}


def test_preview_shows_old_diagnostics_being_removed(tmp_path):
    src = tmp_path / "note.md"
    src.write_text("---\nsection_analysis:\n  analyzed_parts: 12\n---\nBody.\n")
    note = _note(src, fmt="md")
    note.metadata = {"section_analysis": {"analyzed_parts": 12}}

    preview = FrontmatterWriter().preview_metadata(
        note, {"tags": ["t"], "section_analysis": {"analyzed_parts": 4}},
        vault_root=tmp_path,
    )

    fields = {field["name"]: field for field in preview["fields"]}
    assert fields["section_analysis"]["after"] is None
    assert fields["tags"]["after"] == ["t"]
