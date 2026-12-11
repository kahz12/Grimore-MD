"""The vault overview answers "what are my notes about?" from the index.

``ask`` sees only the passages closest to a question, so it answered that
question with two of thirteen notes. The overview lists every category with
its note count, the most-used tags and the summaries Grimore wrote.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from grimore.cli import app
from grimore.memory.db import Database
from grimore.overview import build_overview
from grimore.session import Session
from grimore.shell import GrimoreShell
from grimore.utils.config import (
    CognitionConfig,
    Config,
    MaintenanceConfig,
    MemoryConfig,
    OutputConfig,
    VaultConfig,
)


def _md(path: Path, summary: str | None, body: str = "Body.") -> Path:
    front = f"---\nsummary: {summary}\n---\n" if summary is not None else ""
    path.write_text(front + body + "\n", encoding="utf-8")
    return path


@pytest.fixture
def vault(tmp_path):
    root = tmp_path / "vault"
    root.mkdir()
    db = Database(str(tmp_path / "grimore.db"))

    def add(name, title, category, tags, summary, *, fmt="md", sidecar=None):
        path = root / name
        if fmt == "md":
            _md(path, summary)
        else:
            path.write_bytes(b"%PDF-1.4")
        note_id = db.upsert_note(str(path), title, "h-" + name, format=fmt, sidecar_path=sidecar)
        db.upsert_tags(note_id, tags)
        db.set_note_category(note_id, category)

    add("rome.md", "Roman Empire", "History", ["rome", "empire"], "Rome from republic to empire.")
    add("socrates.md", "Socrates", "History", ["philosophy"], "Athenian philosopher.")
    add("greece.md", "Ancient Greece", "History", ["philosophy", "greece"], "City-states.")
    add("frogs.md", "Frogs", "Science", ["frogs"], "Amphibian biology.")
    add("loose.md", "Loose note", None, [], None)
    sidecar = _md(tmp_path / "report.pdf.md", "Wetland restoration report.")
    add("report.pdf", "Wetland report", None, ["wetlands"], None, fmt="pdf", sidecar=str(sidecar))
    return tmp_path, db


def test_categories_are_counted_largest_first_and_uncategorised_last(vault):
    _, db = vault

    view = build_overview(db)

    assert [(c.name, c.count) for c in view.categories] == [
        ("History", 3), ("Science", 1), ("", 2),
    ]
    assert view.total == 6
    assert view.uncategorised == 2
    assert view.formats == {"md": 5, "pdf": 1}


def test_summaries_come_from_frontmatter_and_sidecars(vault):
    _, db = vault

    view = build_overview(db)
    summaries = {n.title: n.summary for c in view.categories for n in c.notes}

    assert summaries["Roman Empire"] == "Rome from republic to empire."
    assert summaries["Wetland report"] == "Wetland restoration report."
    assert summaries["Loose note"] == ""


def test_each_category_shows_at_most_the_requested_notes(vault):
    _, db = vault

    view = build_overview(db, per_category=2)
    history = view.categories[0]

    assert history.count == 3
    assert [n.title for n in history.notes] == ["Ancient Greece", "Roman Empire"]


def test_most_used_tags_come_first(vault):
    _, db = vault

    view = build_overview(db, top_tags=2)

    assert view.top_tags[0] == ("philosophy", 2)
    assert len(view.top_tags) == 2


def test_a_moved_note_still_gets_an_overview(vault):
    tmp_path, db = vault
    (tmp_path / "vault" / "rome.md").unlink()

    view = build_overview(db)

    rome = next(n for c in view.categories for n in c.notes if n.title == "Roman Empire")
    assert rome.summary == ""


def _config(tmp_path):
    return Config(
        vault=VaultConfig(path=str(tmp_path / "vault"), ignored_dirs=[]),
        cognition=CognitionConfig(),
        memory=MemoryConfig(db_path=str(tmp_path / "grimore.db")),
        output=OutputConfig(auto_commit=False, dry_run=True),
        maintenance=MaintenanceConfig(),
    )


def test_cli_prints_topics_tags_and_summaries(vault, monkeypatch):
    tmp_path, _ = vault
    monkeypatch.setattr("grimore.cli.load_config", lambda: _config(tmp_path))

    result = CliRunner().invoke(app, ["overview"])

    assert result.exit_code == 0, result.output
    for expected in ("History", "Uncategorised", "philosophy", "Athenian philosopher."):
        assert expected in result.output
    assert "2 notes have no category" in result.output


def test_cli_on_an_empty_index_says_to_scan(tmp_path, monkeypatch):
    (tmp_path / "vault").mkdir()
    monkeypatch.setattr("grimore.cli.load_config", lambda: _config(tmp_path))

    result = CliRunner().invoke(app, ["overview"])

    assert result.exit_code == 0
    assert "Nothing indexed yet" in result.output


def test_the_shell_has_an_overview_command(vault):
    tmp_path, _ = vault

    shell = GrimoreShell(Session(_config(tmp_path)))

    assert "overview" in shell.commands
    assert "overview" in shell.slash_commands


def test_the_shell_documents_overview(vault):
    tmp_path, _ = vault

    shell = GrimoreShell(Session(_config(tmp_path)))

    assert shell._help_text["overview"].startswith("/overview")
