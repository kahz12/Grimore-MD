"""
Operation functions: command bodies extracted from ``cli.py`` so the
interactive shell and the Typer CLI share one implementation.

Each ``_do_*`` takes a :class:`grimore.session.Session` plus the same
arguments as the corresponding ``--flag`` form of the CLI command. The
Typer command builds a one-shot Session, calls into here, then tears
down. The shell holds a long-lived Session and reuses it across calls.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import typer
from rich.text import Text

from grimore.session import Session
from grimore.utils import ui
from grimore.utils.atomic import atomic_write
from grimore.utils.logger import get_logger
from grimore.utils.security import SecurityGuard

console = ui.console
logger = get_logger(__name__)


def _resolve_note_path(session: Session, raw: str) -> Optional[str]:
    """Resolve a user-supplied note path to the absolute string the DB uses.

    Tries ``raw`` as absolute, then relative-to-cwd, then relative-to-vault.
    Validates the result sits inside the vault to keep ``..`` traversal out.
    Returns None and prints a user-facing error on failure.
    """
    vault_root = session.vault_root.resolve()
    candidate = Path(raw)
    if candidate.is_absolute():
        candidate = candidate.resolve()
    else:
        cwd_try = (Path.cwd() / candidate).resolve()
        candidate = cwd_try if cwd_try.exists() else (vault_root / raw).resolve()

    try:
        SecurityGuard.resolve_within_vault(candidate, vault_root)
    except ValueError:
        console.print(ui.error_panel(
            f"[bold]{raw}[/] resolves outside the vault ({vault_root}).",
            title="Invalid path",
        ))
        return None
    if not candidate.exists():
        console.print(ui.error_panel(
            f"[bold]{raw}[/] does not exist.",
            title="Note not found",
        ))
        return None
    return str(candidate)


def _do_ask(
    session: Session,
    question: str,
    *,
    top_k: int = 5,
    export: Optional[Path] = None,
    stream: bool = False,
    extra_sources: Optional[list[tuple[str, str]]] = None,
    history: Optional[list[dict]] = None,
    filter_note_ids: Optional[set[int]] = None,
) -> dict:
    """Body of ``grimore ask``.

    When ``stream=True`` the answer is rendered token-by-token to the
    console via :meth:`Oracle.ask_stream`. When false (default — same
    behaviour as today's CLI), the full JSON answer is fetched and
    rendered in one shot. ``--export`` always uses the non-streaming
    path because it depends on the full answer to write the file.

    ``extra_sources`` carries ``(title, body)`` pairs for user-explicit
    attachments (``@note`` mentions, ``/pin`` pins) that should ride
    alongside the question into the RAG context.

    Returns the result dict with the legacy source labels plus structured
    ``source_details`` so the shell can inspect the exact indexed passages.
    """
    config = session.config

    console.print()
    console.print(ui.info_panel(
        Text(question, style="bold white"),
        title="Question",
    ))

    # Only forward optional kwargs when present, so older mocks / alternate
    # Oracle implementations that don't take them keep working unchanged.
    extra_kw: dict = {}
    if extra_sources:
        extra_kw["extra_sources"] = extra_sources
    if history:
        extra_kw["history"] = history

    if stream and export is None:
        # Render tokens as they arrive; collect the answer for the
        # final summary line below.
        ui.section("Oracle")
        answer_chunks: list[str] = []
        sources: list[str] = []
        source_details: list[dict] = []
        answer_status = "uncertain"
        dropped_citations = 0
        stream_iter = session.oracle.ask_stream(
            question,
            filter_note_ids=filter_note_ids, top_k=top_k, **extra_kw
        )

        # Reasoning models (qwen3.5, deepseek-r1, …) often spend tens of
        # seconds in a generation state where Ollama streams chunks with
        # an empty ``response`` field. The router drops those, so the
        # shell would look frozen between submission and the first real
        # token. A spinner stays up until that first token arrives.
        first_event = None
        with console.status(
            "[grimore.mystic]Waiting on the Oracle…[/]",
            spinner="dots12",
        ):
            for event in stream_iter:
                first_event = event
                if event["type"] in ("token", "done"):
                    break

        done_event: dict = {}
        if first_event is not None:
            if first_event["type"] == "token":
                console.print(
                    first_event["text"], end="", soft_wrap=True, markup=False
                )
                answer_chunks.append(first_event["text"])
            elif first_event["type"] == "done":
                done_event = first_event

        # Drain the rest of the stream without the spinner — tokens now
        # flow at their natural cadence.
        for event in stream_iter:
            if event["type"] == "token":
                console.print(event["text"], end="", soft_wrap=True, markup=False)
                answer_chunks.append(event["text"])
            elif event["type"] == "done":
                done_event = event
        if done_event:
            sources = done_event.get("sources") or []
            source_details = done_event.get("source_details") or []
            answer_status = done_event.get("answer_status") or "uncertain"
            dropped_citations = done_event.get("dropped_citations", 0)
        # Some answers arrive whole in the final event (the sufficiency check
        # buffers its validated claims); nothing was streamed, so show it here.
        if not answer_chunks and done_event.get("answer"):
            console.print(done_event["answer"], soft_wrap=True, markup=False)
            answer_chunks.append(done_event["answer"])
        console.print()
        result = {
            "answer": "".join(answer_chunks),
            "sources": sources,
            "source_details": source_details,
            "answer_status": answer_status,
            "dropped_citations": dropped_citations,
        }
        if done_event.get("generation_error"):
            result["generation_error"] = done_event["generation_error"]
    else:
        with console.status(
            "[grimore.mystic]The Oracle listens to the whispers...[/]",
            spinner="dots12",
        ):
            result = session.oracle.ask(question,
            filter_note_ids=filter_note_ids, top_k=top_k, **extra_kw)
        console.print()
        if not result.get("generation_error"):
            console.print(ui.oracle_panel(result["answer"]))

    # A model that never answered says nothing about the evidence: skip the
    # sources and status panels, which would read as "insufficient evidence".
    if result.get("generation_error"):
        console.print(ui.warn_panel(
            "The model returned no answer: it may have timed out or Ollama may "
            "be down. Check [cyan]ollama ps[/]; on slow hardware raise "
            "[cyan]request_timeout_s[/] (or [cyan]stream_timeout_s[/] for "
            "streamed answers) under \\[cognition] in grimore.toml."
            + (" Nothing was exported." if export else ""),
            title="No answer",
        ))
        return result

    if result["sources"]:
        ui.section("Cited sources")
        for source in result["sources"]:
            console.print(Text.assemble(
                ("  • ", "grimore.muted"),
                (f"[[{source}]]", "grimore.accent"),
            ))
    else:
        ui.tip("The Oracle found no relevant notes. Have you run [cyan]grimore scan[/]?")

    status = result.get("answer_status")
    if status and status != "supported":
        labels = {
            "insufficient_evidence": "Insufficient evidence",
            "conflicting_evidence": "Conflicting evidence",
            "uncertain": "Uncertain evidence",
        }
        console.print(ui.warn_panel(
            labels.get(status, status), title="Answer status",
        ))

    if result.get("dropped_citations"):
        n = result["dropped_citations"]
        console.print()
        console.print(ui.warn_panel(
            f"{n} citation(s) in the answer weren't among the retrieved "
            f"sources and may be ungrounded — treat them with caution.",
            title="Citations",
        ))

    if export:
        vault_root = Path(config.vault.path).resolve()
        try:
            export_path = SecurityGuard.resolve_within_vault(
                vault_root / export, vault_root
            )
        except ValueError:
            console.print(ui.error_panel(
                f"[bold]--export[/] must point inside the vault ({vault_root}).",
                title="Invalid path",
            ))
            raise typer.BadParameter(
                "--export must resolve to a path inside the vault"
            ) from None

        import yaml
        frontmatter_payload = {
            "title": f"Oracle: {question[:30]}...",
            "date": time.strftime("%Y-%m-%d"),
            "type": "oracle_response",
            "answer_status": result.get("answer_status") or "uncertain",
        }
        frontmatter_yaml = yaml.safe_dump(
            frontmatter_payload,
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
        )
        evidence_blocks = []
        for detail in result.get("source_details") or []:
            document = detail.get("document") or {}
            locator = detail.get("locator") or {}
            passage = detail.get("passage") or {}
            anchor = ""
            if locator.get("page") is not None:
                anchor = f" · page {locator['page']}"
            elif locator.get("heading"):
                anchor = f" · {locator['heading']}"
            quoted = "\n".join(
                f"> {line}" if line else ">"
                for line in str(passage.get("text") or "").splitlines()
            )
            evidence_blocks.append(
                f"### [[{detail.get('label') or document.get('title') or 'Source'}]]\n\n"
                f"- Path: `{document.get('path') or 'unavailable'}`{anchor}\n"
                f"- State: `{detail.get('source_state') or 'unverified'}`\n"
                f"- Passage: `{passage.get('completeness') or 'excerpt'}`\n\n"
                f"{quoted}\n"
            )
        evidence_section = (
            "\n\n## Evidence\n\n" + "\n".join(evidence_blocks)
            if evidence_blocks else ""
        )
        body = (
            f"---\n{frontmatter_yaml}---\n\n"
            f"# 🔮 Question: {question}\n\n"
            f"{result['answer']}"
            f"\n\n## Sources\n"
            + "".join(f"- [[{source}]]\n" for source in result["sources"])
            + evidence_section
        )
        atomic_write(
            export_path,
            lambda fh: fh.write(body.encode("utf-8")),
            mode="wb",
        )

        console.print()
        console.print(ui.success_panel(
            f"Answer saved to [bold cyan]{export_path}[/].",
            title="Exported",
        ))

    return result


# ── Daemon status ────────────────────────────────────────────────────────


def _do_daemon_status(
    config,
    *,
    pid_file: str,
    log_file: str,
    tail_n: int = 5,
) -> dict:
    """Body of ``grimore daemon status``: render a Rich panel summarising
    the live daemon and return a structured dict for tests / scripting.

    The dict shape is stable so a future ``--json`` flag can serialise it
    directly. ``running`` is the only field guaranteed present; the
    others are populated when the daemon is up.
    """
    from grimore.utils.event_log import tail_events
    from grimore.utils.system import _read_pid, is_running

    running = is_running(pid_file)
    pid = _read_pid(pid_file) if running else None
    events = tail_events(log_file, tail_n)

    out: dict = {
        "running": running,
        "pid": pid,
        "pid_file": pid_file,
        "log_file": log_file,
        "events": events,
        "debounce_seconds": getattr(config.daemon, "debounce_seconds", 45),
        "poll_fallback": getattr(config.daemon, "poll_fallback", False),
    }

    # Uptime: PID file mtime is set the moment we acquire the lock, so it's
    # a tight upper bound on the daemon's wall-clock age.
    uptime_s: Optional[float] = None
    if running:
        try:
            uptime_s = max(0.0, time.time() - Path(pid_file).stat().st_mtime)
            out["uptime_s"] = uptime_s
        except OSError:
            pass

    # Newest event timestamp + last-processed file for the "is anything
    # actually happening?" signal.
    last_event = events[-1] if events else None
    if last_event:
        out["last_event_ts"] = last_event.get("ts")
        out["last_event"] = last_event.get("event")
        if last_event.get("path"):
            out["last_path"] = last_event["path"]

    _render_daemon_status(out)
    return out


def _render_daemon_status(s: dict) -> None:
    """Pretty-print a daemon status dict as a Rich panel + recent-events table.

    Kept separate from data-gathering so tests can call ``_do_daemon_status``
    and assert against the dict without parsing Rich output.
    """
    from rich.table import Table
    from rich import box

    badge = ui.daemon_badge(s["running"])
    if s["running"]:
        uptime = _fmt_uptime(s.get("uptime_s"))
        body_lines = [
            f"PID:       [bold cyan]{s.get('pid', '?')}[/]",
            f"Uptime:    [bold]{uptime}[/]",
            f"Debounce:  [bold]{s['debounce_seconds']}s[/]"
            f"{'  (polling)' if s['poll_fallback'] else ''}",
            f"PID file:  [grimore.muted]{s['pid_file']}[/]",
            f"Log file:  [grimore.muted]{s['log_file']}[/]",
        ]
        if s.get("last_event_ts"):
            body_lines.append(
                f"Last event: [bold]{s['last_event']}[/] at "
                f"[grimore.muted]{s['last_event_ts']}[/]"
            )
        body = Text.from_markup("\n".join(body_lines))
        console.print(ui.info_panel(body, title=Text.assemble("Daemon  ", badge)))
    else:
        console.print(ui.warn_panel(
            Text.from_markup(
                f"No daemon running. Start one with [cyan]grimore daemon start[/].\n"
                f"PID file checked: [grimore.muted]{s['pid_file']}[/]"
            ),
            title=Text.assemble("Daemon  ", badge),
        ))

    events = s.get("events") or []
    if not events:
        return
    table = Table(box=box.SIMPLE, header_style="grimore.muted", pad_edge=False)
    table.add_column("Time", style="grimore.muted", no_wrap=True)
    table.add_column("Event", style="grimore.primary", no_wrap=True)
    table.add_column("Path / detail")
    for ev in events:
        detail_parts = []
        for key in ("path", "reason", "chunks", "tags", "error"):
            if key in ev:
                detail_parts.append(f"{key}={ev[key]}")
        table.add_row(
            ev.get("ts", "?"),
            ev.get("event", "?"),
            ", ".join(detail_parts) or "—",
        )
    console.print(table)


def _fmt_uptime(seconds: Optional[float]) -> str:
    """Compact human uptime: 3h 42m / 12m 9s / 47s. Returns '?' on None."""
    if seconds is None:
        return "?"
    s = int(seconds)
    if s >= 3600:
        return f"{s // 3600}h {(s % 3600) // 60}m"
    if s >= 60:
        return f"{s // 60}m {s % 60}s"
    return f"{s}s"


# ── Embedding-model migration ────────────────────────────────────────────


def _disk_free_bytes(path: Path) -> int:
    """Free bytes on the filesystem holding ``path`` (0 if undetectable)."""
    try:
        import shutil
        return int(shutil.disk_usage(str(path.parent if path.is_file() else path)).free)
    except OSError:
        return 0


def _do_migrate_embeddings(
    config,
    db,
    target_model: str,
    *,
    abort: bool = False,
    status_only: bool = False,
    write_config: bool = True,
    progress_factory=None,
) -> dict:
    """Body of ``grimore migrate-embeddings``.

    Three modes share one entry point:

    * ``status_only=True`` — show the current migration (if any) and
      exit. No work performed.
    * ``abort=True`` — drop the shadow table and mark the row aborted.
      Original ``embeddings`` is untouched throughout (the swap is the
      only destructive step).
    * Neither flag — start or resume a migration against ``target_model``,
      run the worker loop to completion, swap atomically, rebuild the
      vec table, and (when ``write_config``) persist the new model
      name to ``grimore.toml``.

    ``progress_factory`` is an optional zero-arg callable returning a
    Rich Progress instance for the worker loop's progress bar. Tests
    pass ``None`` (the default no-progress path) to keep output clean.

    Returns the final migration row dict.
    """
    from grimore.cognition.embedder import Embedder
    from grimore.utils.config import update_cognition_models

    if status_only:
        active = db.get_active_embedding_migration()
        if active is None:
            console.print(ui.info_panel(
                "No embedding migration in flight.",
                title="migrate-embeddings",
            ))
            return {"status": "idle"}
        console.print(ui.info_panel(
            f"Target: [bold]{active['target_model']}[/]\n"
            f"Progress: [bold]{active['done']}/{active['total']}[/]\n"
            f"Started: [grimore.muted]{active['started_at']}[/]",
            title=f"migration #{active['id']}",
        ))
        return active

    if abort:
        result = db.abort_embedding_migration()
        if result is None:
            console.print(ui.info_panel(
                "Nothing to abort — no migration in flight.",
                title="migrate-embeddings",
            ))
            return {"status": "idle"}
        console.print(ui.warn_panel(
            f"Migration #{result['id']} ({result['target_model']}) aborted. "
            f"Shadow table dropped; original embeddings untouched.",
            title="Aborted",
        ))
        return result

    # ── Active mode: start / resume / swap ─────────────────────────────
    active = db.get_active_embedding_migration()
    if active is not None and active["target_model"] != target_model:
        console.print(ui.error_panel(
            f"Another migration is in flight for "
            f"[bold]{active['target_model']}[/].\n"
            f"Abort it first with [cyan]grimore migrate-embeddings --abort[/].",
            title="Migration conflict",
        ))
        raise typer.Exit(code=1)

    # Disk-pressure preflight: a shadow table roughly doubles vector
    # storage. Refuse early rather than dying mid-migration.
    needed = max(db.embeddings_total_bytes(), 1) * 2
    free = _disk_free_bytes(Path(db.db_path))
    if free and free < needed:
        console.print(ui.error_panel(
            f"Not enough free disk to migrate safely.\n"
            f"Need ~[bold]{needed // (1024*1024)} MiB[/], "
            f"have [bold]{free // (1024*1024)} MiB[/].",
            title="Disk pressure",
        ))
        raise typer.Exit(code=1)

    row = db.begin_embedding_migration(target_model)
    if row["total"] == 0:
        console.print(ui.warn_panel(
            "No embeddings to migrate — vault is empty. "
            "Just edit [cyan]grimore.toml[/] to switch models.",
            title="migrate-embeddings",
        ))
        # Nothing to re-embed, so skip the shadow-table swap and only switch the
        # configured model. The ``migrations`` row opened above stays
        # ``running``: only swap_embedding_migration marks one ``complete``.
        if write_config:
            update_cognition_models(embedding_model=target_model)
        return row

    # Build a temporary Embedder targeting the new model, from a copy of the
    # config so the live one keeps pointing at the old model until the swap.
    from dataclasses import replace
    migrating_cog = replace(config.cognition, model_embeddings_local=target_model)
    migrating_cfg = replace(config, cognition=migrating_cog)
    # cache=None: every vector comes straight from the new model; the
    # embedding cache is neither read nor written during the migration.
    embedder = Embedder(migrating_cfg, cache=None)

    pending = db.iter_pending_migration_rows()
    if pending:
        ui.command_header(
            "migrate-embeddings",
            f"→ {target_model} · {row['done']}/{row['total']} done · "
            f"{len(pending)} remaining",
        )

    progress = progress_factory() if progress_factory else None
    task_id = None
    if progress is not None:
        progress.__enter__()
        task_id = progress.add_task("Re-embedding", total=len(pending))

    failures = 0
    try:
        for src_id, note_id, chunk_index, text, page, heading in pending:
            vector = embedder.embed(text or "")
            if vector is None:
                failures += 1
                if progress is not None and task_id is not None:
                    progress.advance(task_id)
                continue
            chunk_hash = Embedder.chunk_hash(text or "", target_model)
            db.append_migration_row(
                source_id=src_id,
                note_id=note_id,
                chunk_index=chunk_index,
                text_content=text,
                vector_blob=Embedder.serialize_vector(vector),
                page=page,
                heading=heading,
                chunk_hash=chunk_hash,
            )
            if progress is not None and task_id is not None:
                progress.advance(task_id)
    finally:
        if progress is not None:
            progress.__exit__(None, None, None)

    refreshed = db.get_active_embedding_migration()
    if refreshed is None or refreshed["done"] < refreshed["total"]:
        # Incomplete: surface and bail without swapping. Rerun resumes.
        done = refreshed["done"] if refreshed else row["done"]
        total = refreshed["total"] if refreshed else row["total"]
        console.print(ui.warn_panel(
            f"Migration stopped at [bold]{done}/{total}[/] "
            f"({failures} embed failure(s)). Run the same command again to "
            f"resume — completed rows persist in the shadow table.",
            title="Incomplete",
        ))
        return refreshed or row

    swapped = db.swap_embedding_migration()
    if write_config:
        update_cognition_models(embedding_model=target_model)
    console.print(ui.success_panel(
        f"Migrated [bold]{swapped['total']}[/] embeddings to "
        f"[bold cyan]{target_model}[/]. Original table replaced atomically.",
        title="migrate-embeddings",
    ))
    return swapped


# ── Eval ─────────────────────────────────────────────────────────────────


def _do_eval(
    session: Session,
    golden_path: Path,
    *,
    top_k: int = 5,
    retrieval_k: int = 10,
    retrieval_only: bool = False,
    baseline: bool = False,
    judge: bool = True,
    export: Optional[Path] = None,
    history: Optional[Path] = None,
    compare: Optional[Path] = None,
    checkpoint: Optional[Path] = None,
) -> dict:
    """Body of ``grimore eval``: load the YAML golden set, run every case
    through the Oracle, render the Rich summary, optionally dump JSON.

    Returns the report ``summary()`` dict so callers (tests, the daemon,
    a future CI integration) can assert on aggregate numbers without
    re-parsing the rendered output. Never raises on a per-case failure —
    the harness already converts those into zero-recall turns.

    ``retrieval_only`` skips answer generation (no answer LLM call) and
    scores ranking metrics alone, which is fast enough to run on every
    change. Follow-ups that need the history-aware query rewrite still call
    the chat model, so they can rank differently between runs. It also
    forces the judge off, since there's no answer to rate.

    ``baseline`` runs the suite twice — hybrid (RRF) vs dense-only — and
    renders the per-metric delta to quantify what fusion buys. The return
    shape then carries ``comparison``/``hybrid``/``baseline`` instead of a
    single summary.

    ``checkpoint`` resumes a single run from a JSONL file (see
    :func:`~grimore.cognition.eval.run_eval`); it cannot be combined with
    ``baseline``, whose two arms would share one file.
    """
    from grimore.cognition.eval import (
        load_golden, run_eval, run_baseline, export_report,
        render_comparison, comparison_summary, export_comparison,
        run_provenance, append_history, load_run, compare_runs, render_regression,
    )

    if not golden_path.exists():
        console.print(ui.error_panel(
            f"Golden file not found: [bold]{golden_path}[/].\n"
            f"Ship one at [cyan]eval/grimore_golden.yaml[/] or pass [cyan]--golden[/].",
            title="Eval input missing",
        ))
        raise typer.Exit(code=1)

    if retrieval_only:
        judge = False  # nothing to judge without a generated answer

    if baseline and checkpoint is not None:
        console.print(ui.error_panel(
            "[cyan]--checkpoint[/] resumes a single run; it can't be combined "
            "with [cyan]--baseline[/].",
            title="Eval options",
        ))
        raise typer.Exit(code=1)

    cases = load_golden(golden_path)
    if not cases:
        console.print(ui.warn_panel(
            f"No cases in [bold]{golden_path}[/].",
            title="Empty golden",
        ))
        return {"top_k": top_k, "n": 0, "aggregate": {}, "turns": []}

    mode = "retrieval-only" if retrieval_only else "full"
    if baseline:
        mode += " · baseline(RRF vs dense)"
    provenance = run_provenance(session, golden_path)
    provenance["run"] = {
        "mode": mode,
        "top_k": top_k,
        "retrieval_k": retrieval_k,
        "judge": judge,
    }
    ui.command_header(
        "eval",
        f"→ {golden_path} · {mode} · top-k={top_k} · retrieval-k={retrieval_k} "
        f"· judge={'on' if judge else 'off'}",
    )
    total_turns = sum(1 + len(c.follow_ups) for c in cases)
    console.print(ui.info_panel(
        f"Evaluating [bold]{len(cases)}[/] case(s) ({total_turns} turn(s)) "
        f"against [cyan]{session.vault_root}[/].",
        title="Eval",
    ))

    if baseline:
        if not getattr(session.db, "fts_available", False):
            console.print(ui.warn_panel(
                "FTS5 is unavailable, so hybrid retrieval falls back to "
                "dense-only — the baseline delta will be ~0.",
                title="Baseline",
            ))
        hybrid, base = run_baseline(
            session, cases, top_k=top_k, retrieval_k=retrieval_k,
            generate=not retrieval_only, judge=judge,
        )
        hybrid.provenance = {**provenance, "arm": "hybrid"}
        base.provenance = {**provenance, "arm": "dense-only"}
        render_comparison(hybrid, base, console)
        result = {
            "comparison": comparison_summary(hybrid, base),
            "hybrid": hybrid.summary(),
            "baseline": base.summary(),
        }
        if export is not None:
            export_comparison(result, export)
            console.print(ui.success_panel(
                f"Baseline comparison written to [bold cyan]{export}[/].",
                title="Exported",
            ))
        return result

    try:
        report = run_eval(
            session, cases, top_k=top_k, retrieval_k=retrieval_k,
            generate=not retrieval_only, judge=judge, checkpoint=checkpoint,
        )
    except ValueError as exc:  # checkpoint from a different run
        console.print(ui.error_panel(str(exc), title="Checkpoint"))
        raise typer.Exit(code=1) from exc
    if checkpoint is not None:
        provenance["run"]["checkpoint"] = report.provenance.get("checkpoint")
        restored = provenance["run"]["checkpoint"]["restored_cases"]
        if restored:
            console.print(ui.info_panel(
                f"Restored [bold]{restored}[/] of {len(cases)} case(s) from "
                f"[cyan]{checkpoint}[/].",
                title="Checkpoint",
            ))
    report.provenance = provenance
    report.render(console)
    summary = report.summary()

    if export is not None:
        export_report(report, export)
        console.print(ui.success_panel(
            f"Report written to [bold cyan]{export}[/].",
            title="Exported",
        ))

    # Append a one-line record to the history ledger for trend tracking.
    if history is not None:
        append_history(
            history, summary, provenance,
            run_meta={"mode": mode, "top_k": top_k, "retrieval_k": retrieval_k},
        )
        dirty = " [yellow](working tree dirty)[/]" if provenance.get("git_dirty") else ""
        console.print(ui.success_panel(
            f"Logged run to [bold cyan]{history}[/] "
            f"(sha={provenance.get('git_sha') or '—'}, config={provenance['config_hash']}){dirty}.",
            title="History",
        ))

    # Diff against a previous --export and flag regressions (CI gate).
    if compare is not None:
        if not Path(compare).exists():
            console.print(ui.error_panel(
                f"Compare baseline not found: [bold]{compare}[/].",
                title="Compare input missing",
            ))
            raise typer.Exit(code=1)
        comparison = compare_runs(summary, load_run(compare))
        render_regression(comparison, console)
        summary = {**summary, "comparison": comparison}
        if comparison["n_regressions"]:
            console.print(ui.error_panel(
                f"[bold]{comparison['n_regressions']}[/] regression(s) vs "
                f"[cyan]{compare}[/].",
                title="Regression",
            ))
            raise typer.Exit(code=1)

    return summary


# ── Chronicler ───────────────────────────────────────────────────────────


def _do_chronicler_list(session: Session, *, decay: bool = False) -> None:
    """Body of ``grimore chronicler list``.

    ``decay`` is informational — the LLM verdicts are always shown when
    present (since they have already been computed by ``check``). The
    flag exists so the CLI surface mirrors the documented option.
    """
    from grimore.cognition.chronicler import Chronicler

    chronicler = Chronicler(session)
    stale = chronicler.list_stale()

    if not stale:
        console.print(ui.success_panel(
            "No notes past their freshness window. The vault is current.",
            title="Chronicler",
        ))
        return

    ui.section(f"Notes past their freshness window ({len(stale)})")
    vault_root = session.vault_root.resolve()
    for note in stale:
        try:
            display = Path(note.path).relative_to(vault_root)
        except ValueError:
            display = Path(note.path).name
        if note.likely_stale is True:
            decay_marker = ("  ⚠ likely stale", "grimore.danger")
        elif note.likely_stale is False:
            decay_marker = ("  ✓ ok per LLM", "grimore.success")
        else:
            decay_marker = ("", "")
        console.print(Text.assemble(
            ("  ◆ ", "grimore.rune"),
            (note.title, "grimore.primary"),
            ("  ", ""),
            (str(display), "grimore.muted"),
            ("  ", ""),
            (f"{note.days_overdue}d overdue", "grimore.warning"),
            decay_marker,
        ))
    console.print()
    ui.tip("Run [cyan]grimore chronicler check <path>[/] for an LLM verdict on a single note.")


def _do_chronicler_check(session: Session, path: str) -> None:
    """Body of ``grimore chronicler check``."""
    from grimore.cognition.chronicler import Chronicler

    resolved = _resolve_note_path(session, path)
    if resolved is None:
        return
    chronicler = Chronicler(session)
    with console.status(
        "[grimore.mystic]Asking the LLM whether this note has gone stale...[/]",
        spinner="dots12",
    ):
        result = chronicler.check_decay(resolved)

    if result is None:
        console.print(ui.warn_panel(
            "No verdict. The note may be exempt from Chronicler\n"
            "(its category has no freshness window) or the LLM call failed.",
            title="Chronicler",
        ))
        return

    likely = bool(result.get("likely_stale"))
    reasons = result.get("reasons") or []
    body = "\n".join(f"  • {r}" for r in reasons) or "(no reasons given)"
    if likely:
        console.print(ui.warn_panel(body, title="Chronicler — likely stale"))
    else:
        console.print(ui.success_panel(body, title="Chronicler — still current"))


def _do_chronicler_verify(session: Session, path: str) -> None:
    """Body of ``grimore chronicler verify``."""
    from grimore.cognition.chronicler import Chronicler

    resolved = _resolve_note_path(session, path)
    if resolved is None:
        return
    chronicler = Chronicler(session)
    if chronicler.verify(resolved):
        console.print(ui.success_panel(
            f"[bold]{resolved}[/] marked as verified.",
            title="Chronicler",
        ))
    else:
        console.print(ui.info_panel(
            f"No freshness row for [bold]{resolved}[/].\n"
            f"The note's category is exempt — nothing to update.",
            title="Chronicler",
        ))


# ── Black Mirror ─────────────────────────────────────────────────────────


_SEVERITY_STYLE = {
    "high": "grimore.danger",
    "medium": "grimore.warning",
    "low": "grimore.muted",
}


def _do_mirror_list(session: Session) -> None:
    """Body of ``grimore mirror`` (default — list open contradictions)."""
    from grimore.cognition.mirror import Mirror

    rows = Mirror(session).list_open()
    if not rows:
        if session.db.count_claims() == 0:
            console.print(ui.info_panel(
                "No claims indexed yet. Run [cyan]grimore mirror scan[/] first.",
                title="Black Mirror",
            ))
        else:
            console.print(ui.success_panel(
                "No open contradictions. The vault is internally consistent.",
                title="Black Mirror",
            ))
        return

    ui.section(f"Open contradictions ({len(rows)})")
    vault_root = session.vault_root.resolve()
    for r in rows:
        try:
            display_a = Path(r.note_a).relative_to(vault_root)
        except ValueError:
            display_a = Path(r.note_a).name
        try:
            display_b = Path(r.note_b).relative_to(vault_root)
        except ValueError:
            display_b = Path(r.note_b).name
        style = _SEVERITY_STYLE.get(r.severity, "grimore.muted")
        console.print(Text.assemble(
            ("  ◆ ", "grimore.rune"),
            (f"#{r.id}", "grimore.accent"),
            ("  ", ""),
            (r.severity.upper().ljust(6), style),
            ("  ", ""),
            (r.explanation, "grimore.primary"),
        ))
        console.print(Text.assemble(
            ("       A: ", "grimore.muted"),
            (str(display_a), "grimore.muted"),
            ("  ", ""),
            (r.claim_a[:80], ""),
        ))
        console.print(Text.assemble(
            ("       B: ", "grimore.muted"),
            (str(display_b), "grimore.muted"),
            ("  ", ""),
            (r.claim_b[:80], ""),
        ))
    console.print()
    ui.tip("Run [cyan]grimore mirror show <id>[/] for full detail, "
           "[cyan]dismiss <id>[/] for a false positive, "
           "[cyan]resolve <id>[/] when you've fixed one note.")


def _do_mirror_scan(session: Session, *, top_k: int = 5, full: bool = False) -> None:
    """Body of ``grimore mirror scan``.

    Cost is dominated by LLM calls; we render a Rich progress bar so a
    cold scan over a large vault doesn't look frozen.
    """
    from grimore.cognition.mirror import Mirror

    mirror = Mirror(session)
    mode = "full" if full else "incremental"
    ui.section(f"Mirror scan ({mode}, top_k={top_k})")

    with ui.progress_bar() as progress:
        extract_task = progress.add_task("Extracting claims", total=None)
        pair_task = progress.add_task("Checking pairs", total=None, visible=False)

        def on_progress(stage: str, current: int, total: int) -> None:
            if stage == "extract":
                if total and progress.tasks[extract_task].total != total:
                    progress.update(extract_task, total=total)
                progress.update(extract_task, completed=current)
            elif stage == "pairs":
                progress.update(pair_task, visible=True)
                if total and progress.tasks[pair_task].total != total:
                    progress.update(pair_task, total=total)
                progress.update(pair_task, completed=current)

        report = mirror.scan(top_k=top_k, full=full, progress=on_progress)

    console.print()
    console.print(ui.success_panel(
        ui.kv_table([
            ("Notes scanned",        Text(str(report.notes_scanned),        style="grimore.accent")),
            ("Claims extracted",     Text(str(report.claims_extracted),     style="grimore.success")),
            ("Pairs checked",        Text(str(report.pairs_checked),        style="grimore.accent")),
            ("Contradictions found", Text(str(report.contradictions_found), style="grimore.warning" if report.contradictions_found else "grimore.muted")),
        ]),
        title="Mirror scan summary",
    ))
    if report.contradictions_found:
        ui.tip("Run [cyan]grimore mirror[/] to review the new findings.")
    if report.coverage_gaps:
        ui.section(f"Claim extraction incomplete ({len(report.coverage_gaps)} source parts)")
        vault_root = session.vault_root.resolve()
        for gap in report.coverage_gaps:
            try:
                path = str(Path(gap.note_path).resolve().relative_to(vault_root))
            except ValueError:
                path = Path(gap.note_path).name
            location = f"page {gap.page}" if gap.page is not None else f"section {gap.section}"
            if gap.heading:
                location += f" · {gap.heading[:80]}"
            if gap.part > 1:
                location += f" · part {gap.part}"
            reason = "model failed; previous claims kept" if gap.reason == "llm_failed" else "analysis budget"
            console.print(Text(f"  {path} — {location}: {reason}", style="grimore.warning"))


def _do_mirror_show(session: Session, contradiction_id: int) -> None:
    from grimore.cognition.mirror import Mirror

    detail = Mirror(session).show(contradiction_id)
    if detail is None:
        console.print(ui.error_panel(
            f"No contradiction with id [bold]{contradiction_id}[/].",
            title="Black Mirror",
        ))
        return
    style = _SEVERITY_STYLE.get(detail.severity, "grimore.muted")
    ui.section(f"Contradiction #{detail.id}  ·  {detail.severity.upper()}  ·  {detail.status}")
    console.print(Text.assemble(
        ("  ", ""),
        (detail.explanation, style),
    ))
    console.print()
    console.print(Text.assemble(("  Claim A  ", "grimore.accent"), (detail.note_a, "grimore.muted")))
    console.print(Text.assemble(("    ", ""), (detail.claim_a, "grimore.primary")))
    if detail.context_a:
        console.print(Text.assemble(("    ↳ ", "grimore.muted"), (detail.context_a[:600], "grimore.muted")))
    console.print()
    console.print(Text.assemble(("  Claim B  ", "grimore.accent"), (detail.note_b, "grimore.muted")))
    console.print(Text.assemble(("    ", ""), (detail.claim_b, "grimore.primary")))
    if detail.context_b:
        console.print(Text.assemble(("    ↳ ", "grimore.muted"), (detail.context_b[:600], "grimore.muted")))


def _do_mirror_dismiss(session: Session, contradiction_id: int) -> None:
    from grimore.cognition.mirror import Mirror

    if Mirror(session).dismiss(contradiction_id):
        console.print(ui.success_panel(
            f"Contradiction #{contradiction_id} dismissed. "
            f"It will not be re-flagged on future scans.",
            title="Black Mirror",
        ))
    else:
        console.print(ui.error_panel(
            f"No contradiction with id [bold]{contradiction_id}[/].",
            title="Black Mirror",
        ))


def _do_mirror_resolve(session: Session, contradiction_id: int) -> None:
    from grimore.cognition.mirror import Mirror

    if Mirror(session).resolve(contradiction_id):
        console.print(ui.success_panel(
            f"Contradiction #{contradiction_id} marked as resolved.",
            title="Black Mirror",
        ))
    else:
        console.print(ui.error_panel(
            f"No contradiction with id [bold]{contradiction_id}[/].",
            title="Black Mirror",
        ))


# ── Synthesizer ──────────────────────────────────────────────────────────


def _do_distill(
    session: Session,
    *,
    tag: Optional[str] = None,
    category: Optional[str] = None,
    passages_per_note: int = 3,
    dry_run: bool = False,
) -> None:
    """Body of ``grimore distill``.

    Exactly one of ``tag`` / ``category`` is expected. Renders a summary
    panel with the resolved sources and the output path.
    """
    from grimore.cognition.synthesizer import Synthesizer
    from grimore.output.change_journal import ChangeJournal

    if not tag and not category:
        console.print(ui.error_panel(
            "Provide a selector: [cyan]--tag <name>[/] or [cyan]--category <path>[/].",
            title="Synthesizer",
        ))
        return
    if tag and category:
        console.print(ui.error_panel(
            "Pick one selector — not both [cyan]--tag[/] and [cyan]--category[/].",
            title="Synthesizer",
        ))
        return

    synth = Synthesizer(session)
    change_journal = None
    if not dry_run:
        try:
            change_journal = ChangeJournal(session.vault_root)
            change_journal.start("distill", details={"source": "cli"})
        except OSError as exc:
            logger.warning("change_journal_unavailable", error=str(exc))
            change_journal = None
    with console.status(
        "[grimore.mystic]The Synthesizer distills the chosen notes...[/]",
        spinner="dots12",
    ):
        try:
            report = synth.distill(
                tag=tag,
                category=category,
                passages_per_note=passages_per_note,
                dry_run=dry_run,
                change_journal=change_journal,
            )
        except ValueError as e:
            if change_journal is not None:
                change_journal.finish("interrupted")
            console.print(ui.error_panel(str(e), title="Synthesizer"))
            return

    if change_journal is not None:
        change_journal.finish(
            "completed" if report.output_path and not report.skipped_reason
            else "interrupted",
        )

    if report.skipped_reason:
        console.print(ui.warn_panel(report.skipped_reason, title="Synthesizer"))
        return

    if report.output_path is None:
        console.print(ui.warn_panel(
            "No output produced. Re-run with [cyan]--no-dry-run[/] to write the file.",
            title="Synthesizer",
        ))
        return

    vault_root = session.vault_root.resolve()
    try:
        display = Path(report.output_path).relative_to(vault_root)
    except ValueError:
        display = Path(report.output_path).name
    rows = [
        ("Selector",          Text(report.selector,                     style="grimore.accent")),
        ("Notes considered",  Text(str(report.notes_considered),        style="grimore.accent")),
        ("Excluded (generated)",
                              Text(str(report.notes_excluded_generated), style="grimore.muted")),
        ("Notes used",        Text(str(report.notes_used),              style="grimore.success")),
        ("Output",            Text(str(display),                        style="grimore.primary")),
    ]
    panel = ui.success_panel(ui.kv_table(rows), title="Synthesizer")
    if dry_run:
        panel = ui.info_panel(ui.kv_table(rows), title="Synthesizer (dry run)")
    console.print()
    console.print(panel)
    if report.sources:
        ui.section("Sources")
        for src in report.sources:
            console.print(Text.assemble(
                ("  • ", "grimore.muted"),
                (f"[[{src}]]", "grimore.accent"),
            ))


# ── Knowledge-graph export ────────────────────────────────────────────────


def _do_graph_export(
    session: Session,
    *,
    output: Path,
    fmt: str,
    include_suggested: bool = True,
    suggested_top: int = 3,
    suggested_threshold: float = 0.7,
) -> dict:
    """Body of ``grimore graph export``.

    Builds the graph (nodes + edges) then routes through the format
    writer. Returns the ``graph.stats()`` dict so callers (tests, the
    shell) can assert on counts without re-reading the file.
    """
    from grimore.cognition.graph import build_graph, write_graph, SUPPORTED_FORMATS

    fmt_lc = (fmt or "").lower()
    if fmt_lc in ("canvas",):
        fmt_lc = "obsidian-canvas"
    if fmt_lc not in SUPPORTED_FORMATS:
        console.print(ui.error_panel(
            f"Unsupported format: [bold]{fmt}[/].\n"
            f"Choose one of: [cyan]{', '.join(SUPPORTED_FORMATS)}[/].",
            title="Graph export",
        ))
        raise typer.Exit(code=1)

    ui.command_header(
        "graph export",
        f"→ {output} · format={fmt_lc} · suggested={'on' if include_suggested else 'off'}",
    )
    graph = build_graph(
        session,
        include_suggested=include_suggested,
        suggested_top=suggested_top,
        suggested_threshold=suggested_threshold,
    )
    write_graph(graph, output, fmt_lc)

    stats = graph.stats()
    rows = [
        ("Nodes",  Text(str(stats["nodes"]), style="grimore.success")),
        ("Edges",  Text(str(stats["edges"]), style="grimore.success")),
    ]
    for kind in ("wikilink", "suggested", "contradicts"):
        rows.append((
            f"  {kind}",
            Text(str(stats["by_kind"].get(kind, 0)), style="grimore.accent"),
        ))
    rows.append(("Output", Text(str(output), style="grimore.primary")))
    console.print()
    console.print(ui.success_panel(ui.kv_table(rows), title="Graph exported"))
    return stats


# ── Duplicate detection ───────────────────────────────────────────────────


def _do_dedupe(
    session: Session,
    *,
    threshold: Optional[float] = None,
    limit: int = 30,
    export: Optional[Path] = None,
) -> dict:
    """Body of ``grimore dedupe``.

    Report-only: renders exact-hash groups and near-duplicate pairs,
    optionally dumps the full report as JSON. Returns
    ``{"exact_groups": n, "near_pairs": n}`` so callers can assert on
    counts without parsing the console output.
    """
    from grimore.cognition.dedupe import find_exact_duplicates, find_near_duplicates

    if threshold is None:
        threshold = session.config.cognition.dedupe_threshold

    ui.command_header("dedupe", f"threshold={threshold:.2f} · limit={limit}")

    vault_root = session.vault_root

    def _rel(path: str) -> str:
        try:
            return str(Path(path).relative_to(vault_root))
        except ValueError:
            return path

    exact = find_exact_duplicates(session.db)
    near = find_near_duplicates(session.db, threshold=threshold, limit=limit)

    console.print()
    if exact:
        ui.section(f"Exact duplicates — {len(exact)} group(s)")
        for group in exact:
            t = ui.Table(
                box=ui.box.SIMPLE, show_header=False, padding=(0, 2), pad_edge=False,
            )
            t.add_column("Title", style="grimore.primary", no_wrap=True)
            t.add_column("Path", style="grimore.muted", overflow="fold")
            for _note_id, path, title in group.notes:
                t.add_row(title or "(untitled)", _rel(path))
            console.print(t)

    if near:
        ui.section(f"Near-duplicates — {len(near)} pair(s) ≥ {threshold:.2f}")
        t = ui.Table(
            box=ui.box.SIMPLE, show_header=True,
            header_style="grimore.muted", padding=(0, 2), pad_edge=False,
        )
        t.add_column("Score", justify="right", style="grimore.accent", no_wrap=True)
        t.add_column("Note A", style="grimore.primary", overflow="fold")
        t.add_column("Note B", style="grimore.primary", overflow="fold")
        for pair in near:
            t.add_row(f"{pair.score:.3f}", _rel(pair.a_path), _rel(pair.b_path))
        console.print(t)

    if not exact and not near:
        # Distinguish "clean vault" from "nothing indexed yet".
        count, _max_id = session.db.embeddings_signature()
        if count == 0:
            console.print(ui.info_panel(
                "No embeddings indexed yet. Run [cyan]grimore scan --no-dry-run[/] "
                "first so notes have vectors to compare.",
                title="Nothing to compare",
            ))
        else:
            console.print(ui.success_panel(
                f"No duplicates found at threshold [bold]{threshold:.2f}[/].",
                title="Vault clean",
            ))

    if export is not None:
        import json

        report = {
            "threshold": threshold,
            "exact": [
                {
                    "content_hash": g.content_hash,
                    "notes": [
                        {"note_id": nid, "path": path, "title": title}
                        for nid, path, title in g.notes
                    ],
                }
                for g in exact
            ],
            "near": [
                {
                    "a": {"note_id": p.a_id, "path": p.a_path, "title": p.a_title},
                    "b": {"note_id": p.b_id, "path": p.b_path, "title": p.b_title},
                    "score": round(p.score, 6),
                }
                for p in near
            ],
        }
        payload = json.dumps(report, indent=2, ensure_ascii=False)
        atomic_write(export, lambda fh: fh.write(payload.encode("utf-8")), mode="wb")
        console.print()
        console.print(ui.success_panel(
            f"Report saved to [bold cyan]{export}[/].", title="Exported",
        ))

    return {"exact_groups": len(exact), "near_pairs": len(near)}
