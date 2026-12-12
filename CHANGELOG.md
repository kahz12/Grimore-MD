# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `grimore overview` and `/overview` in the shell: what the vault is about,
  from the index and with no model call. Every category with its note count,
  the most-used tags, and each category's first notes with their summaries.
  `ask` cannot answer "what are my notes about?": it only sees the few
  passages closest to the question.
- The shell answers questions about the whole vault ("¿de qué tratan mis
  notas?", "what's in my vault?") with the overview instead of the Oracle,
  and `grimore ask` points them to `grimore overview`. Only whole questions
  match: "¿qué hay en mis notas sobre ranas?" names a topic and still asks.

### Changed
- Tags now reuse the vault's vocabulary. The tagger is shown the 40 most-used
  tags (after any in `taxonomy.yml`) and asked to reuse one when the note is
  really about it; a plural variant of a known tag (`frog`, `frogs`) takes
  the known spelling; a tag that only repeats the category (`history` on a
  note filed under History) is dropped; and the prompt asks for nouns, not
  lone adjectives. One test vault had 86 distinct tags for 13 notes, nearly
  all on a single note, so tags connected almost nothing.
- Long notes are tagged from 4 parts spread across the note instead of up
  to 12, and their tags are voted: a tag proposed by more parts ranks
  higher. Notes keep at most 8 tags, the range the tagging prompt already
  asks for. Before, the first parts' tags filled all 16 slots, so one-off
  details from the opening sections crowded out the note's subject. Each
  part is one model call, so the longest notes now take at most 5 calls
  instead of 13.
- Markdown notes are now chunked per heading, so citations name the section:
  `[[Kotlin Fundamentals#Null Safety]]` instead of a bare title. Before, a
  Markdown note was packed into chunks that ignored its headings, which mixed
  unrelated sections in one chunk and stored no anchor. Each chunk now also
  starts with the note title and the headings above it
  ("Kotlin Fundamentals > Variables > Null Safety"). This keeps the passage
  findable once it stands alone, inside the same `chunk_max_chars` budget.
  Text before the first section heading still cites as `[[Title]]`.
  Headings inside fenced code blocks are ignored; plain-text files are
  unchanged.
  - The first scan after upgrading re-chunks and re-embeds every Markdown note
    once. It does not re-tag, call the chat model or rewrite the notes. Later
    scans skip unchanged notes as before.
  - On the bundled corpus, without generating answers:
    - Spanish/English tuning set: the expected passage reached the model in
      18/20 cases instead of 16/20, with the right note still first in every
      turn.
    - Baseline tuning set: 44/44 instead of 43/44.
    - Held-out set, run once with the design fixed: 26/30 instead of 24/30.
      The right note came first in 25 of 26 turns instead of 26. The one loss
      is a follow-up whose rewrite dropped the conversation, so neither index
      found its evidence.
- `grimore eval` matches a heading locator when all its words appear in the
  fragment's heading, ignoring numbering, case, accents, emoji and
  punctuation: "Water and Turgor Pressure" matches "1.1. Water and Turgor
  Pressure". Before, the comparison was exact. Six dataset locators that named
  a parent section or a label that is not a heading now name the section that
  holds the passage. Markdown passages now have headings to check against, so
  a bare `[[Title]]` citation no longer counts as citing a heading-specific
  passage. Cited-evidence figures for Markdown are therefore stricter than in
  earlier reports.
- Hybrid retrieval now weighs the BM25 (keyword) ranking at 0.25 against the
  dense ranking (`[cognition].bm25_weight`, previously an implicit 1). At
  full weight, keyword hits in the question's language pushed out the right
  note when it was written in another language, which only the multilingual
  dense ranking can find. They also crowded out the right passage within a
  note. On the bundled corpus, without generating answers:
  - Spanish/English tuning set: the right note came first in 100% of turns
    instead of 80%, and the expected passage reached the model in 16/20
    cases instead of 12/20.
  - Baseline tuning set: the expected passage reached the model in 43/44
    cases instead of 39/44.
  - Held-out set, run once with the value fixed: right note first in 100%
    of turns instead of 96%, with no regressions.
  Set `bm25_weight = 1` to restore the previous ranking.

### Removed
- `grimore.collaboration`, the preparatory permission kernel. Nothing
  imported it and no surface used it.
- `grimore serve`, the HTTP API and the browser UI, with the `serve` extra
  (Starlette, uvicorn). The Obsidian plugin talks to `grimore mcp` over
  stdio, so MCP is now the only interface besides the CLI and the shell.
- `grimore pilot` and the Obsidian pilot measurement helper. The study never
  ran with outside participants.
- `grimore graph export` (JSON, DOT and Obsidian Canvas). Obsidian already
  draws the graph from the wikilinks that `grimore connect` writes.
- Category and tag overrides, review decisions and the scan progress file.
  Only the web UI could set or read them. Their tables stay in existing
  databases but are no longer read, so overrides made in the web UI no
  longer apply on the next scan.
- The unused `markdown-it-py` and `pydantic` dependencies and the
  `docx-rich` extra.

### Fixed
- `pip install .` built a wheel without `cognition`, `memory`, `ingest`,
  `utils` or `output`: with `namespaces = false`, setuptools skips folders
  that have no `__init__.py`. Editable installs and CI still worked, so
  nothing noticed. Every package now has one, and a test keeps it that way.
- `.gitignore` ignored every folder named `output/`, including the
  `grimore/output/` package, so new files there were silently left out of
  commits. The rule now only covers the top-level `output/`.
- The shell rejected questions with an apostrophe ("what's in my vault?")
  as a parse error. Unbalanced quotes are now an error only on a line that
  starts with a command; anything else is asked.
- `ask` and the shell answered Spanish questions in English: the prompt only
  said "in the language of the question", which qwen2.5:3b ignored. The
  answer request now names the language ("Answer in Spanish.") when the
  question makes it clear, the same fix the tagger already uses for
  summaries. Language detection moved to `grimore.cognition.language` and
  counts question words, so short questions are recognised too.
- Grimore read its own `## 🔗 Suggested Connections` section back as note
  content. Other notes' titles leaked into summaries and tags, the links
  pulled a note's embedding towards the notes it already linked to (so
  `connect` kept suggesting them), and every `connect` run changed the
  content hash and forced a re-tag. The Markdown reader now drops the
  section; it stays in the file for Obsidian. Notes that already have it
  are re-tagged and re-embedded once on the next scan.
- Markdown notes no longer get Grimore's diagnostics in their frontmatter.
  `section_analysis` (dozens of lines per long note) and `extraction` now go
  only to the sidecars of non-Markdown files; extraction coverage is also
  kept in the index. A Markdown note that already has these keys from an
  earlier scan loses them on its next write. The frontmatter Grimore
  writes into your notes is now just `tags`, `summary`, `category` and
  `last_tagged`.
- `grimore daemon` could hang for good on SIGTERM or Ctrl-C, ignoring further
  signals until killed. The handler wrote to the event log and set the stop
  event, and both take a lock. A signal runs its handler in the main thread
  between any two instructions, so one that arrived while that thread was
  writing to the event log, for example "daemon_started" at startup, waited
  forever for a lock its own thread held. A CI run hung for an hour this way.
  The handler now only records the signal. The main loop picks it up within
  half a second, logs it and shuts down as before.
- Summaries of Spanish notes came back in English. The tagger's prompt and
  example are English, and nothing named the note's language. The tagger now
  detects Spanish or English from function words and asks for the summary in
  that language through a per-field JSON template. Tags stay in English for
  every note, so a mixed-language library keeps one vocabulary for tag
  filters, distillation and connections. Naming only the summary language had
  turned the tags Spanish; one sentence naming both pulled qwen2.5:3b's
  summaries back to English. Over four Spanish notes, the summary came back
  in Spanish for 3/4 with qwen2.5:3b (was 0/4) and 4/4 with ministral-3:8b
  (was 2/4). English notes were unchanged. Tags were in English for 15 of 16.
- Follow-up questions were rewritten into search queries that added facts
  the conversation never mentioned, so retrieval followed the model's beliefs
  instead of the notes. About one rewrite in four did this:
  - it answered the question inside the query ("which generals?" became
    "e.g. Marius, Sulla, Caesar");
  - it invented the referent ("his successor" became "Commodus" instead of
    Trajan's successor Hadrian).
  The rewrite prompt now forbids this and asks for plain text; Markdown and
  quotes are stripped. A rewrite that still introduces a name or number absent
  from the conversation is discarded, and the previous question plus the
  follow-up is used instead. In a fresh run, none of 18 rewrites added
  facts and none kept Markdown. Retrieval held steady: on baseline tuning
  follow-ups, right note first 22/22 (was 21/22) and passage in context
  21/22 (unchanged); the held-out set, run once, was unchanged.
- The MCP `grimore_search` tool ignored a configured `rrf_k` and always
  fused with 60, so its "related passages" could differ from the ones used
  to answer. Every caller now uses the configured fusion values.

## [3.4.0] - 2026-10-22

Answers you can check, a web UI that covers the whole journey without a
terminal, and review tools for keeping a library current. Every addition to
the API, MCP and report formats adds new fields; existing ones keep their
meaning.

### Added
- **Inspectable evidence.** Answers carry `source_details`: the document, the
  exact indexed passage, a page or heading locator, and the source state
  (current, modified since indexing, or missing). Truncated passages are
  recovered in full. Answers also carry `citation_selections`, which tie each
  citation to the fragment it came from rather than the first title match. An
  `answer_status` (`supported`, `insufficient_evidence`,
  `conflicting_evidence`, `uncertain`) separates missing evidence from sources
  that disagree. Available in the CLI, shell, web UI, JSON API and MCP.
- **Optional sufficiency check before answering.** Enable it with
  `[cognition].answer_sufficiency_check` and tune it with
  `answer_sufficiency_timeout_s`. It is off by default and adds one model call.
  Answers must then cite explicit references per claim, and a failed or
  negative check blocks factual generation instead of guessing.
- **Harder PDFs.**
  - `[ingest].pdf_engine = "pdfplumber"` (extra `pdf-plumber`) reads by layout
    blocks and keeps ruled-table rows. On layouts it does not support, it falls
    back to the previous text.
  - Opt-in per-page OCR for pages without a text layer (extra `ocr`), with
    `ocr_language`, `ocr_max_pages` and `ocr_timeout_s`.
  - Per-page extraction coverage reaches sidecars, the source viewer, MCP and
    answers, so a partially read PDF is never presented as complete.
  - Changing the engine or OCR settings re-extracts on the next scan and
    reuses vectors for unchanged passages.
- **Web UI journey.**
  - Guided setup: pick a folder and models, validate them, and preview what a
    scan would write.
  - Live indexing progress, with skipped and failed files listed.
  - Category, tag and format scope applied to both the answer and the related
    passages; a scope with no matches never silently widens.
  - Conversation memory with a reset button.
  - A source viewer that highlights the cited passage.
  - Spanish and English interface, keyboard navigation, clearer errors.
  - Bundled fonts: the page makes no external requests.
  - A local/remote model indicator.
- **Scoped, token-protected writes from the web.** Applying setup, starting
  indexing, recording review decisions and correcting a note's
  classification. Operations that modify documents show a preview first,
  keep private backups and can be restored if nothing changed since.
- **Review inbox.** It gathers possible contradictions, near-duplicates and
  notes due for review, with their passages, the reason for each alert and
  analysis coverage. Confirm, dismiss and postpone decisions persist with a
  log. Human corrections to tags and categories survive later scans.
- **Topic syntheses** (preview only). A reviewable draft for a tag or
  category, with its sources and coverage warnings. Nothing is written.
- **Dates with provenance.** Publication, modification, indexing and last
  verification are stored separately. An unknown date stays unknown, and a
  recent import never makes a note look current.
- **MCP.** New tools: `grimore_library_info`, `grimore_get_source` (an exact
  indexed passage by identity, with a version check) and
  `grimore_review_inbox` (read-only).
- **Obsidian.** A read-only desktop plugin (`integrations/obsidian/`) for
  search, exact passages and review alerts. It talks to Grimore over MCP, is
  packaged reproducibly and is verified against its sources. It is not
  installed automatically, and manual acceptance in Obsidian is pending.
- **`grimore pilot init|check|observe`** prepares and records a pseudonymous
  user pilot without storing vault content.
- **Sensitive documents stay local.** A document containing personal data
  (such as e-mail addresses or IPs) is tagged and embedded only through
  loopback models, even when `allow_remote` is on; a remote-only setup refuses
  it before sending anything.
- **Evaluation.**
  - Phase-0 datasets: 100 cases in Spanish and English, split into tuning and
    evaluation sets.
  - Separate metrics for retrieval, citation validity, cited answers, expected
    passage in context, cited and selected, judge-estimated claim support, and
    abstention cues.
  - Human review queues, and full provenance (config, corpus, hardware).
  - `eval/run_phase0_baseline.py` runs the baseline in an isolated workspace.
- **Collaboration groundwork.** A library-scoped permission policy kernel
  (`grimore.collaboration`) with tests. It is not connected to any surface;
  Grimore remains single-user.
- `grimore eval --checkpoint <run.jsonl>` makes long real-model runs
  resumable. Each finished case is saved as it completes, and a rerun restores
  those cases instead of asking again. Cases whose generation failed are asked
  again. A checkpoint from a different run (cases, config, corpus, code, mode,
  k values or judge) is refused rather than merged.
- Eval provenance records `code_fingerprint`, a hash of the package sources
  and prompts, which identifies the code even in a dirty checkout.

### Changed
- In eval reports, `faithfulness` is now a deprecated alias of
  `citation_validity`, and it is `null` rather than `1.0` for an answer
  without citations.
- Default Ollama timeouts raised from 60/120 s to 300/300 s
  (`request_timeout_s` / `stream_timeout_s`). On a 4-core CPU without a GPU,
  the documented default model `qwen2.5:3b` took 72 s to answer a first
  question, most of it reading an 817-token prompt. With the old defaults a
  new user's first question timed out. Configs that set these keys explicitly
  are unaffected.

### Fixed
- A failed note write or index step is retried on the next scan instead of
  being recorded as done.
- Eval scored "expected passage in context" (and the cited and selected
  variants) as zero for every Markdown or plain-text source. Those fragments
  carry no heading anchor, and the check demanded one. Delivered fragments also
  keep their Markdown markup (bold, inline code), while expected passages are
  written without it. On the Phase-0 tuning set, with an unchanged system,
  the metric goes from 3/44 to 39/44. Heading locators that a fragment cannot
  confirm are now placed by the literal passage and counted in
  `evidence_locator_unverified_n`. Page locators and present headings stay
  strict.
- A model that returned nothing (for example Ollama restarting after an
  out-of-memory kill) was indistinguishable from an abstention in eval
  reports: the "The Oracle is silent." sentinel earned negative-case credit
  and counted as an incorrect abstention on answerable cases. Turns now
  record `generation_error`, skip the judges, and are counted in
  `generation_failure_n`, with a warning panel. Historical metric definitions
  are unchanged.
- Eval provenance reported `git_sha: null` whenever `grimore eval` ran
  outside the repository, such as from an isolated evaluation workspace. Git
  is now queried in the package's own directory.
- A model that gave no answer (timeout, Ollama down) was reported to users as
  "Insufficient evidence", with its retrieved notes listed as cited sources.
  `grimore ask` and the shell now show a "No answer" panel naming the timeout
  settings. The web UI shows an error status. The JSON API, the streamed
  `done` event and the MCP `grimore_ask` result gain a `generation_error` key,
  present only on failure; existing fields are unchanged.
- The streaming shell blamed Ollama ("returned no tokens. Is Ollama
  running?") when no note was relevant enough to ask the model. It also
  dropped answers delivered whole in the final event, as the opt-in
  sufficiency check does. The web UI likewise shows "no passages" instead of
  blaming the model in that case.
- Running the test suite from the repository root rewrote the suggested
  connections in the developer's own vault: one CLI test ran `grimore connect`
  against the real `grimore.toml`. It now runs in a temporary directory. Two
  tests that only passed with a local `grimore.toml` or with Pillow installed
  now use the tracked example config or skip.
- The test suite left files in the developer's user cache
  (`~/.cache/grimore`) on every run: shell history, indexing progress and
  private change backups. All tests now use a temporary cache.
- `grimore daemon status` listed "?" rows in its recent-events table. A
  background daemon's console output shares the event log, and those lines
  were shown as events. They are now skipped, so the table shows the last
  real events.

## [3.3.1] - 2026-08-11

### Fixed
- `grimore preflight` crashed with a GitPython traceback when the vault path
  did not exist — which is the state a new user is in when they run it, since
  the quick start puts it before creating a vault. `GitGuard` caught
  `InvalidGitRepositoryError` but not `NoSuchPathError`, so the failure buried
  the `vault_accessible` check that exists to explain the problem and suggest
  the fix. Present since before 3.2.0.
- The README sent readers from `pip install -e .` straight to `preflight` with
  no mention of where the config comes from, a dead end since `grimore.toml`
  stopped being tracked in 3.3.0. The quick start now copies
  `grimore.toml.example`, and says that `dry_run` ships on so a first scan
  shows what it would write rather than writing it.

## [3.3.0] - 2026-08-11

### Added
- Six previously hard-coded constants are now `grimore.toml` keys, all read
  with defaults so existing configs behave identically: `chunk_store_chars`,
  `context_max_chars`, `embed_batch_size`, `circuit_failure_threshold`,
  `circuit_cooldown_s` (`[cognition]`) and `max_turns` (`[shell]`). Setting
  `max_turns = 0` disables conversation memory outright.
- `grimore.toml.example` — a documented template replacing the tracked
  `grimore.toml`, which carried one machine's vault path, model names and
  timeouts. Copy it and edit your copy; the real file is now gitignored.
- Retrieval filters. `grimore ask` takes `--category`, `--tag` and `--format`,
  and `POST /api/search` the matching `category` / `tags` / `formats` keys, so
  a question can be aimed at one folder, one topic or one document type. They
  combine with AND, repeated `--tag` included, and `--category` covers
  descendants. Narrowing also makes retrieval faster: on 18k chunks a filter
  selecting 1% of notes runs 86% quicker than searching everything, and the
  whole selectivity range comes out at or below the unfiltered cost. A filter
  matching nothing returns nothing rather than falling back to the whole
  vault, and a malformed one on the API is a 400.
- `[cognition].conditional_rewrite` (default on) and
  `[cognition].rewrite_timeout_s` (default 60). A follow-up is now only
  rewritten into a standalone search query when it actually points at the
  previous turn — a pronoun, a demonstrative, an opening conjunction, or fewer
  than five words. A question that names its own subject retrieves the same
  documents either way, so the LLM round-trip is skipped: 30% off total rewrite
  time on the eval set, with Hit@1 and MRR unchanged. Set `conditional_rewrite`
  false to rewrite on every turn that has history.
- `[cognition].vec_matrix_cache` (default on) — the dense scoring matrix is
  stored as a `.npy` beside the database and reloaded memory-mapped, so a
  one-shot `grimore ask` no longer rebuilds it from the whole embeddings table.
  Costs 4 bytes per dimension per chunk on disk (~53 MB for 17,500 chunks at
  768 dims). Setting it false restores the previous behaviour and deletes any
  existing file.
- `bench/` — a benchmark harness for the persistence and retrieval paths:
  a seeded deterministic vault generator, an Ollama-shaped LLM stub, and a
  measurement script that counts SQLite connections and statements as well as
  timing scan / ask / connect / dense-matrix load. `bench/BASELINE_EN.md` and
  `bench/BASELINE_ES.md` record the numbers behind every change below.

### Changed
- `Database` now keeps **one SQLite connection per thread** for its lifetime
  instead of opening and closing one per operation, applying the PRAGMAs and
  the sqlite-vec load once rather than on each of the 73 data-access paths.
  It also enables `busy_timeout`, `cache_size` and `mmap_size`, which a
  connection discarded microseconds later could never benefit from. Measured
  on a 2000-note vault: 66,396 connection opens drop to 1 per thread and scan
  wall-clock falls 87.7%, because at 7.17 ms per connection the WAL `fsync`
  on every commit was the dominant cost of indexing. `Database.close()`
  reclaims connections opened on other threads, and is called from
  `Session.close()` and `daemon.stop()`.
- Embeddings for a note are written in **one transaction** instead of one per
  chunk (`store_embeddings_bulk`), for a further 16.2% off scan on a 600-note
  vault. The single-row `store_embedding` is unchanged.
- The Oracle resolves the titles and citation anchors for a whole result set
  in **two queries instead of two per retrieved chunk** (`get_note_titles`,
  `get_chunk_anchors_bulk`): 10 metadata queries per warm `ask` become 2.
  Retrieval itself is untouched, so answers and citations are byte-identical.
- The dense scoring matrix is built from a vector-only load instead of one
  that also fetched every chunk's stored text and kept it cached. Peak memory
  for that load drops 53.6% (121.2 MB to 56.3 MB on a 2000-note vault), leaving
  2.6 MB of overhead above the matrix itself where there used to be 67.6 MB.
  Chunk text is now fetched for the handful of results that need it, and
  `find_similar_notes(with_text=False)` skips even that for the callers that
  only read note ids and scores.
- `connect` scores every note against every chunk in one blocked matrix
  multiply rather than calling the single-query path once per note: 20.5 s down
  to 3.1 s on 2000 notes, with 2000 fewer queries. Suggested links are
  unchanged. Scores can differ in the last bits, since a matrix-by-matrix
  product accumulates in a different order than matrix-by-vector; measured at
  4.8e-07 worst case, with no observed change of ranking.
- HTTP read timeouts are no longer retried on inference calls. A read timeout
  on `/api/generate` means the model is still working, so retrying discarded
  work in progress and turned one over-budget call into three, reporting the
  failure 3x later than the configured timeout. Connection retries are kept —
  those are what let the daemon start before Ollama is up.
- The follow-up rewrite no longer inherits `request_timeout_s`. It runs before
  retrieval with nothing on screen, so a budget sized for answer generation
  (600 s is a plausible setting) made a slow rewrite look like a hang; it now
  has its own, and falls back to the original question on expiry.
- `migrate-embeddings` now drops the matrix cache on its final swap. The swap
  re-inserts every row under its original id, so the row count and max id come
  out identical even though every vector changed — nothing the cache seals on
  can detect that.
- EN/ES user guides document the new config keys, and explain how to **size**
  `request_timeout_s` / `stream_timeout_s` from a measurement rather than by
  guessing. `stream_timeout_s` in particular has to cover the entire prompt
  eval: Ollama emits no first token until it finishes, so a budget below that
  aborts having received nothing, which surfaces as the Oracle answering
  "returned no tokens" rather than as a timeout.

### Fixed
- An optional LLM call could disable the LLM for everything else. The
  follow-up rewrite runs on a deliberately tight deadline, and its timeouts
  counted toward the shared circuit breaker — five of them opened it, after
  which both further rewrites *and* answer generation were cancelled outright.
  `LLMRouter.complete(optional=True)` marks calls whose failure is not evidence
  of an unhealthy backend; they neither trip the breaker nor are blocked by it.
- `daemon stop` exited non-zero with a traceback after successfully stopping
  the daemon. The daemon unlinks its own PID file on the way out, so by the
  time the stopper saw the process gone the file was usually already missing
  and the removal raised FileNotFoundError. Present since before 3.2.0.
- The version reported by `/api/*` and by the MCP `serverInfo` had drifted to
  2.4.0 while the package shipped 3.2.0. Both now read it from the package, so
  they cannot diverge again.
- `LLMRouter`'s circuit-breaker counters are now guarded by a lock. Not a fix
  for an observed failure: a GIL build lost no increments across 160,000
  concurrent updates, so this is forward-compatibility for free-threaded
  builds on a path that already makes network calls.
- The sqlite-vec mirror could break silently. `_create_vec_table` set the
  cached dimension inside the transaction that creates `embeddings_vec`, so a
  rollback undid the DDL but left the attribute pointing at a table that no
  longer existed. Every later write then inserted into nothing, was downgraded
  to a warning, and the scan carried on — `embeddings` kept saving while no
  vector was mirrored, leaving a vec index that answers with a fraction of the
  vault. Recovery now happens within the same call, since the failing batch's
  rows commit either way.

## [3.2.0] - 2026-07-21

### Added
- `serve --strict-token` — requires the bearer token from loopback
  clients too. On Android/Termux any app on the device can reach
  localhost ports, so loopback is not a trust boundary there; strict
  mode closes that gap (the bundled web UI sends no token, so drive the
  API with explicit `Authorization` headers in this mode).
- `dedupe` command — finds duplicate notes with two deterministic, LLM-free
  signals: **exact** (bodies sharing a `content_hash`) and **near** (note
  pairs whose mean chunk vectors exceed a cosine threshold). Report-only —
  it never touches the vault or the index. Flags: `--threshold/-t`,
  `--limit/-n`, `--export/-e`.
- `eval` retrieval-quality harness, substantially expanded: new
  `--retrieval-k`, `--retrieval-only`, `--baseline` (hybrid RRF vs
  dense-only, per-metric delta), `--judge/--no-judge`, `--export`,
  `--history` (JSONL run ledger), `--compare` (regression gate, non-zero
  exit on any drop) and `--json` flags, plus Hit@1 / Hit@3, MRR and recall@k
  metrics. Expected-source matching is token-normalised (accent/emoji/case
  folded), so golden entries stay short and robust.
- CI now runs a mypy type-check job (gated on `grimore.memory` and
  `grimore.utils`) and reports test coverage (`pytest-cov`, report-only).
- `CHANGELOG.md` (this file).

### Changed
- Split the ~1,800-line `memory/db.py` "god object" into nine domain mixins
  (`schema`, `search`, `notes`, `chunks`, `embedding_migration`, `tags`,
  `upkeep`, `freshness`, `mirror_store`) plus a `_base` typing contract.
  `Database`'s public API is unchanged — every caller still imports the same
  class from the same module.
- Hybrid retrieval (RRF fusion of BM25 + dense) tuning in the connector and
  Oracle, with matching test coverage.
- CI actions bumped off the deprecated Node 20 runtime (`checkout@v7`,
  `setup-python@v6`).
- EN/ES user guides updated for the new `eval` flags and `dedupe`.

### Removed
- `requirements.txt` — it was an unpinned duplicate of the dependencies in
  `pyproject.toml`, which is the single source of truth. Install with
  `pip install -e .` (add extras as needed, e.g. `pip install -e ".[serve]"`).

### Fixed
- SQLite connections opened by `Database._get_connection` were never
  explicitly closed, leaking a file descriptor per call — harmless in
  one-shot CLI runs but a steady drip in the long-running daemon. It is now
  a context manager that commits/rolls back **and** always closes.
- Note and sidecar writes raised "a bytes-like object is required, not 'str'"
  on installs that resolved python-frontmatter 1.3.0, whose `dump()` no longer
  encodes when handed a binary file handle. `FrontmatterWriter` now serializes
  with `dumps()` and encodes explicitly, so writes work across frontmatter
  versions.
- Cleared all `ruff` findings (E402 import placement in `daemon.py` /
  `preflight.py`, explicit `strict=` on every `zip()`, an unused loop
  variable), and aligned the CI test job's dependencies with the suite.
- A migration test asserted on `click.exceptions.Exit`; recent `typer` no
  longer installs `click` as a top-level module, so the test now asserts
  `typer.Exit` (the type the code actually raises).

### Security
- Bounded the *decompressed* size of every zip member read from
  `.docx` / `.odt` / `.epub` files (100 MB ceiling, enforced while
  inflating — never trusting the zip header). The existing per-format
  caps bound the archive on disk, but deflate reaches ~1000:1, so a
  few-MB member inside a size-legal file could still balloon to
  gigabytes in memory before any parser saw it (zip-bomb DoS).
- The HTTP API's `GET /api/notes/{id}` and the MCP `grimore_get_note`
  tool now re-assert vault containment on the DB-stored path before
  reading the file, closing the one spot where a tampered index row or
  a symlink swapped after scanning could have exposed a file outside
  the vault to a caller. Escaping paths read as a plain 404 / not-found.
- Failed API-token attempts are now throttled per peer address: after
  10 bad tokens within 60 s, further attempts get HTTP 429 until the
  window expires. The constant-time compare already blocked timing
  attacks; this bounds the online guess *rate* on a LAN bind.
- `serve` warns when the API token is passed as a command-line argument
  (visible to other local users via `ps`) and recommends the
  `GRIMORE_API_TOKEN` env var; the guides' LAN examples now use the env
  var alone.

## [3.1.0] - 2026-06-24

First tagged release. Earlier history lives in the git log; this entry
summarizes the capabilities present at this version.

### Added
- Multi-format ingest: Markdown, TXT, HTML, DOCX, PDF, EPUB, ODT, RTF, DOC.
- Retrieval with vectorized numpy scoring and an optional `sqlite-vec`
  backend; opt-in cross-encoder reranking and semantic chunking.
- Interfaces: CLI, interactive shell, watch daemon, a read-only MCP server,
  and an opt-in local HTTP API + web UI (Starlette).
- Cognition modules: oracle Q&A, tagger, chronicler (note freshness),
  mirror (contradiction detection), claims, synthesizer, and graph export.
- Multi-vault profiles for fast context switching.
- GitHub Actions CI across Python 3.11 / 3.12 / 3.13, plus ruff linting.
- `[build-system]` declaration in `pyproject.toml` so editable installs no
  longer rely on a deprecated setuptools fallback.

### Fixed
- Preserve intentional exception suppression with `raise ... from None` at the
  CLI/validation boundaries that convert internal errors into clean exits.

[Unreleased]: https://github.com/kahz12/Grimore-MD/compare/v3.4.0...HEAD
[3.4.0]: https://github.com/kahz12/Grimore-MD/releases/tag/v3.4.0
[3.3.1]: https://github.com/kahz12/Grimore-MD/releases/tag/v3.3.1
[3.3.0]: https://github.com/kahz12/Grimore-MD/releases/tag/v3.3.0
[3.2.0]: https://github.com/kahz12/Grimore-MD/releases/tag/v3.2.0
[3.1.0]: https://github.com/kahz12/Grimore-MD/releases/tag/v3.1.0
