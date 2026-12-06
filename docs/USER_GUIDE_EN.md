# Grimore — User Guide (English)

> A local-first knowledge engine for document vaults — Markdown, PDF,
> EPUB, DOCX, ODT, RTF, HTML, TXT — all handled by the same pipeline.
> Everything runs against a loopback Ollama; no API keys, no telemetry, no cloud.

---

## Table of contents

1. [What Grimore is (and what it isn't)](#1-what-grimore-is-and-what-it-isnt)
2. [Requirements](#2-requirements)
3. [Installation](#3-installation)
4. [Your first vault — the five-minute tour](#4-your-first-vault--the-five-minute-tour)
5. [The `grimore.toml` file](#5-the-grimoretoml-file)
   - [Supported formats](#supported-formats)
   - [Sidecars: how non-MD metadata is stored](#sidecars-how-non-md-metadata-is-stored)
   - [Opt-in engines: PDF backends, OCR, magic-byte sniffer](#opt-in-engines-pdf-backends-ocr-magic-byte-sniffer)
   - [Multi-vault profiles](#multi-vault-profiles)
6. [Day-to-day commands](#6-day-to-day-commands)
   - [`scan`](#scan)
   - [`connect`](#connect)
   - [`ask`](#ask)
   - [`eval`](#eval)
   - [`tags`](#tags)
   - [`dedupe`](#dedupe)
   - [`prune`](#prune)
   - [`status`](#status)
   - [`preflight`](#preflight)
   - [`pilot`](#pilot)
   - [`daemon`](#daemon)
   - [`maintenance run`](#maintenance-run)
   - [`migrate-embeddings`](#migrate-embeddings)
   - [`category`](#category)
   - [`chronicler`](#chronicler)
   - [`mirror`](#mirror)
   - [`distill`](#distill)
   - [`graph export`](#graph-export)
   - [`mcp`](#mcp)
   - [`serve`](#serve)
7. [The interactive shell — `grimore shell`](#7-the-interactive-shell--grimore-shell)
   - [Composing input](#composing-input)
   - [Slash commands](#slash-commands)
   - [`@`-mentions](#-mentions)
   - [Pinning notes](#pinning-notes)
   - [Approval prompts](#approval-prompts)
   - [Saving transcripts](#saving-transcripts)
   - [Conversation persistence — `/thread`, `/resume`, `/threads`](#conversation-persistence--thread-resume-threads)
   - [Conversation memory & `/forget`](#conversation-memory--forget)
   - [Switching models live](#switching-models-live)
   - [Bottom toolbar](#bottom-toolbar)
   - [Vi-mode](#vi-mode)
8. [Taxonomy: `taxonomy.yml`](#8-taxonomy-taxonomyyml)
9. [Frontmatter conventions](#9-frontmatter-conventions)
10. [Privacy & safety](#10-privacy--safety)
11. [Integrations — MCP, HTTP API, OpenAI-compatible backends](#11-integrations--mcp-http-api-openai-compatible-backends)
12. [Working with bigger models](#12-working-with-bigger-models)
13. [Troubleshooting](#13-troubleshooting)
14. [Glossary](#14-glossary)

---

## 1. What Grimore is (and what it isn't)

Grimore watches a directory of documents (your **vault**) and turns it
into a queryable knowledge base. Markdown is the first-class citizen, but
**PDF, EPUB, DOCX, ODT, RTF, HTML and TXT** are extracted by the same
pipeline. For every document it:

- extracts **tags** and a one-paragraph **summary** with a local LLM (the
  summary in the document's language, the tags always in English so one
  vocabulary covers a mixed-language library),
- files it under one **category** in a hierarchical tree,
- splits the body into **chunks**, embeds each chunk into a **vector**,
- proposes **wikilinks** between semantically related notes,
- answers questions in natural language with **citations back to your own notes**.

Everything sits on top of an **SQLite** database with WAL mode and an **FTS5**
index. Retrieval fuses **BM25** (full-text) and **cosine similarity** (vectors)
via **Reciprocal Rank Fusion** (RRF).

**What Grimore is not:**

- It is not a note editor. Use Obsidian / Logseq / your text editor.
- It is not a cloud sync service. Pair it with `git`, Syncthing, or whatever
  you already use.
- It is not an "AI agent" that edits your notes autonomously. Every
  destructive operation defaults to **dry-run**.

---

## 2. Requirements

| Component | Minimum | Notes |
| :--- | :--- | :--- |
| Python | 3.11 | Type-hint syntax used throughout. |
| Ollama | Latest stable | Listening on `127.0.0.1:11434`. |
| Disk | ~1.5 GB per small embedding model | Models live under `~/.ollama`. |
| RAM | 8 GB | For `qwen2.5:3b` + `nomic-embed-text`. 14B-class models want 16 GB+. |
| `git` | Any modern version | Required for the safety-snapshot net. |

Supported OSes: **Linux** and **Windows** are the primary targets. **Termux on
Android** is an alternative supported environment.

Recommended chat models (local):

- `qwen2.5:3b` — the documented default; fast and well-behaved on CPU.
- `qwen3.5:0.8b` — even faster, but emits a "thinking" phase the Oracle has
  to wait through before tokens appear.
- `ministral-3:14b` — slower but stronger reasoning. Bump
  `cognition.request_timeout_s` to 600+ before using.

Recommended embedding model:

- `nomic-embed-text` — the documented default.
- `embeddinggemma:latest` — an alternative if you want Google's encoder.

---

## 3. Installation

```bash
git clone https://github.com/kahz12/Grimore-MD.git
cd Grimore-MD
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
```

Confirm everything is wired up:

```bash
grimore preflight
```

`preflight` checks four things, in order:

1. The config file is loadable.
2. Ollama is reachable.
3. The chat and embedding models you configured are actually pulled.
4. The vault path exists, and (unless `--no-check-git`) is a git repository.

Any blocking error exits with code 1 and a panel telling you exactly which
line to look at.

---

## 4. Your first vault — the five-minute tour

Assume your notes live under `~/notes`.

```bash
cd ~/notes
git init                                            # safety net
echo "vault.path = \"~/notes\"" > grimore.toml      # see §5 for the full file

grimore preflight                                   # green panel = ready
grimore scan --dry-run                              # preview what would be tagged
grimore scan --no-dry-run                           # actually write tags + index
grimore connect --no-dry-run                        # add wikilinks
grimore ask "what threads through my notes on memory?"
```

You now have a tagged, embedded, link-injected vault and you've asked your
first Oracle question. From here you can either keep using the one-shot
commands or open the **interactive shell** (§7) and stay inside it:

```bash
grimore shell
```

---

## 5. The `grimore.toml` file

Grimore looks for `grimore.toml` in the current working directory. The shipped
defaults are safe: nothing leaves your machine, and write-mode is opt-in. A
complete annotated example:

```toml
[vault]
path = "./vault"
ignored_dirs = [".obsidian", ".trash", ".git", "Templates"]
# Document formats Grimore will pick up, by lowercase extension. The
# default tracks every adapter shipped with Grimore that uses pure-Python
# or stdlib-only extraction. Add "doc" if you have antiword installed.
formats = ["md", "txt", "html", "htm", "docx", "pdf", "epub", "rtf", "odt"]
# Hidden root, relative to the vault, where Grimore mirrors a `.md`
# sidecar for every non-Markdown document. The original binaries are
# never mutated; tags, summaries and suggested-link blocks live here.
sidecar_dir   = ".grimore/sidecars"
# Set false to keep all non-Markdown metadata in the DB only (no
# sidecars on disk).
write_sidecars = true
# Optional label shown in the shell's bottom toolbar. Defaults to the
# directory name when unset.
display_name = "Library"

[cognition]
model_llm_local       = "qwen2.5:3b"
model_embeddings_local = "nomic-embed-text"
allow_remote          = false   # block non-loopback Ollama / OpenAI endpoints
hybrid_search         = true    # BM25 + cosine via RRF
rrf_k                 = 60      # RRF rank-weight; lower = steeper
bm25_weight           = 0.25    # keyword list weight in the fusion; 1 = classic RRF
connect_threshold     = 0.7     # cosine floor for a suggested wikilink
dedupe_threshold      = 0.90    # cosine floor for a near-duplicate pair
request_timeout_s     = 300     # /api/generate, JSON path
stream_timeout_s      = 300     # /api/generate, streaming path
embed_timeout_s       = 30      # /api/embeddings
# Experimental pre-generation sufficiency check: one extra model call.
# It does not guarantee semantic support. Failed or insufficient checks
# block factual generation; answerable questions may also be rejected.
# Enabled mode requires explicit references per answer claim and buffers
# streaming until validation.
answer_sufficiency_check = false
answer_sufficiency_timeout_s = 180  # positive integer, per check
# Second-stage re-rank after RRF fusion. Off by default — it costs a
# pass over `rerank_pool` candidates per query. The "llm" engine asks
# the local chat model to rate each candidate (no extra install,
# ~15–30 s/query); "cross-encoder" uses a sentence-transformers
# reranker (sub-second; needs the `reranker` extra).
rerank          = false
rerank_pool     = 20
rerank_engine   = "llm"          # "llm" | "cross-encoder"
rerank_model    = "BAAI/bge-reranker-base"
# Vector backend. "auto" (default) uses sqlite-vec when the extension
# is installed and the index dimension matches, else falls back to
# numpy matmul. Force "numpy" to pin the in-memory path; "sqlite-vec"
# requires the optional extra and the wheel to load cleanly.
vector_backend  = "auto"
# LLM backend dispatch. "ollama" (default) keeps v2.x behaviour. Set
# to "openai" to talk to any OpenAI-compatible server (llama.cpp,
# vLLM, LM Studio, OpenRouter, OpenAI). See §11 for full details.
llm_backend     = "ollama"
llm_base_url    = ""              # e.g. "http://localhost:8080/v1" for llama.cpp server
llm_api_key_env = "GRIMORE_LLM_API_KEY"   # env var holding the bearer token
# Tunables. All optional: omitting them reproduces the historical behaviour
# exactly, which is the value shown here.
chunk_store_chars = 500      # chunk text mirrored into the embeddings table.
                             # This is what the cross-encoder re-ranker sees,
                             # so raising it improves its precision at the cost
                             # of DB size and memory on every full-table load.
context_max_chars = 16000    # cap on the joined context injected into the LLM.
                             # Models with a larger window can afford more.
embed_batch_size  = 32       # texts per /api/embed request. Larger batches cut
                             # round-trips on a batching server.
circuit_failure_threshold = 5    # back-to-back failures before the breaker opens
circuit_cooldown_s        = 120  # seconds to short-circuit before retrying
conditional_rewrite = true   # rewrite a follow-up into a standalone search
                             # query ONLY when it points at the previous turn
                             # (pronouns, demonstratives, an opening
                             # conjunction, or fewer than 5 words). A question
                             # that names its own subject retrieves the same
                             # documents either way, so the round-trip is
                             # skipped. Set false to rewrite whenever there is
                             # history.
rewrite_timeout_s = 60       # budget for that rewrite alone. It runs before
                             # retrieval with nothing on screen, so it must not
                             # inherit request_timeout_s. On expiry the
                             # original question is used. Its failures do not
                             # count toward the circuit breaker: it is optional
                             # work, and opening the breaker would cancel
                             # answer generation too.
vec_matrix_cache  = true     # store the dense scoring matrix as a .npy beside
                             # the database and reload it memory-mapped.
                             # Without it every one-shot `grimore ask` rebuilds
                             # it by reading every vector. Costs 4 bytes per
                             # dimension per chunk (~53 MB for 17,500 chunks at
                             # 768 dims). Set false for the previous behaviour;
                             # doing so deletes any existing file.

[ingest]
# PDF engine. "pypdf" is the always-available default; "pdfplumber" and
# "pymupdf" are opt-in extras with their own install hints in preflight.
# PyMuPDF is AGPL — verify licence compatibility before switching.
pdf_engine    = "pypdf"
# OCR fallback for scanned PDFs (image-only pages). Off by default;
# requires the `ocr` extra, `tesseract` and a Poppler renderer
# (`pdfinfo` and either `pdftoppm` or `pdftocairo`) on PATH.
ocr           = false
ocr_language  = "eng" # "spa" for Spanish; "spa+eng" to combine languages
# Seconds per stage and page: rasterization, then recognition.
# Must be a positive integer; one page can consume both limits.
ocr_timeout_s = 30
# Maximum OCR attempts per PDF; 0 keeps processing unlimited.
# Failed attempts count; readable digital pages do not consume the limit.
ocr_max_pages = 0
# Magic-byte sniffer for misnamed / extension-less files. Off by
# default; requires the `sniff` extra (python-magic) and libmagic.
sniff_magic   = false
# Chunker engine. "markdown" (default) splits on headings + size cap,
# deterministic and free at scan time. "semantic" embeds each
# sentence and splits on topic shifts — better recall on long-form
# prose at the cost of one embedding per sentence during scan.
chunker            = "markdown"
semantic_threshold = 0.55     # cosine drop that triggers a new chunk
chunk_max_chars    = 1500     # hard cap regardless of engine

[memory]
db_path = "grimore.db"

[output]
auto_commit = true  # git snapshot before every write
dry_run     = true  # safe default — opt in with --no-dry-run

[maintenance]
enabled         = true
interval_hours  = 24
vacuum          = true
purge_tags      = true
wal_checkpoint  = true

[chronicler.windows]
"tech/"        = 90
"tools/"       = 90
"infra/"       = 90
"dev/"         = 180
"code-snippets/" = 180
"concepts/"    = 0    # 0 = never stale
"theory/"      = 0
"journal/"     = 0
"daily/"       = 0

[daemon]
enabled         = false
log_events      = true
debounce_seconds = 45    # batch rapid editor saves into one re-index
poll_fallback    = false # use polling instead of inotify (NFS, FUSE, Termux)
poll_interval_s  = 30.0

[shell]
vi_mode         = false  # set true for prompt_toolkit vi-mode
fuzzy_threshold = 55     # 0–100, rapidfuzz score floor for @-completions
# Where /thread save writes conversation transcripts. Relative paths
# anchor under your home directory, so the default lives at
# ~/.grimore/threads. Absolute paths are honoured as-is.
threads_dir     = ".grimore/threads"
# Prior Q&A turns kept as conversational context for the Oracle's query
# rewrite. Every turn is prepended to the prompt, so a large window costs
# tokens on each follow-up. 0 disables conversational memory.
max_turns       = 3

# Optional: named vault profiles. Each [profiles.<name>] block
# deep-merges over the top-level sections when activated by
# `--profile <name>` or `GRIMORE_PROFILE=<name>`. See §5 → "Multi-vault profiles".
# [profiles.work]
# [profiles.work.vault]
# path = "/home/me/work-notes"
# [profiles.work.cognition]
# model_llm_local = "qwen2.5:14b"
```

Unknown keys are logged at WARNING and ignored — copy-pasting old config
snippets won't crash the CLI.

### Supported formats

| Extension | Adapter           | Notes                                                                    |
|-----------|-------------------|--------------------------------------------------------------------------|
| `md`      | Markdown          | First-class. Frontmatter, wikilinks, writeback. Headings → sections.     |
| `txt`     | Plain text        | Stdlib only. First non-blank line becomes the title fallback.            |
| `html`    | HTML / XHTML      | `<title>`, then first `<h1>` / `<h2>`. Needs `beautifulsoup4`.           |
| `htm`     | HTML (alias)      | Same adapter as `.html`.                                                 |
| `docx`    | DOCX (OOXML)      | Pure-stdlib: `zipfile` + `xml.etree`. Headings → sections.               |
| `pdf`     | PDF               | Per-page sections; page anchors flow through to citations as `#p.N`.     |
| `epub`    | EPUB              | Spine-order chapters → sections; titles from OPF metadata then nav.      |
| `rtf`     | RTF               | `striprtf`; one anchor-free section.                                     |
| `odt`     | OpenDocument Text | Pure-stdlib zip+XML. Mirrors the DOCX flow for ODT outlines.             |
| `doc`     | Legacy `.doc`     | **Opt-in.** Add `"doc"` to `formats` and install `antiword` on PATH.     |

For paginated formats, citations gain an anchor automatically — an
answer drawn from page 137 of *Designing Data-Intensive Applications*
renders as `[[Designing Data-Intensive Applications#p.137]]`. For
structured formats, the anchor falls back to the enclosing heading.

### Sidecars: how non-MD metadata is stored

Grimore never mutates a PDF / EPUB / DOCX / ODT / RTF / HTML / TXT
source. Instead, the cognition layer writes a `.md` **sidecar** under
`<vault>/<sidecar_dir>/` (default: `.grimore/sidecars/`) that mirrors
the source path:

```
vault/
  Books/Designing-Data-Intensive-Applications.pdf
  .grimore/
    sidecars/
      Books/Designing-Data-Intensive-Applications.pdf.md
```

The sidecar carries frontmatter (`tags`, `summary`, `category`,
`last_tagged`) and — once `grimore connect` has run — a `## Suggested
Connections` block. The original `.pdf` extension is preserved in the
sidecar name so `Foo.pdf` and `Foo.epub` never collide on a single
`Foo.md`. Set `write_sidecars = false` to keep all of this DB-only.

`@`-mentions in the shell are sidecar-aware: typing `@my-book` resolves
to the binary source, but the attachment Grimore feeds the model comes
from the sidecar's clean extracted text.

### Opt-in engines: PDF backends, OCR, magic-byte sniffer

These knobs live under `[ingest]` and stay off until you set them.
Preflight (`grimore preflight`) only probes the ones you've enabled,
so a default install reports a clean ✓ row per format.

- **Alternative PDF engines.** `pdfplumber` adds block-based reading order
  and rows from ruled tables, and falls back explicitly to the previous text
  on layouts it does not support. `pymupdf` is another optional engine
  (AGPL — verify licence compatibility). Install the matching extra:

  ```bash
  pip install 'grimore[pdf-plumber]'
  pip install 'grimore[pdf-mupdf]'   # AGPL-3.0
  ```

  Then set `pdf_engine` to `"pdfplumber"` or `"pymupdf"`. The change
  lands on the next scan without any restart.
  The `pdfplumber` layout revision also refreshes previously indexed PDFs on
  the next scan, without modifying the original file.

- **OCR for scanned PDFs.** Pages with an empty text layer can be
  rasterised and OCR'd via `tesseract`. This requires the Python extra
  (`pip install 'grimore[ocr]'`), the `tesseract` binary, and Poppler
  (`pdfinfo` plus `pdftoppm` or `pdftocairo`). Then set `ocr = true`.
  OCR sections are tagged with
  the synthetic heading `(ocr)` so reviewers can audit them. Select models
  with `[ingest].ocr_language = "spa"` or `"spa+eng"`; `"eng"` remains the
  default. All requested Tesseract language data must be installed (on Linux,
  `sudo apt-get install tesseract-ocr-spa` adds Spanish). Preflight reports
  missing data instead of silently choosing another language. Changing the
  language while OCR is enabled re-extracts unchanged PDFs on the next scan,
  retaining vectors for identical passages.

If OCR is requested but no text is recovered, page diagnostics may identify
missing tools, a rendering failure, a recognition failure, or no recognised
text. The source viewer shows the cause without exposing engine error details.
A PDF with no recoverable text retains its indexed record and sidecar with
`partial` status, but creates no search chunks or model-generated tags and
summary from an empty body.
If OCR tools are missing or rendering or recognition fails, the next scan retries that PDF even
when its bytes are unchanged. Unchanged recovered text does not require
reclassification or recalculation of identical vectors.

If a PDF's bytes change but its extracted text remains identical, the next
scan refreshes the existing sidecar's extraction diagnosis and source hash
without retagging. It also refreshes indexed page anchors, reusing vectors
for identical chunks and embedding only chunks whose text changes when page
boundaries move. User-written sidecar notes are preserved. A failed sidecar
write or incomplete embedding leaves the old file fingerprint in place so
the next scan can retry.

- **Magic-byte sniffer.** When `sniff_magic = true`, files whose
  extension is missing or doesn't match `formats` are inspected for
  their actual content type (via `libmagic`) and routed to the right
  adapter if one exists. Useful for vaults that hold ad-hoc downloads.
  Install the `sniff` extra and a system `libmagic` (Linux:
  `apt install libmagic1`; Termux: `pkg install file`; Windows:
  `pip install python-magic-bin`).

### Multi-vault profiles

A single `grimore.toml` can carry several named **profiles**. Each
`[profiles.<name>]` block holds overrides that *deep-merge* over the
top-level sections — anything you don't override is inherited. Pick a
profile per invocation with `--profile <name>` (any command), or set
the `GRIMORE_PROFILE` environment variable to make it the default.

```toml
# Top-level keys still apply when no profile is selected.
[vault]
path = "./vault"
display_name = "Personal"

[cognition]
model_llm_local = "qwen2.5:3b"

# A heavier office machine + a different vault path.
[profiles.work]
[profiles.work.vault]
path = "/home/me/work-notes"
display_name = "Work"
[profiles.work.cognition]
model_llm_local = "qwen2.5:14b"
request_timeout_s = 600
```

```bash
grimore --profile work ask "what changed in last week's standups?"
GRIMORE_PROFILE=work grimore shell
```

Precedence: the `--profile`/`-P` flag beats `GRIMORE_PROFILE`, which
beats the unprofiled defaults. An unknown profile name fails fast
with a clear error message instead of silently falling back to the
defaults. `grimore status` shows the active profile name next to the
vault path.

Lists are replaced wholesale, not concatenated — `formats = ["md"]`
inside a profile means *only* Markdown, not "Markdown also".

---

## 6. Day-to-day commands

Run `grimore <cmd> --help` for the authoritative flag list. Below is a
detailed walk-through.

### `scan`

```bash
grimore scan [-p PATH] [--dry-run|--no-dry-run] [--json]
```

Walks the vault, tags new or changed documents in every configured
format, and refreshes the embedding index.

- `-p, --vault-path` — override the vault path for this run only.
- `--dry-run` / `--no-dry-run` — flip without touching the config.
- `--json` — emit JSON-formatted structured logs (handy in CI / monitoring).

**Idempotency.** Two-tier hashing: a cheap SHA-256 of the file bytes
(`file_hash`) gates the expensive extraction step; only documents
whose bytes have changed normally pay for re-extraction. Within that, an
unchanged content-hash skips the LLM call entirely. PDFs are the exception:
the index records the active extraction engine, OCR setting, and OCR timeout.
Changing these settings makes the next scan re-extract affected PDFs even
when their bytes are unchanged, refreshing passages and page anchors. Vectors
for chunks whose text is still identical are reused. Re-scanning a vault
without file or extraction-setting changes remains effectively free even for
a 500 MB PDF library. `--dry-run` previews the pending reprocessing without
updating the stored extraction profile.

**What gets written.** When run with `--no-dry-run`:

- `tags`, `summary`, `category`, `last_tagged` are written into each note's
  YAML frontmatter,
- the SQLite row is upserted,
- per-chunk embeddings are stored under a key of `sha256(model ‖ chunk)`
  (changing embedding model invalidates the cache cleanly).

**Privacy escape hatch.** A note with `privacy: never_process` in its
frontmatter is skipped before the LLM is invoked.

### `connect`

```bash
grimore connect [--dry-run|--no-dry-run] [-t THRESHOLD]
```

Walks every note and finds semantically similar siblings via cosine
similarity. When run with `--no-dry-run`, it idempotently maintains a
`## Suggested Connections` block at the end of each note containing
wikilinks to its strongest matches.

- `-t, --threshold` — cosine floor, in `[0.0, 1.0]`. Default comes from
  `cognition.connect_threshold` (0.7). Lower = more (noisier) suggestions.

The block is regenerated, not appended-to — running `connect` repeatedly is
safe.

### `ask`

```bash
grimore ask "<question>" [-k N] [-e PATH]
```

A one-shot Retrieval-Augmented Generation query.

- `-k, --top-k` — how many context chunks to retrieve (default 5). More
  chunks = richer answer, but a slower model.
- `-e, --export PATH` — render the answer + sources as a markdown note at
  `PATH` instead of streaming to stdout.

The Oracle always cites the documents it pulled context from. Citations
appear at the end of the answer as `[[title]]` links — and for
paginated or structured formats they gain an anchor:
`[[Designing Data-Intensive Applications#p.137]]` for PDFs,
`[[Annual Report#Chapter 3]]` for Markdown, DOCX, EPUB and ODT. Text
before a note's first section heading, and plain-text files, cite as a
bare `[[title]]`.

Hallucinated citations (titles the model invents that weren't in the
retrieved context) are stripped from the rendered answer and logged at
`oracle_citation_hallucinated`. The returned source list always
reflects the *retrieved* notes, not whatever the model claimed.

Narrow what gets searched with `--category`, `--tag` and `--format`:

```bash
grimore ask "retention policy?" --category infra
grimore ask "retention policy?" --tag compliance --tag security   # both tags
grimore ask "what do the PDFs say?" --format pdf
```

The filters restrict which notes are searched at all, so the Oracle can only
cite from what survives them. They combine with AND, and so do repeated
`--tag`. `--category` includes descendants, so `infra` also covers
`infra/networking`. When nothing matches, the command says so and stops rather
than quietly answering from the whole vault.

There is no date filter. The only timestamps on a note record when the scanner
last touched it, not anything about the document, so after one scan every note
shares a timestamp — a "modified after" filter built on that would sort by scan
order.

### `eval`

```bash
grimore eval [-g PATH] [-k N] [--retrieval-k N] [--retrieval-only]
             [--baseline] [--judge/--no-judge] [--export PATH]
             [--history PATH] [--compare PATH] [--checkpoint PATH] [--json]
```

Runs a golden Q&A set against the Oracle and reports retrieval and
answer-quality metrics. Defaults to `eval/grimore_golden.yaml`.

| Metric | What it measures |
|---|---|
| **hit@1 / hit@3** | Whether an expected source is the top-ranked hit / among the top 3. |
| **recall@k** | Fraction of expected sources that appear in the top-k retrieved set. |
| **MRR** | Mean reciprocal rank of the first expected source hit. |
| **citation validity** | Share of emitted citations that point at a retrieved source. Empty (not 1.0) when the answer cites nothing; `faithfulness` is a deprecated alias. |
| **cited answers** | Share of answerable questions whose answer cites at least one source. |
| **evidence in context / cited / selected** | Whether the expected passage reached the model, was cited with its page or heading, and was the exact fragment the citation selected. |
| **abstention** | Refusal cues on unanswerable questions, and on answerable ones (wrong refusals). Cues are heuristic; reports keep a human review queue. |
| **keyword recall** | Fraction of expected keywords present in the answer body. |
| **answer relevance** | LLM-as-judge: local model rates the answer 0–10 vs the question. |
| **p50 / p95 latency** | Wall-clock per turn. |

- `-g, --golden` — path to the YAML golden set.
- `-k, --top-k` — passages fed to the answer per question (default 5).
- `--retrieval-k` — depth of the ranked pool scored for Hit@k / MRR,
  independent of `--top-k` (default 10).
- `--retrieval-only` — score ranking only and skip answer generation.
  Fast, and runs without a chat model — run it on every change. Single
  questions rank the same way on every run (with the default `rerank`
  off). Follow-ups that refer back to an earlier turn ("and who
  organised it?") still use the chat model to rewrite their query, so
  their ranking can vary between runs; without a chat model they are
  searched as typed and rank worse.
- `--baseline` — run twice, hybrid (RRF) vs dense-only, and show the
  per-metric delta so you can see what BM25 fusion is buying you.
- `--no-judge` — skip the LLM-as-judge pass (handy offline / fast CI).
- `--export` — dump the full report as JSON for downstream tooling.
- `--history` — append a one-line run record to a JSONL ledger, for
  tracking metric trends across runs.
- `--compare` — diff this run against a previous `--export` JSON and
  exit non-zero on any regression. Combined with `--retrieval-only`
  this makes a cheap CI quality gate:

  ```bash
  grimore eval --retrieval-only --export run.json --compare last-good.json
  ```

  A follow-up whose ranking changes from one run to the next counts as a
  regression, so re-run before treating a lone follow-up regression as
  real.

- `--checkpoint` — save each finished case to a JSONL file and resume from
  it when the same command runs again. Use it for long runs with a real
  model: an interruption costs at most the case in progress. Cases whose
  model gave no answer are asked again, and a file from a different run
  (questions, config, corpus, code or options) is refused. A report whose
  `generation_failure_n` is above zero counted model failures as refusals;
  rerun those cases before relying on it.
- `--json` — JSON-formatted structured logs.

The golden set format is one entry per Q&A item with optional
`follow_ups` so conversation memory (`Oracle.history`) is exercised
too. Schema version is pinned; unknown keys raise so typos surface
immediately. See `eval/grimore_golden.yaml` for a working example.

### `tags`

```bash
grimore tags [-n N]
```

Frequency table of every tag in use. `-n` caps the rows shown (default 30).

### `dedupe`

```bash
grimore dedupe [-t THRESHOLD] [-n N] [-e report.json]
```

Finds duplicate notes at two levels: **exact** copies (same content hash —
re-imports, stray backups) and **near-duplicates** (note pairs whose
mean-pooled chunk vectors exceed a cosine-similarity threshold — rewrites,
`file (1).md` edits). Report-only: nothing in the vault or the index is
touched. Deterministic and LLM-free, so it runs even while Ollama is busy.

- `-t, --threshold` — minimum cosine to report a pair, in `[0.0, 1.0]`
  (default `[cognition].dedupe_threshold`, 0.90).
- `-n, --limit` — max near-duplicate pairs shown, best scores first (default 30).
- `-e, --export` — write the full report (both sections) as JSON.

### `prune`

```bash
grimore prune [-p PATH] [--dry-run|--no-dry-run]
```

Removes DB rows for notes that have disappeared from disk, then purges any
tag rows nobody references anymore. **Dry-run by default** — pass
`--no-dry-run` to actually delete.

### `status`

```bash
grimore status
```

A dashboard showing vault path, cognition models, DB size, daemon status,
last scan time, and similar at-a-glance data. Equivalent to `/status`
inside the shell.

### `preflight`

```bash
grimore preflight [--check-git|--no-check-git]
```

Validates config, Ollama connectivity (with model-presence checks), and
vault access. By default it requires a git repo iff `output.auto_commit`
is true — override with the flag.

### `pilot`

```bash
grimore pilot init pilot-data/study.yaml --participants 5 --study-id pilot-2026-a
grimore pilot check pilot-data/study.yaml
grimore pilot observe pilot-data/study.yaml P01 configuration \
  --outcome completed --assistance none
grimore pilot restore-backup pilot-data/study.yaml
```

`init` creates a non-overwriting local intake worksheet for the two-week pilot:
pseudonymous identifiers, consent, and exactly three real tasks with agreed
success criteria and the participant's usual method. `check` rejects incomplete
intake, changed decision thresholds, or fields that violate the no-identifiers,
no-document-content, no-questions/answers policy. `observe` records configuration,
first answer, source checking, and document review in order while storing only
the outcome, time, and assistance level. Every update leaves a private copy that
`restore-backup` can swap back. It sends no telemetry and does not open the
vault.

### `daemon`

```bash
grimore daemon run         # foreground, Ctrl-C to stop
grimore daemon start       # background, PID + log under platform cache dir
grimore daemon stop
grimore daemon status      # shows up/down badge
```

The daemon uses `watchdog` to observe vault changes; a 45-second debounce
batches saves so a rapid editor flurry doesn't fire the LLM five times. It
also runs `[maintenance]` on the configured cadence.

The PID/log paths are picked via `platformdirs`, so foreground and
background invocations always agree on where state lives.

### `maintenance run`

```bash
grimore maintenance run [--skip-vacuum] [--skip-purge] [--skip-checkpoint]
```

Runs the housekeeping pipeline once, immediately. Reports how many tags
were purged, how many WAL frames were checkpointed, and how many bytes
VACUUM reclaimed. Each `--skip-*` flag turns the matching step off for
this one run only (config defaults are restored next time).

### `migrate-embeddings`

```bash
grimore migrate-embeddings <new-model> [--status] [--abort] [--write-config/--no-write-config]
```

Hot-swap the embedding model without taking the vault offline. The
command builds a shadow `embeddings_migration` table, re-embeds every
chunk against the new model, then atomically replaces the live table
in a single transaction. While the migration runs, search keeps
serving from the old vectors.

- `--status` prints the resume point of an in-flight migration.
- `--abort` clears the shadow table; the live vectors are untouched.
- `--write-config` (default) rewrites `[cognition].model_embeddings_local`
  on success so the next process picks up the new model.

Resumable: re-running the command with the same target picks up at
the row the worker last finished. A preflight refuses to start if
disk free space is less than 2 × current embeddings size.

Restart any running daemon or shell afterwards. The swap rewrites
`model_embeddings_local`, which a live process does not re-read, and its
in-memory scoring matrix is keyed on a signature the swap deliberately
leaves unchanged.

The final swap re-inserts every row under its original `id`, so the row
count and the max id come out identical even though every vector
changed. The on-disk matrix cache (`vec_matrix_cache`) cannot see that
through its seal, so the swap deletes it outright. If you ever rewrite
vectors outside this command — editing the database by hand — delete the
`*.vecmat.npy` and `*.vecmat.sig` files next to the database yourself, or
searches will keep scoring against the old vectors.

### `category`

```bash
grimore category list
grimore category add <path>
grimore category rm  <path> [-f|--force]
grimore category notes <path> [--flat]
```

Maintains the hierarchical category tree in `taxonomy.yml`.

- `add` accepts a slash-separated path — missing ancestors are created.
- `rm` refuses to delete a category that still has assigned notes unless
  you pass `--force`. With `--force`, the category vanishes from the tree
  but the notes keep their (now dangling) `category:` field until the next
  scan rewrites it.
- `notes --flat` lists only the notes directly under the path; without it,
  descendants are included.

### `chronicler`

```bash
grimore chronicler list [--decay|--no-decay]
grimore chronicler check <path>
grimore chronicler verify <path>
```

Temporal staleness tracking — flags notes that are past their freshness
window (defined per category prefix in `[chronicler.windows]`).

- `list` shows everything past its window. `--decay` runs the cached LLM
  decay verdict on each row.
- `check <path>` runs the decay LLM against a single note now (slower, but
  current).
- `verify <path>` resets the freshness clock — useful when you've re-read
  a note and confirmed it's still accurate.

Indexing or tagging does not start that clock. Until the first human
verification, the date is shown as unknown and `list` does not declare the note
current or overdue. Publication, modification, indexing, and verification are
stored separately with provenance.

### `mirror`

```bash
grimore mirror                                 # list open contradictions
grimore mirror scan [-k N] [--full]            # extract + check
grimore mirror show <id>                       # render one in detail
grimore mirror dismiss <id>                    # mark as not-a-contradiction
grimore mirror resolve <id>                    # mark as resolved
```

The **Black Mirror** extracts atomic claims from each note, finds claim
pairs across notes, and asks the LLM whether they contradict each other.
The default `--top-k 5` looks at each claim's five nearest neighbours;
`--full` re-extracts every note from scratch (slow — cold rebuild).

### `distill`

```bash
grimore distill --tag <name>      [-p N] [--dry-run]
grimore distill --category <path> [-p N] [--dry-run]
```

Synthesises every note carrying the given tag (or filed under the given
category, recursively) into a single reference note under `_synthesis/`.
The output gets `grimore_generated: true` in its frontmatter so later
`distill` runs don't re-include themselves. The file is also marked
`synthesis_review: pending` and retains a `coverage` report describing included
notes/passages, effective limits, and citation consistency.

- `-p, --passages` — top-K passages per source note (default 3).
- `--dry-run` — build the synthesis but skip the file write.

> **Note:** Unlike `scan`/`connect`/`prune`, the CLI's `distill` writes by
> default. The shell's `/distill` mirrors that, but adds an interactive
> "y/N" approval before any write (see §7).

The browser UI also offers a preview-only **Topic synthesis** workflow. It
shows the draft, each exact source passage, and incomplete-coverage warnings
without writing a file.

### `graph export`

```bash
grimore graph export <output> [-f json|dot|obsidian-canvas]
                              [--suggested/--no-suggested]
                              [--suggested-top N]
                              [--suggested-threshold X]
```

Crawls the vault's link graph and writes it in the chosen format.
Three edge kinds are produced:

| Kind | Source |
|---|---|
| `wikilink` | Explicit `[[Title]]` references in Markdown bodies. |
| `suggested` | Top-N cosine neighbours per note (mean-pooled chunk vectors). Filtered by `--suggested-threshold` (default 0.7). |
| `contradicts` | Open or resolved contradiction pairs from the **Black Mirror**, lifted to the note level. Dismissed pairs are excluded. |

Formats:

- **`json`** — `{version, nodes, edges}`. Stable schema, easy to feed
  into other tools.
- **`dot`** — Graphviz source. Render with `dot -Tsvg vault.dot -o vault.svg`.
- **`obsidian-canvas`** — drops the graph into a `.canvas` file that
  Obsidian opens directly, with nodes grouped by category on a grid.

The semantic-neighbour pass is the slow part — pass `--no-suggested`
for a quick survey based on wikilinks + contradictions alone.

### `mcp`

```bash
grimore mcp [--json/--no-json]
```

Spawns Grimore as a stdio Model Context Protocol server so any
MCP-aware client (Claude Desktop, Cursor, Zed, …) can call into the
vault as tools. Read-only by design: `grimore_ask`, `grimore_search`,
`grimore_get_note`, `grimore_connect`, `grimore_list_categories`.
Write operations stay on the CLI so a remote client can never trigger
a destructive op by accident.

See [`docs/mcp-setup.md`](mcp-setup.md) for copy-pasteable client
configs and the working-directory caveat.

### `serve`

```bash
grimore serve [-H HOST] [-P PORT] [--allow-lan] [--api-token TOKEN]
              [--strict-token] [--cors-origin ORIGIN]
```

Boots a read-first HTTP API with token-protected, scoped writes and a
minimal vanilla-JS browser UI on
`http://127.0.0.1:8000`. Routes:

Unlike `scan` and `ask`, `serve` stays up in recovery mode when preflight finds
a missing folder, model, or model service. The setup panel remains available to
explain and correct the problem; questions and indexing still fail closed until
their own prerequisites pass.

| Method · Path | Description |
|---|---|
| `GET /api/health` | Version + preflight summary. |
| `GET /api/setup` | Read-only first-run validation: active folder, available chat/embedding models, scan effects, and remediation checks. |
| `POST /api/setup/apply` | Token-protected, explicitly confirmed update of only the vault path and selected chat/embedding models. |
| `GET /api/indexing` | Read-only live CLI/watcher progress, per-file outcomes, counters, and recovery actions. |
| `POST /api/indexing/start` | Token-protected start of one `preview` or confirmed `apply` scan against the already loaded vault. |
| `GET /api/changes` | Bounded history of document files created or updated by applied operations, including restore availability. |
| `POST /api/changes/{change_id}/restore` | Token-protected, confirmed restore of pre-change copies; refuses later edits and requires reindexing afterwards. |
| `POST /api/syntheses/preview` | Read-only synthesis draft by tag or category. Returns the body, inspectable sources, coverage, and warnings; it never writes the proposed file. |
| `GET /api/review-inbox` | Read-only review candidates combining open contradictions, exact/near duplicates, and documents whose review window has elapsed, including inspectable passages and explicit analysis coverage. |
| `POST /api/review-inbox/{candidate_id}/decision` | Token-protected `confirm`, `dismiss`, or bounded `postpone` decision. It updates review state and its audit log, never the source document. |
| `POST /api/notes/{note_id}/classification` | Token-protected category and tag correction. It updates the index, preserves the human choice across later scans, and does not immediately rewrite the source document. |
| `GET /api/filter-options` | Indexed category/tag choices and configured document formats for the web scope controls. |
| `POST /api/ask` | `{question, top_k?, stream?, history?, category?, tags?, formats?}`. Returns `answer_status`, `model_execution`, `sources`, and `source_details` with passage, locator, version state, and indexed PDF extraction coverage; SSE streaming when `stream: true`. |
| `POST /api/search` | `{query, top_k?, history?, category?, tags?, formats?}` → history-aware hybrid hits with snippets. The filter keys narrow which notes are searched; a malformed one is a 400 rather than a silently unfiltered search. |
| `GET /api/notes/{id}` | Note metadata + on-disk body, page/section offsets, and a provenance-bearing publication/modification/indexing/verification timeline. |
| `GET /api/categories` | Vault-wide counts. |
| `GET /` | The web UI. |

`category`, `tags`, and `formats` have identical narrowing semantics for
`/api/ask` and `/api/search`, including streamed answers. Multiple tags are an
AND; multiple formats are an OR; category includes descendants. A requested
scope with no matching notes stays empty and is never widened to the vault.
Responses expose this as `retrieval_scope.status = "no_matches"` and skip
embedding, retrieval, and model generation entirely.

The web UI keeps the latest three completed turns in tab memory and sends them
to both routes so follow-up answers and related passages resolve the same
references. **New conversation** clears this in-memory context and current
results without changing the active filters or anything on disk.

Clicking a citation opens the exact indexed passage, its page/section locator,
and its current/modified/missing verification state. Current documents show the
passage highlighted in context and expose page/section navigation; other states
retain the indexed evidence with an explicit warning.

The language selector in the header switches the complete interface between
English and Spanish and remembers the choice in that browser. Interactive
catalogue entries, related passages, marginal notes, citations, and cited-source
links are keyboard reachable and activate with **Enter** or **Space**.
**Ctrl/Cmd + Enter** submits a question. Source drawers keep keyboard focus inside while
open, close with **Escape**, and return focus to the control that opened them.
Validation, network, search, and answer failures appear next to the question as
an announced, focusable error instead of failing silently.

Security gates baked into the CLI (not just docs):

- Bind to loopback by default. Setting `--host 0.0.0.0` (or any
  non-loopback address) requires both `--allow-lan` and `--api-token`.
- `--api-token` (also read from `GRIMORE_API_TOKEN` — prefer the env
  var; a token typed on the command line is visible to other local users
  via `ps`) is checked on **every** `/api/*` request from a non-loopback
  client, GET included. The comparison is constant-time, and repeated
  failures from one address are throttled (HTTP 429) to bound online
  brute force.
- Loopback clients skip the token for read operations so the local browser UI
  works without threading credentials into every fetch. Scoped write routes
  always require it, including from loopback; the UI keeps an entered token in
  tab memory only. On Android/Termux the read exemption is weaker than it
  looks — *any app on the device* can reach
  localhost ports — so pass `--strict-token` there to require the token
  from loopback clients too. In strict mode, enter the token in the UI or
  drive the API with explicit `Authorization: Bearer` headers.
- CORS is off by default. `--cors-origin <origin>` adds exactly one
  origin (no wildcards).

The `serve` extra ships only `starlette` + `uvicorn` so the install
stays Termux-safe (no pydantic-core wheel needed on ARM).

---

## 7. The interactive shell — `grimore shell`

The shell is the recommended day-to-day interface. It keeps a warm
`Session`, so consecutive `ask`s reuse the embedder and the LLM router
without paying cold-start costs.

Open it:

```bash
grimore shell
```

You land on a banner and a `❯ ` prompt. Type a question and press Enter —
no `/ask` prefix needed:

```text
❯ what threads through my notes on nihilism?
…streams the Oracle's answer in place…
[[camus-revolt]] · [[nietzsche-gay-science]] · [[cioran-bitter-cradle]]
```

### Composing input

- **Plain `Enter`** submits.
- **`Esc` then `Enter`** *or* **`Alt+Enter`** inserts a newline (so you can
  ask multi-paragraph questions or paste a block).
- Lines ending in a trailing `\` continue onto the next line and are
  joined into a single logical input before dispatch.
- **`Ctrl+C`** cancels the current input *or* the in-flight question
  without killing the loop.
- **`Ctrl+D`** (EOF) exits the shell cleanly.
- **`Ctrl+R`** (Emacs) opens reverse-history search.

### Slash commands

Every CLI verb has a slash twin, plus a handful of shell-only helpers.
Slash commands tab-complete from a popup as soon as you type `/`.

| Slash | What it does |
| :--- | :--- |
| `/ask` | Explicit ask — usually not needed (just type the question). |
| `/scan`, `/connect`, `/prune` | Mirror the CLI verbs, with approval prompts. |
| `/status`, `/tags`, `/preflight` | Read-only inspection. |
| `/category list \| add \| rm \| notes` | Same as the CLI. |
| `/chronicler list \| check \| verify` | Same as the CLI. |
| `/mirror`, `/mirror scan/show/dismiss/resolve` | Same as the CLI. |
| `/distill` | Same as the CLI, plus an approval prompt on writes. |
| `/again` | Re-ask the previous question with the same flags. |
| `/why` | Re-print the sources cited by the last answer. |
| `/pin @note […]` | Pin notes to every future ask (`/pin` alone lists pins). |
| `/unpin [@note]` | Remove one pin (or all, called bare). |
| `/save [path] [-f]` | Export the session transcript as a vault note. |
| `/history [N]` | Show the last N questions (default 10). |
| `/forget` | Drop conversation memory (turns + last_*). Pins stay. |
| `/thread save\|resume\|list` | Persist / reload conversations across shells. |
| `/resume <name>` | Shortcut for `/thread resume <name>`. |
| `/threads` | Shortcut for `/thread list`. |
| `/models [chat\|embed [name\|idx]]` | List backend models & switch live. |
| `/refresh` | Drop cached services + the @-mention index. |
| `/clear` | Clear the screen. |
| `/help [cmd]` | List commands, or detail one. |
| `/exit`, `/quit` | Leave. |

A mistype like `/scna` triggers a `Did you mean: /scan?` suggestion via
`difflib`.

### `@`-mentions

A token beginning with `@` is resolved against the vault index and the
matching note's full body is attached to the next ask as priority context:

```text
❯ @camus-revolt how does this connect to absurdism?
```

Resolution order:

1. exact path under the vault root (with or without `.md`),
2. exact title match (case-insensitive),
3. `rapidfuzz` best match above the configured threshold.

Every resolution is re-validated through `SecurityGuard.resolve_within_vault`,
so an attempt like `@../escape` is rejected and the literal `@token` stays
in the message text. Tokens that don't resolve trigger a muted "no note
matched" line and are left as plain text in the question.

Attachments are capped at 32,000 characters per note (the embedder's
`EMBED_MAX_CHARS`).

The completer offers fuzzy completion for `@` tokens; the meta-column on
the right shows the match score so you can dial `[shell] fuzzy_threshold`
to taste.

### Pinning notes

`@`-mentions are one-shot. To attach a note to *every* future question in
the session, pin it:

```text
❯ /pin @nietzsche-gay-science
Pinned: [[nietzsche-gay-science]]

❯ /pin                            # list current pins
❯ /unpin @nietzsche-gay-science   # remove one
❯ /unpin                          # drop all
```

The toolbar's `pins: N` segment updates immediately.

### Approval prompts

Any command that writes to the vault prompts before running:

```text
❯ /scan --no-dry-run
scan --no-dry-run will write frontmatter to every changed note.
Continue? [y/N] _
```

Pass `--yes` to bypass — useful for scripting:

```text
❯ /scan --no-dry-run --yes
```

Commands that prompt by default:

- `/scan --no-dry-run`
- `/connect --no-dry-run`
- `/prune --no-dry-run`
- `/category rm`
- `/distill` (when not `--dry-run`)

### Saving transcripts

```text
❯ /save                                 # default path: _transcripts/<ts>.md
❯ /save reflections/oracle-2026-05-20.md
❯ /save reflections/oracle-2026-05-20.md --force   # overwrite an existing file
```

The transcript contains one `Q1.` `Q2.` … heading per question plus the
full body of the most recent answer (with its sources). The path is
re-validated through `SecurityGuard.resolve_within_vault`, so paths that
escape the vault are refused. If the target file already exists, `/save`
refuses to clobber it unless you pass `-f` / `--force`.

### Conversation persistence — `/thread`, `/resume`, `/threads`

`/save` exports a one-shot markdown transcript into the vault. To
persist a *resumable* conversation thread instead, use the `/thread`
namespace. Threads survive shell restarts so a long research session
can be picked up later.

```text
❯ /thread save                                # auto-slug from the first question
❯ /thread save research-on-stoicism           # explicit slug
❯ /thread resume research-on-stoicism         # load it back
❯ /thread list                                # show every saved thread
❯ /threads                                    # shortcut for /thread list
❯ /resume research-on-stoicism                # shortcut for /thread resume …
```

What's stored:

- One JSONL file per thread under the configured `shell.threads_dir`
  (default `~/.grimore/threads/`).
- Each line is one turn: `{ts, q, a, sources}`.
- Atomic writes — the file is written to `<slug>.jsonl.tmp` then
  renamed, so a crash mid-write can't leave a corrupted thread.

Resuming pre-fills `last_question` and `last_answer` from the final
turn so `/again` and `/why` work immediately. The rolling
conversation memory (last 3 turns, see below) is restored from the
file, so follow-ups like "expand on the last point" resolve cleanly.

The slug for a no-arg `/thread save` is derived from the first six
word-runs of the first question; non-ASCII characters drop to ASCII
and punctuation is stripped so the filename stays portable.

### Conversation memory & `/forget`

Inside one shell session, Grimore keeps a rolling memory of the last
three turns (`{q, a, sources}` each). It feeds two places:

- **Query rewrite for retrieval.** Pronouns and references resolve
  against earlier turns ("expand on that" finds the same notes).
- **Answer coherence.** A short "Recent conversation" block precedes
  the retrieved context, so the model stays on topic across turns.

The one-shot CLI's `grimore ask` never populates this memory — its
behaviour is byte-identical to v2.0. Inside the shell, `/forget`
drops the memory plus `last_question` / `last_answer` / the question
log without touching pins or the on-disk shell history file:

```text
❯ /forget
Conversation forgotten — starting fresh.
```

`/refresh` (which rebuilds caches after a scan from another terminal)
also clears the conversation memory implicitly.

### Switching models live

```text
❯ /models                       # list installed Ollama models + current pick
❯ /models chat ministral-3:14b  # switch the chat model (live + persisted)
❯ /models embed embeddinggemma  # switch the embedding model
```

Model swaps persist back into `[cognition]` of `grimore.toml`. The chat
swap is instant; an embedding swap drops the cached embedder so the next
query rebuilds it under the new model.

You can also pass an index instead of a name:

```text
❯ /models chat 2
```

### Bottom toolbar

The persistent footer shows live session state:

```text
vault: Library  •  chat: qwen2.5:3b  •  embed: nomic-embed-text  •  dry-run  •  pins: 2
```

It re-renders every keystroke — `/models` and `/pin` are reflected
immediately.

### Vi-mode

Set `[shell] vi_mode = true` in `grimore.toml` to enable prompt_toolkit's
vi-style modal editing. The prompt glyph shifts from `❯ ` to `∙ ` when
you're in normal mode.

---

## 8. Taxonomy: `taxonomy.yml`

Drop a `taxonomy.yml` at the root of your vault to pin a controlled
vocabulary and a category tree:

```yaml
vocabulary:
  - philosophy
  - classical-occultism
  - nihilism

categories:
  History:
    - Ancient
    - Modern
  Science:
    Physics:
      - Quantum
    - Biology
```

- **Tag normalisation** — `"Classical Occultism"` → `classical-occultism`.
  Known tags are rewritten to their canonical form; unknown tags pass
  through (the tagger can introduce new ones, but you can also pre-seed
  the vocabulary to bias it).
- **Categories** are mutually exclusive: every note ends up filed under
  exactly one canonical hierarchical path.
- **Resolution is accent- and case-insensitive**: `"física"` and
  `"Fisica"` both resolve to `Science/Física` once that path exists.
- A missing or malformed `taxonomy.yml` falls back to defaults — ingest
  never blocks.

---

## 9. Frontmatter conventions

Grimore reads (and selectively writes) the following YAML frontmatter
fields. Anything you add manually is preserved on round-trip.

```yaml
---
title: "Camus and Revolt"
tags: [philosophy, nihilism, absurdism]
summary: |
  Short paragraph rewritten on every scan.
category: Philosophy/Existentialism
last_tagged: "2026-05-20T10:14:22Z"
privacy: never_process     # optional — excludes from cognition entirely
grimore_generated: true    # written by `distill` outputs; protects them from re-distillation
---
```

- `last_tagged` is a UTC ISO timestamp for automatic processing; it is not a
  publication, modification, or verification date. **Chronicler** starts its
  clock only after `chronicler verify`.
- `privacy: never_process` is the only field that's checked *before* any
  LLM call, so it really does keep the note off the wire.
- For **non-Markdown documents** (PDF, EPUB, DOCX, …) the same fields
  live in the sidecar `.md` under `<vault>/<sidecar_dir>/` instead of
  the source file. The original binary is never touched. To set
  `privacy: never_process` for a PDF, drop the frontmatter into its
  sidecar — Grimore preserves manual edits across re-scans.

---

## 10. Privacy & safety

**Local by construction.** With `cognition.allow_remote = false` (the
default), every LLM call is rejected unless the endpoint resolves to a
loopback address — and the connection is then pinned to that validated IP
(the original hostname rides along in the `Host` header), so a name that
passes the check can't be rebound to a different address before the request
lands. Flip the flag only if you're knowingly routing to a trusted box over
`https`.

**Per-note opt-out.** `privacy: never_process` excludes a note from
cognition entirely (see §9).

**PII detection.** Before any LLM call, the content is scanned for API
keys, emails, IPs, and SSH keys; matches are flagged at WARNING in the
structured log (the call still proceeds — Grimore won't silently drop your
work, but you'll know).

**Prompt-injection hardening.** Role markers (`### System:` and similar)
and chat-template tokens are neutralised before reaching the LLM — applied
both to retrieved note content and to any conversation history a client
passes in (the HTTP API's `history` field), so neither can smuggle
instructions past the model.

**Hardened document parsing.** EPUB/DOCX/ODT files are XML under the hood;
Grimore parses those members with entity-expansion and external-entity
defences (a `defusedxml`-backed parser, with a raw-bytes `DOCTYPE`/`ENTITY`
pre-reject as a fallback). A malicious "billion-laughs" document dropped into
a watched vault is refused, not allowed to exhaust memory.

**Git Guard.** Every mutation is preceded by an auto-commit. `git reflog`
is your undo.

**Daily backups.** The daemon snapshots SQLite and keeps the last five
under `backups/` with `chmod 0700`/`0600`.

> `backups/` are **raw, unencrypted SQLite copies** that include the first
> 500 characters of every embedded chunk. If your vault contains secrets,
> store it on an encrypted FS (`gocryptfs`, `age`, LUKS). Grimore
> deliberately does not encrypt at rest — full-disk encryption is the
> right boundary for a single-user, local-first tool.

**Path containment.** Every file Grimore touches (notes, transcripts,
`@`-mention attachments) is re-resolved through
`SecurityGuard.resolve_within_vault`. A token like `@../escape` cannot
exfiltrate a file outside the vault, even via symlink.

---

## 11. Integrations — MCP, HTTP API, OpenAI-compatible backends

Three surfaces let Grimore be used outside the terminal.

### MCP server

`grimore mcp` exposes the vault as tools to any Model Context Protocol
client (Claude Desktop, Cursor, Zed). It's a stdio server — your
client spawns `grimore mcp` and talks JSON-RPC on its stdin/stdout.

The MCP server is **read-only**: `grimore_ask`, `grimore_search`,
`grimore_get_note`, `grimore_connect`, `grimore_list_categories`.
Scans and migrations stay on the CLI.

Tool results cross into the MCP client: `grimore_ask` includes the complete
indexed passages used as context, while `grimore_get_note` returns a selected
note's complete current body. Search returns only 200-character previews;
connect and category listing use stored data without a model call. The
per-tool data-boundary table in [`docs/mcp-setup.md`](mcp-setup.md) also lists
what Grimore sends to its chat and embedding services.

Copy-pasteable client configs and the working-directory caveat (the
server reads `grimore.toml` from `cwd`, which an MCP client launches
from elsewhere) are in [`docs/mcp-setup.md`](mcp-setup.md).

### HTTP API + web UI

`grimore serve` boots a Starlette ASGI server on `127.0.0.1:8000` with
a minimal vanilla-JS UI. Loopback-only by default; non-loopback binds
require both `--allow-lan` and `--api-token`.

```bash
# Loopback only — open in your browser
grimore serve

# Expose on the LAN with a bearer token. The env var keeps the token
# out of `ps` output — `serve` warns if it sees one in the arguments.
GRIMORE_API_TOKEN="$(openssl rand -hex 32)" \
  grimore serve --host 0.0.0.0 --port 8000 --allow-lan
```

Streaming answers use Server-Sent Events on `POST /api/ask` when the
body has `stream: true`. CORS is off by default; pass
`--cors-origin <origin>` to enable exactly one origin.

The bundled UI has no remote font or script dependency. Its health indicator
shows model execution as `local`, `mixed`, or `remote`; `grimore status`,
`GET /api/health`, and answer payloads expose the same split between chat and
embeddings. Reading this mode does not resolve DNS or open a connection.

The **Setup** button opens a first-run assistant. It validates the
folder already loaded by the server, lists models reported by the chat and
embedding services, explains preview-versus-applied scan effects, and produces
TOML values to copy. When `serve` has an API token, the same panel can atomically
persist only those three setup fields after bearer authentication. The indexing
ledger can start a preview or a separately confirmed applied scan, always for
the vault fixed when the server started and never concurrently. Saving changed
configuration requires a restart before indexing.

When a token is set it gates **every** `/api/*` route — GET included, not
just the LLM POSTs — for any non-loopback caller; loopback read operations stay
open so the local browser UI works without a token. Scoped write routes always
require the bearer. The peer is read from the
connection itself, so a forged `X-Forwarded-For` can't bypass the check, the
token is compared in constant time, and repeated failures from one address
are throttled (HTTP 429) to bound online brute force. A `top_k` in the
request body is clamped to a sane ceiling (and a non-numeric value is
rejected with `400`) rather than amplifying retrieval work.

On Android/Termux, treat the loopback exemption with suspicion: Android
does not firewall localhost between apps, so *any app on the device* can
reach a listening `127.0.0.1` port. Pass `--strict-token` there to require
the bearer token from loopback clients too; enter it in the UI or use explicit
`Authorization: Bearer` headers.

The `serve` extra is required: `pip install 'grimore[serve]'`. On
Linux/Windows that pulls FastAPI as the upgrade path; the shipped
implementation uses only Starlette + uvicorn so a Termux install
stays viable (pydantic-core has no prebuilt wheel for Termux/ARM).

### OpenAI-compatible LLM backends

Grimore can talk to any server that speaks the OpenAI
`POST /v1/chat/completions` shape — llama.cpp server, vLLM, LM Studio,
OpenRouter, OpenAI proper. Configure it in `[cognition]`:

```toml
[cognition]
llm_backend     = "openai"
llm_base_url    = "http://localhost:8080/v1"   # llama.cpp server's default
llm_api_key_env = "GRIMORE_LLM_API_KEY"        # env var holding the token
model_llm_local = "your-model-name"            # whatever the server reports
allow_remote    = false                        # leave false to keep loopback-only
```

Then in the shell:

```bash
export GRIMORE_LLM_API_KEY="sk-…"   # leave empty for unauthenticated servers
grimore preflight
grimore ask "warm-up question"
```

Notes:

- The same `SecurityGuard.validate_llm_host` loopback gate enforces
  `allow_remote = false` against your `llm_base_url`. To point at a
  remote host you must explicitly set `allow_remote = true` *and*
  `llm_base_url` must use `https://`.
- The bearer token is read **lazily** from the env var on every call,
  so a rotated key takes effect without restarting Grimore.
- JSON mode uses `response_format: {"type": "json_object"}`; servers
  that don't honour it fall back to the router's "extract first
  `{…}`" regex — same fallback path used in the Ollama branch.
- Embeddings still go through Ollama. The `llm_backend` switch only
  affects the chat-completion path.

---

## 12. Working with bigger models

Bigger models (e.g. `ministral-3:14b`) often need a longer warm-up window
before the first token arrives. Bump the relevant timeouts in
`grimore.toml`:

```toml
[cognition]
model_llm_local   = "ministral-3:14b"
request_timeout_s = 600
stream_timeout_s  = 900
```

**Sizing these instead of guessing.** Prompt eval, not generation, dominates
the cost, and it scales with input size. Measure your actual model-and-machine
pair once:

```bash
curl -s http://127.0.0.1:11434/api/generate -d '{
  "model": "YOUR_MODEL", "prompt": "...", "stream": false
}' | python3 -c 'import json,sys; d=json.load(sys.stdin); \
print({k: d[k] for k in ("total_duration","prompt_eval_count", \
"prompt_eval_duration","eval_count","eval_duration") if k in d})'
```

Divide `prompt_eval_count / prompt_eval_duration` for read tokens/s.
`stream_timeout_s` has to cover the **whole** prompt eval: with `stream: true`
Ollama emits no first token until it finishes, so a budget below that aborts
having received nothing — and the symptom is a "No answer" panel, not a
timeout error. Since the Oracle sends up to
`context_max_chars` of context, `stream_timeout_s` almost always has to be the
larger of the two.

If the number comes out absurd (minutes per note), the timeout is not the fix:
lower `context_max_chars` or point the tagger at a smaller model. A higher
timeout only makes you wait longer for the same result.

Some reasoning models (`qwen3.5:0.8b`, `deepseek-r1` family, etc.) emit a
"thinking" phase: Ollama streams chunks with an empty `response=""` and
the actual content lives in `thinking="…"` for up to a minute before the
first user-visible token. The shell shows a spinner during this phase and
will not look frozen.

`Ctrl+C` during the wait cancels cleanly and returns you to the prompt.

---

## 13. Troubleshooting

**`preflight` says Ollama is unreachable.**
Ollama isn't running, or `allow_remote = false` is rejecting your
hostname. Run `ollama serve` in another terminal and re-try.

**`preflight` says a model isn't pulled.**
`ollama pull qwen2.5:3b` (or whatever your config names). Then re-run
`grimore preflight`.

**`ask` returns "no sources" answers.**
The vault hasn't been embedded yet. Run `grimore scan --no-dry-run` first.
For freshly added notes, the daemon's 45-second debounce hasn't fired —
either wait or run `scan` again manually.

**`/save` reports a vault-traversal rejection.**
The path resolves outside the vault root. Use a path relative to the
vault (e.g. `_transcripts/foo.md`), not an absolute path.

**`@<title>` doesn't autocomplete.**
The fuzzy threshold may be too high. Lower `[shell] fuzzy_threshold` (the
default is 55; try 35–45). `/refresh` rebuilds the cached vault index in
case the title was added after the shell started.

**The shell looks frozen after I asked a question.**
The model is in its thinking phase. The spinner should be visible; if it
isn't, your terminal might be swallowing escape codes. Bigger models can
take 30–90 seconds before the first token.

**`scan` errors with "git not initialised".**
Either run `git init` inside the vault, or set
`output.auto_commit = false` in `grimore.toml` (you lose the safety net).

---

## 14. Glossary

- **Vault** — the root directory containing your Markdown notes.
- **Ingest** — the watchdog observer that detects changes.
- **Cognition** — the LLM-driven tag, category, summary, embedding pass.
- **Memory** — the SQLite database (WAL + FTS5 + vector columns).
- **Oracle** — the RAG layer; answers questions with citations.
- **Synthesis** — `connect`, `distill`, the suggested-connections block.
- **Chronicler** — temporal staleness tracker.
- **Black Mirror** — contradiction detector across notes.
- **RRF** — Reciprocal Rank Fusion, the BM25 + cosine fusion strategy.
- **Dry-run** — preview mode; no writes to disk.
- **Pin** — a note attached to every ask in the current shell session.
- **`@`-mention** — a note attached one-shot to the next ask.
- **Thread** — a JSONL transcript of a shell conversation stored
  under `shell.threads_dir`, resumable across sessions.
- **Profile** — a `[profiles.<name>]` block in `grimore.toml` that
  deep-merges over the defaults when activated via `--profile` or
  `GRIMORE_PROFILE`.
- **MCP** — Model Context Protocol; the stdio JSON-RPC contract by
  which Grimore plugs into Claude Desktop / Cursor / Zed.
- **Backend** — the chat-completion server Grimore talks to.
  `[cognition].llm_backend = "ollama" | "openai"` dispatches between
  Ollama's `/api/generate` and the OpenAI-compatible `/v1/chat/completions`.

---

Released under the MIT License.
