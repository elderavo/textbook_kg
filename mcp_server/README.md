# Textbook KG MCP server

A thin, **read-only** MCP server over the textbook knowledge graph. Its primary
interface exposes stored terms, canonical concepts, source explanations, and
the edges between them. Teaching behavior belongs in agents and learning
skills, not in database tools. See [RETRIEVAL_MODEL.md](RETRIEVAL_MODEL.md).

## What it serves

`db/master.db` is the conversational serving layer: canonical concepts, aliases
from every book, and a denormalized cache of source passages. Each per-book DB
still carries the source-faithful document tree (`pages`, `document_nodes`),
index terms, and term→passage/page links. All node ids are globally namespaced
by book (`tapl:term:subtyping-2`, `tapl:page:439`).

## Retrieval design

Search is **robust to phrasing** and does not require careful query wording:

- **Stopwords dropped, tokens OR-matched.** Natural questions ("how does
  quicksort partition work", "what is a red-black tree") no longer collapse to
  zero hits — content words are matched independently, not all-or-nothing.
- **bm25 full-text index.** A small in-memory FTS5 index is built lazily on the
  first search from the read-only book/master DBs (~1.5 s, cached for the
  process). It ranks by relevance, not by shortest-paragraph, and adds
  adjacent-token phrase boosts so "b tree" favours *B-tree*. It never writes to
  the source DBs, and if FTS5 is unavailable every search degrades to an
  escaped-LIKE fallback.
- **Lexical + semantic fusion.** `search_concepts` always runs *both* the bm25
  lexical tier and embedding similarity (nomic), fused by reciprocal-rank —
  rather than treating vectors as a backfill. Exact/prefix label matches are
  boosted and extraction-mangled labels (`QUICKSORT0`, `B C-tree`, stray page
  numbers) demoted.
- **Scope before rank.** A requested `book_id` constrains lexical, concept-vector,
  and paragraph-vector candidates before any limit is applied; another book
  cannot consume the scoped query's candidate budget.
- **Evidence-aware.** Explicit label/alias overlap and distinct grounded passages
  contribute to concept rank. Stored grounding roles survive the master
  projection, and repeated term projections of one source node collapse to one
  returned passage.
- **Safe + validated.** LIKE metacharacters in queries are escaped (a query of
  `%` matches nothing, not everything); an unknown `book_id` returns the list of
  valid ids instead of silently searching all/none. Every result carries a
  relevance `score` and, for concepts, `match` provenance (`lexical`/`semantic`/`both`).

## Tools

| tool | what |
|------|------|
| `search_concepts(query, limit?, book_id?)` | fused lexical (bm25) + semantic search over canonical concepts in `master.db`; returns concept ids, labels, glosses, aliases, book coverage, evidence counts, a `score`, and `match` provenance |
| `get_canonicals(canonical_ids)` | canonical records and derived metadata, without passage expansion |
| `list_books()` | every book + title + term count |
| `search_terms(query, book_id?, limit?)` | lower-level per-book index terms (bm25-ranked, with `score`) |
| `get_terms(term_ids)` | source-book term records by ID |
| `get_term_mappings(canonical_ids?, term_ids?)` | explicit cross-book canonical/source-term mappings |
| `search_explanations(query, mode?, book_id?, limit?)` | direct lexical or semantic search over source passages |
| `get_explanations(node_ids)` | source passages by node ID, including page and section provenance |
| `get_term_explanation_edges(term_ids)` | stored `indexed_explanation` grounding edges without destination expansion |
| `get_term_page_edges(term_ids)` | stored `indexed_page_ref` edges without treating them as explanations |
| `get_related_terms(term_id)` | `see`/`see_also` cross-refs + parent/child terms within one book |
| `search_paragraphs`, `get_term_explanations`, `get_term_pages` | compatibility projections retained for existing clients |
| `get_content`, `lookup` | deprecated convenience workflows retained for existing clients; selection and teaching policy should move to an agent or skill |
| `rank_citations(seed_paper_ids, direction?, restart_probability?, limit?, include_seeds?)` | Personalized PageRank over observed citations; ranks works relative to roots and reports discovered-frontier probability mass |

`book_id` values come exclusively from `book_extractors/BOOKS.txt`, the same
allowlist used by grounding and deduplication. Backups or retired DBs sitting in
`db/` are never served.

## Run

```sh
cd mcp_server
uv venv && uv pip install -e .          # first time
.venv/bin/python server.py              # serves streamable HTTP on :8100
```

Config (env / `.env`): `DB_DIR` (defaults to `../db`), `CORPUS_MANIFEST`
(defaults to `../book_extractors/BOOKS.txt`), `MCP_HOST`, `MCP_PORT`,
`EMBED_BASE_URL`/`LLM_BASE_URL` (default `http://127.0.0.1:11434/v1` for
local Ollama), `EMBED_MODEL` (stored-vector key, default `nomic`),
`EMBED_ENDPOINT_MODEL` (request model name, default `nomic-embed-text`), and
`SEARCH_SIM_FLOOR` (default `0.55`).

The corpus is one immutable serving generation. If the manifest, a served book
DB, `master.db`, or `embeddings.db` changes after startup, textbook tools fail
closed and request a restart instead of mixing cached indexes or vectors from
one generation with SQLite rows from another.

## Register with Claude Code

```sh
claude mcp add --transport http textbook-kg http://localhost:8100/mcp
```

(Use the box IP `http://10.0.132.100:8100/mcp` from another machine.)

## Agent use

Agents locate entities, traverse explicit mappings and grounding edges, fetch
the source passages, and then conduct the conversation. Multi-step learning
workflows belong in a skill so the learner can propose, question, be corrected,
and re-explain rather than receiving a preassembled teaching bundle.
