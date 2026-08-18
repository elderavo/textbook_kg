"""
Textbook KG MCP server — thin, read-only SQLite query layer.

Serves index terms and their linked explanations/pages across every extracted
textbook. The clean graph already lives in the per-book SQLite DBs produced by
the extractors + the LinkScript link pass (`graph_edges`, `term_mentions`,
`document_nodes`). No Neo4j, no graphiti.

Each book is one SQLite file under DB_DIR (db/<book>.db). All node ids are
globally namespaced by book (e.g. "tapl:term:subtyping-2", "tapl:page:439"),
so a term_id alone tells us which book DB to open.

Transport: streamable HTTP (MCP 1.x)
Config:    env vars (see .env.example)
"""

import json
import logging
import math
import os
import re
import sqlite3
import threading
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from mcp.server.fastmcp import FastMCP

from citation_rank import rank_citations as _rank_citations

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DB_DIR = Path(os.environ.get("DB_DIR", Path(__file__).resolve().parent.parent / "db"))
CORPUS_MANIFEST = Path(os.environ.get(
    "CORPUS_MANIFEST",
    Path(__file__).resolve().parent.parent / "book_extractors" / "BOOKS.txt",
))
HOST   = os.environ.get("MCP_HOST", "0.0.0.0")
PORT   = int(os.environ.get("MCP_PORT", "8100"))

# Semantic search: canonical_terms.embedding vectors were produced by the
# dedup cascade (nomic on the llama.cpp box); queries embed against the same
# endpoint. When it is unreachable, search_concepts degrades to substring-only.
EMBED_BASE_URL = os.environ.get("EMBED_BASE_URL",
                                os.environ.get("LLM_BASE_URL", "http://127.0.0.1:11434/v1"))
EMBED_MODEL    = os.environ.get("EMBED_MODEL", "nomic")
# The serving DB's model key can differ from the endpoint's request name. For
# example, existing vectors are stored as "nomic", while Ollama exposes the
# same embedding model as "nomic-embed-text".
EMBED_ENDPOINT_MODEL = os.environ.get("EMBED_ENDPOINT_MODEL", "nomic-embed-text")
EMBED_TIMEOUT  = float(os.environ.get("EMBED_TIMEOUT", "5"))
SIM_FLOOR      = float(os.environ.get("SEARCH_SIM_FLOOR", "0.55"))

# Node kinds worth surfacing as teaching passages. Figures and tables are
# excluded: we never extracted the actual figure/table images from the PDFs, so
# those nodes are caption/label fragments with no standalone teaching value.
# (NB: books whose PDF extraction split a caption from its "Figure N.N" header
# leave the fragment mistyped as 'paragraph' — that is an extractor-quality fix
# at the source, not something this allowlist can catch. See sedgewick4.)
PROSE_KINDS = ("paragraph", "rule_block", "exercise", "code_block",
               "footnote", "callout", "quote", "artifact")
_PROSE_KINDS_SQL = "(" + ",".join(f"'{k}'" for k in PROSE_KINDS) + ")"

mcp = FastMCP("textbook-kg", host=HOST, port=PORT)

# ── connection registry ─────────────────────────────────────────────────────

_conns: dict[str, sqlite3.Connection] = {}
_master_conn: sqlite3.Connection | None = None
_source_snapshot: dict[Path, tuple[int, int, int, int] | None] = {}


def _manifest_stems() -> list[str]:
    """Read the same explicit corpus allowlist used by grounding/dedup."""
    if not CORPUS_MANIFEST.exists():
        raise RuntimeError(f"corpus manifest not found: {CORPUS_MANIFEST}")
    stems: list[str] = []
    for line in CORPUS_MANIFEST.read_text(encoding="utf-8").splitlines():
        stem = line.split("#", 1)[0].strip()
        if stem:
            stems.append(stem)
    if len(stems) != len(set(stems)):
        raise RuntimeError(f"duplicate book id in corpus manifest: {CORPUS_MANIFEST}")
    return stems


def _file_signature(path: Path) -> tuple[int, int, int, int] | None:
    """Identity + content-generation signal for a served SQLite/source file."""
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _capture_source_snapshot(book_paths: list[Path]) -> None:
    global _source_snapshot
    db_paths = [DB_DIR / "master.db", DB_DIR / "embeddings.db", *book_paths]
    watched = [CORPUS_MANIFEST, *db_paths,
               *(Path(str(path) + "-wal") for path in db_paths)]
    _source_snapshot = {p: _file_signature(p) for p in watched}


def _generation_error() -> dict | None:
    """Fail closed if any served corpus file changed after startup.

    The retrieval indexes and vector matrices are intentionally process caches.
    Continuing after an atomic DB publish (or an in-place extractor rebuild)
    would mix generations. A restart is the explicit serving boundary.
    """
    if not _source_snapshot:
        return None
    changed = [str(p) for p, sig in _source_snapshot.items()
               if _file_signature(p) != sig]
    if not changed:
        return None
    return {
        "error": "corpus files changed after MCP startup; restart the service",
        "changed_files": changed,
    }


def _discover() -> None:
    """Open exactly the book DBs admitted by the corpus manifest."""
    stems = _manifest_stems()
    paths = [DB_DIR / f"{stem}.db" for stem in stems]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise RuntimeError("manifest book DB(s) missing: " + ", ".join(missing))

    for book_id, path in zip(stems, paths):
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        has_nodes = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='document_nodes'"
        ).fetchone()
        if not has_nodes:
            conn.close()
            raise RuntimeError(f"manifest entry is not a book DB (no document_nodes): {path}")
        identity = conn.execute("SELECT id FROM books LIMIT 1").fetchone()
        if identity is None or identity["id"] != book_id:
            actual = identity["id"] if identity is not None else None
            conn.close()
            raise RuntimeError(
                f"book identity mismatch for {path}: manifest={book_id!r}, db={actual!r}"
            )
        _conns[book_id] = conn
        log.info("opened book DB: %s (%s)", book_id, path)
    if not _conns:
        log.warning("no book DBs admitted by %s", CORPUS_MANIFEST)
    _capture_source_snapshot(paths)


def conns() -> dict[str, sqlite3.Connection]:
    if not _conns:
        _discover()
    return _conns


def master_conn() -> sqlite3.Connection | None:
    """Open the cross-book canonical concept DB, if present."""
    global _master_conn
    if not _conns:
        _discover()
    if _master_conn is not None:
        return _master_conn

    path = DB_DIR / "master.db"
    if not path.exists():
        log.warning("master DB not found: %s", path)
        return None

    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    _master_conn = conn
    log.info("opened master DB: %s", path)
    return _master_conn


_embeddings_conn: sqlite3.Connection | None = None


def embeddings_conn() -> sqlite3.Connection | None:
    """Open the node/query vector cache (embeddings.db) read-only, if present."""
    global _embeddings_conn
    if not _conns:
        _discover()
    if _embeddings_conn is not None:
        return _embeddings_conn
    path = DB_DIR / "embeddings.db"
    if not path.exists():
        log.warning("embeddings DB not found: %s", path)
        return None
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    _embeddings_conn = conn
    log.info("opened embeddings DB: %s", path)
    return _embeddings_conn


def _book_of(node_id: str) -> str:
    """Book id is the prefix before the first ':' in any namespaced node id."""
    return node_id.split(":", 1)[0]


def _conn_for(node_id: str) -> sqlite3.Connection | None:
    return conns().get(_book_of(node_id))


# Display label: `label` is occasionally empty in the index; fall back to the
# normalized form so a term always renders.
_LABEL = "COALESCE(NULLIF(t.label, ''), t.normalized_label)"


# ── query normalization + lexical helpers ────────────────────────────────────

# Articles, question words, and filler that must never be a hard match
# requirement. Without this, "what is a red-black tree" AND-matches on "what",
# "is", "a" and collapses to zero hits — the core clunkiness of the first pass.
_STOPWORDS = {
    "a", "an", "the", "of", "for", "to", "in", "on", "and", "or", "is", "are",
    "was", "were", "be", "being", "been", "do", "does", "did", "how", "what",
    "why", "when", "where", "which", "who", "whom", "that", "this", "these",
    "those", "with", "without", "as", "by", "at", "from", "into", "about",
    "it", "its", "your", "we", "can", "could", "would", "should", "will",
    "if", "then", "than", "so", "such", "work", "works", "working", "explain",
    "describe", "tell", "me", "please", "vs", "versus", "between", "using",
}


def _content_tokens(query: str) -> list[str]:
    """Alnum tokens minus stopwords; falls back to all tokens so a query made
    entirely of stopwords ("how does it work") still has something to match.
    Single letters are kept — they carry meaning in CS terms (B-tree, k-NN,
    NP, big-O) — since the noisy ones ("a", "i") are already stopwords."""
    # Possessive apostrophes are separators to the generic tokenizer; remove the
    # suffix first so "Dijkstra's" does not inject a ubiquitous `s*` FTS term.
    query = re.sub(r"(?i)(?<=[a-z0-9])['’]s\b", "", query)
    toks = re.findall(r"[a-z0-9]+", query.lower())
    kept = [t for t in toks if t not in _STOPWORDS]
    return kept or toks


def _label_match_features(
    query_tokens: list[str], label: str, aliases: list[str],
) -> tuple[int, float]:
    """Best explicit-label overlap, kept separate from gloss/vector evidence.

    Single-letter author initials absent from the query are ignored (Euler, L.),
    while meaningful single-letter terms present in the query remain (B-tree).
    """
    qset = set(query_tokens)
    best_overlap, best_coverage = 0, 0.0
    for candidate in [label, *aliases]:
        toks = _content_tokens(candidate)
        toks = [t for t in toks if len(t) > 1 or t in qset]
        if not toks:
            continue
        unique = set(toks)
        overlap = len(unique & qset)
        coverage = overlap / len(unique)
        if (overlap, coverage) > (best_overlap, best_coverage):
            best_overlap, best_coverage = overlap, coverage
    return best_overlap, best_coverage


def _like_escape(s: str) -> str:
    r"""Escape LIKE metacharacters so a user query containing '%' or '_' can't
    silently match everything. Pair with ESCAPE '\' in the SQL."""
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _label_penalty(label: str | None) -> float:
    """Demote (never drop) labels mangled by the extraction/canonicalization
    pass so a clean concept outranks its garbled twin — e.g. "quicksort" over
    "QUICKSORT0", "B-tree" over "B C-tree", "Dynamic programming" over "Dynamic
    programming 671 Entropy"."""
    if not label:
        return 1.0
    s = label.strip()
    words = s.split()
    p = 0.0
    if s[:1] in ",.;:—-–":                       # leading punctuation
        p += 0.5
    p += 0.25 * s.count("—")                      # concatenated subentry chain
    if re.match(r"^[,\s]*\d", s):                 # starts with a stray page number
        p += 0.5
    if re.search(r"\s\d{2,}\s", f" {s} "):        # page number wedged mid-label
        p += 0.5
    if re.search(r"[A-Za-z]\d\b", s):             # digit glued to a word: QUICKSORT0
        p += 0.3
    if len(words) > 1 and any(len(w) == 1 and w.isalpha() for w in words):
        p += 0.4                                  # OCR-split lone letter: "B C-tree"
    if len(s) > 60:                               # runaway concatenation
        p += 0.3
    return p


def _resolve_book(book_id: str | None):
    """Map an optional book_id to the connections to search. Returns
    (targets, error). An unknown id yields an error payload that lists the
    valid ids instead of silently searching everything or nothing."""
    all_conns = conns()
    changed = _generation_error()
    if changed:
        return None, changed
    if book_id is None:
        return all_conns, None
    if book_id in all_conns:
        return {book_id: all_conns[book_id]}, None
    return None, {"error": f"unknown book_id {book_id!r}",
                  "available_books": sorted(all_conns)}


def _as_list(value: Any) -> list[str]:
    """Accept either a single string or an iterable of strings from MCP clients."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    try:
        return [str(v) for v in value if v is not None]
    except TypeError:
        return [str(value)]


def _json_object(value: str | None) -> dict:
    """Decode source metadata without making malformed optional JSON fatal."""
    if not value:
        return {}
    try:
        decoded = json.loads(value)
    except (TypeError, ValueError):
        return {"raw": value, "decode_error": True}
    return decoded if isinstance(decoded, dict) else {"value": decoded}


def _classify_context(row: sqlite3.Row) -> str:
    """Coarse teaching role for a passage. Retrieval hint, not synthesis."""
    stored = row.get("role") if isinstance(row, dict) else (
        row["role"] if "role" in row.keys() else None
    )
    if stored:
        return {
            "exposition": "explanation",
            "definition": "definition",
            "motivation": "motivation",
            "example": "example",
            "proof": "proof",
            "algorithm": "algorithm",
            "exercise": "exercise",
            "historical": "historical",
            "other": "other",
        }.get(stored, stored)
    text = (row["text"] or "").lower()
    section = (row["section_title"] or "").lower()
    kind = (row["kind"] or "").lower()

    if kind == "exercise" or "exercise" in section:
        return "exercise"
    if kind in {"code_block", "figure", "table", "callout"} or "example" in text[:160]:
        return "example"
    if any(w in section for w in ("proof", "theorem", "lemma")) or text.startswith("proof"):
        return "proof"
    if any(w in section for w in ("motivation", "overview", "introduction")):
        return "motivation"
    if any(w in section for w in ("summary", "notes", "bibliographic")):
        return "follow_on"
    if "definition" in text[:180] or " is called " in text[:260] or " is a " in text[:180]:
        return "definition"
    return "explanation"


# Teaching priority when picking which passages to surface first: lead with the
# definition, then general explanation and motivation, then illustrations.
_ROLE_PRIORITY = {
    "definition": 0, "algorithm": 1, "explanation": 2, "motivation": 3,
    "example": 4, "proof": 5, "historical": 6, "follow_on": 7,
    "other": 8, "exercise": 9,
}


# ── semantic layer ───────────────────────────────────────────────────────────

_emb_cache: tuple[list[str], np.ndarray] | None = None


def _emb_matrix() -> tuple[list[str], np.ndarray]:
    """Concept ids + row-normalized embedding matrix, loaded once from the vector
    sidecar. Canonical vectors are float32 BLOBs in embeddings.db
    (canonical_embeddings), mirroring node_embeddings — master.db holds only
    identity now, not the vectors."""
    global _emb_cache
    if _emb_cache is not None:
        return _emb_cache
    e = embeddings_conn()
    ids: list[str] = []
    rows: list[np.ndarray] = []
    if e is not None:
        for r in e.execute(
            "SELECT canonical_id, vector FROM canonical_embeddings WHERE model = ?",
            (EMBED_MODEL,),
        ):
            v = np.frombuffer(r["vector"], dtype=np.float32)
            if v.size:
                ids.append(r["canonical_id"])
                rows.append(v)
    if rows:
        mat = np.vstack(rows).astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat /= norms
        dim = mat.shape[1]
    else:
        mat = np.zeros((0, 0), dtype=np.float32)
        dim = 0
    _emb_cache = (ids, mat)
    log.info("loaded %d concept embeddings (dim %d)", len(ids), dim)
    return _emb_cache


_query_emb_cache: dict[tuple[str, str], np.ndarray | None] = {}


def _embed_query(text: str, prefix: str = "") -> np.ndarray | None:
    """Embed one query string; None (semantic search off) if the box is down.
    Cached per process so re-issuing the same query (or lookup() fanning out to
    search_concepts) doesn't re-hit the embed endpoint. `prefix` identifies the
    embedding space: paragraph documents use nomic's `search_document: ` space,
    so paragraph queries must use `search_query: `. Canonical term embeddings
    predate that sidecar and remain unprefixed."""
    key = (prefix, text)
    if key in _query_emb_cache:
        return _query_emb_cache[key]
    result = _embed_query_uncached(prefix + text)
    _query_emb_cache[key] = result
    return result


def _embed_query_uncached(text: str) -> np.ndarray | None:
    try:
        req = urllib.request.Request(
            EMBED_BASE_URL.rstrip("/") + "/embeddings",
            data=json.dumps({"model": EMBED_ENDPOINT_MODEL, "input": [text]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=EMBED_TIMEOUT) as resp:
            v = np.asarray(json.loads(resp.read())["data"][0]["embedding"], dtype=np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n else None
    except Exception as e:
        log.warning("embed endpoint unavailable (%s); substring search only", e)
        return None


def _rep_passage_texts(canonical_ids: list[str]) -> dict[str, dict]:
    """Fetch each canonical's representative passage on demand from the book DBs.

    master.db stores only the reference (rep_book_id, rep_node_id) — the passage
    text itself lives in its book DB, never copied. Returns
    {canonical_id: {"book_id", "node_id", "text", "passage_id"}} for those with a
    reference. Batched per book so this is a handful of queries, not one per id.
    """
    if not canonical_ids:
        return {}
    c = master_conn()
    if c is None:
        return {}
    ph = ",".join("?" * len(canonical_ids))
    refs = c.execute(
        f"SELECT id, rep_book_id, rep_node_id FROM canonical_terms "
        f"WHERE id IN ({ph}) AND rep_node_id IS NOT NULL",
        canonical_ids,
    ).fetchall()
    # group node ids per book so each book DB is hit once
    by_book: dict[str, list[str]] = {}
    ref_of: dict[str, tuple[str, str]] = {}
    for r in refs:
        by_book.setdefault(r["rep_book_id"], []).append(r["rep_node_id"])
        ref_of[r["id"]] = (r["rep_book_id"], r["rep_node_id"])
    text_of: dict[tuple[str, str], str] = {}
    for book_id, node_ids in by_book.items():
        bc = conns().get(book_id)
        if bc is None:
            continue
        nph = ",".join("?" * len(node_ids))
        for row in bc.execute(
            f"SELECT id, text FROM document_nodes WHERE id IN ({nph})", node_ids
        ):
            text_of[(book_id, row["id"])] = row["text"]
    out: dict[str, dict] = {}
    for cid, (book_id, node_id) in ref_of.items():
        text = text_of.get((book_id, node_id))
        if text is None:
            continue
        out[cid] = {"book_id": book_id, "node_id": node_id, "text": text,
                    "passage_id": f"{book_id}::{node_id}"}
    return out


def _enrich_concept(c: sqlite3.Connection, d: dict) -> dict:
    """Attach per-book alias and coverage summaries to a concept hit."""
    d["aliases"] = [dict(a) for a in c.execute(
        """
        SELECT book_id, original_label AS label, method, score
        FROM term_canonical_map
        WHERE canonical_id = ?
        ORDER BY book_id, score DESC, original_label
        LIMIT 12
        """,
        (d["concept_id"],),
    )]
    d["books"] = [dict(b) for b in c.execute(
        """
        SELECT book_id, count(*) AS n_terms
        FROM term_canonical_map
        WHERE canonical_id = ?
        GROUP BY book_id
        ORDER BY book_id
        """,
        (d["concept_id"],),
    )]
    return d


def _concept_counts(c: sqlite3.Connection, cid: str) -> dict:
    """Book / alias / passage evidence counts for one canonical concept."""
    row = c.execute(
        "SELECT (SELECT count(DISTINCT book_id) FROM term_canonical_map WHERE canonical_id=?) AS n_books,"
        "       (SELECT count(*)               FROM term_canonical_map WHERE canonical_id=?) AS n_aliases,"
        "       (SELECT count(DISTINCT book_id || char(31) || node_id) "
        "          FROM canonical_explanations WHERE canonical_id=?) AS n_passages",
        (cid, cid, cid),
    ).fetchone()
    return dict(row)


# ── lexical index (in-memory FTS5) ────────────────────────────────────────────
#
# Built lazily on first search from the read-only book/master connections and
# cached for the process (~50 MB body text + ~11 k concepts → small, fast,
# bm25-ranked). Never touches the source DBs. If the build fails (FTS5 missing,
# etc.) every search degrades to escaped-LIKE, so retrieval never hard-fails.

_CONTENT_KINDS = PROSE_KINDS

_fts: sqlite3.Connection | None = None
_fts_ready = False
_fts_lock = threading.Lock()


def _fts_conn() -> sqlite3.Connection | None:
    global _fts, _fts_ready
    if _fts_ready:
        return _fts
    with _fts_lock:
        if _fts_ready:
            return _fts
        _fts_ready = True  # attempt the (potentially failing) build exactly once
        try:
            f = sqlite3.connect(":memory:", check_same_thread=False)
            f.execute("CREATE VIRTUAL TABLE fts_nodes USING fts5("
                      "book_id UNINDEXED, node_id UNINDEXED, kind UNINDEXED, text)")
            f.execute("CREATE VIRTUAL TABLE fts_terms USING fts5("
                      "book_id UNINDEXED, term_id UNINDEXED, label)")
            f.execute("CREATE VIRTUAL TABLE fts_concepts USING fts5("
                      "concept_id UNINDEXED, label, aliases, gloss)")
            f.execute("CREATE TABLE concept_books("
                      "concept_id TEXT NOT NULL, book_id TEXT NOT NULL, "
                      "PRIMARY KEY(concept_id, book_id)) WITHOUT ROWID")

            ph = ",".join("?" * len(_CONTENT_KINDS))
            n_nodes = n_terms = n_concepts = 0
            for bid, c in conns().items():
                nrows = c.execute(
                    f"SELECT id, kind, text FROM document_nodes "
                    f"WHERE text IS NOT NULL AND kind IN ({ph})", _CONTENT_KINDS,
                ).fetchall()
                f.executemany(
                    "INSERT INTO fts_nodes(book_id,node_id,kind,text) VALUES (?,?,?,?)",
                    [(bid, r["id"], r["kind"], r["text"]) for r in nrows])
                n_nodes += len(nrows)
                trows = c.execute(
                    f"SELECT id, {_LABEL} AS label, normalized_label FROM terms t").fetchall()
                f.executemany(
                    "INSERT INTO fts_terms(book_id,term_id,label) VALUES (?,?,?)",
                    [(bid, r["id"], f"{r['label'] or ''} {r['normalized_label'] or ''}")
                     for r in trows])
                n_terms += len(trows)

            mc = master_conn()
            if mc is not None:
                aliases: dict[str, str] = {}
                for r in mc.execute(
                    "SELECT canonical_id, group_concat(original_label, ' ') AS a "
                    "FROM term_canonical_map GROUP BY canonical_id"):
                    aliases[r["canonical_id"]] = r["a"] or ""
                crows = mc.execute("SELECT id, label FROM canonical_terms").fetchall()
                # The gloss body is no longer stored in master; fetch each
                # concept's representative passage text from its book DB so the
                # lexical index keeps the gloss-body hits it always had. One
                # batched pass over all concepts (grouped per book internally).
                rep_texts = _rep_passage_texts([r["id"] for r in crows])
                f.executemany(
                    "INSERT INTO fts_concepts(concept_id,label,aliases,gloss) VALUES (?,?,?,?)",
                    [(r["id"], r["label"] or "", aliases.get(r["id"], ""),
                      (rep_texts.get(r["id"]) or {}).get("text", ""))
                     for r in crows])
                n_concepts = len(crows)
                f.executemany(
                    "INSERT INTO concept_books(concept_id,book_id) VALUES (?,?)",
                    [(r["canonical_id"], r["book_id"]) for r in mc.execute(
                        "SELECT DISTINCT canonical_id, book_id FROM term_canonical_map")],
                )

            f.row_factory = sqlite3.Row
            _fts = f
            log.info("built in-memory FTS: %d nodes, %d terms, %d concepts",
                     n_nodes, n_terms, n_concepts)
        except Exception as e:  # noqa: BLE001 - any failure => LIKE fallback
            log.warning("FTS build failed (%s); using LIKE search", e)
            _fts = None
    return _fts


def _fts_match(tokens: list[str]) -> str:
    """OR the content tokens as prefix matches (any may hit; bm25 ranks by how
    many and how rare), plus adjacent-token bigram *phrases* as a proximity
    boost so "b tree" strongly favours "B-tree" over everything merely
    containing "tree". Tokens are quoted so FTS5 operators in user text ('AND',
    '-', '"') are treated literally."""
    parts = [f'"{t}"*' for t in tokens]
    parts += [f'"{a} {b}"' for a, b in zip(tokens, tokens[1:])]
    return " OR ".join(parts)


def _semantic_ranked(
    query: str, limit: int, book_id: str | None = None,
) -> tuple[list[str], dict[str, float], bool]:
    """Embedding neighbours over canonical concepts: (ordered ids, id→similarity,
    semantic_on). Empty + False when the embed box is down."""
    qv = _embed_query(query)
    if qv is None:
        return [], {}, False
    ids, mat = _emb_matrix()
    if not len(ids):
        return [], {}, True
    sims = mat @ qv
    allowed: set[str] | None = None
    if book_id:
        c = master_conn()
        allowed = {r["canonical_id"] for r in c.execute(
            "SELECT DISTINCT canonical_id FROM term_canonical_map WHERE book_id = ?",
            (book_id,),
        )} if c is not None else set()
    ordered: list[str] = []
    sim_of: dict[str, float] = {}
    for i in np.argsort(-sims):
        if allowed is not None and ids[i] not in allowed:
            continue
        sim = float(sims[i])
        if sim < SIM_FLOOR:
            break
        ordered.append(ids[i])
        sim_of[ids[i]] = sim
        if len(ordered) >= limit:
            break
    return ordered, sim_of, True


# ── paragraph-embedding tier ─────────────────────────────────────────────────
# Concept labels are short; an NL question ("why can't we decide if a program
# halts") embeds poorly against them. Paragraph vectors (embeddings.db) carry the
# prose that actually answers the question, so we match the query against those
# and lift each hit to the concept(s) its node is indexed under. Concepts stay
# the retrieval atom — this only adds a phrasing-robust route to reach them.

_node_emb_cache: tuple[list[str], np.ndarray] | None = None
_node_concept_cache: dict[str, list[str]] | None = None


def _node_emb_matrix() -> tuple[list[str], np.ndarray]:
    """(node_ids, row-normalized 768-d matrix) over prose nodes, loaded once.
    Vectors are float32 BLOBs; figure/table nodes are excluded up front."""
    global _node_emb_cache
    if _node_emb_cache is not None:
        return _node_emb_cache
    e = embeddings_conn()
    ids: list[str] = []
    rows: list[np.ndarray] = []
    if e is not None:
        # The sidecar intentionally embeds figures/tables for future visual
        # retrieval. Teaching-text retrieval admits only current manifest prose.
        allowed: dict[str, set[str]] = {
            bid: {r["id"] for r in c.execute(
                f"SELECT id FROM document_nodes WHERE kind IN {_PROSE_KINDS_SQL}")}
            for bid, c in conns().items()
        }
        for r in e.execute("SELECT node_id, book_id, vector FROM node_embeddings"):
            if r["book_id"] not in allowed or r["node_id"] not in allowed[r["book_id"]]:
                continue
            v = np.frombuffer(r["vector"], dtype=np.float32)
            if v.size:
                ids.append(r["node_id"])
                rows.append(v)
    if rows:
        mat = np.vstack(rows).astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat /= norms
    else:
        mat = np.zeros((0, 0), dtype=np.float32)
    _node_emb_cache = (ids, mat)
    log.info("loaded %d node embeddings", len(ids))
    return _node_emb_cache


def _node_concepts(node_ids: list[str]) -> dict[str, list[str]]:
    """Map each node id to the canonical concept ids it is indexed under, via the
    book's indexed_explanation edges + master's term→canonical map. Cached whole."""
    global _node_concept_cache
    if _node_concept_cache is None:
        m = master_conn()
        term_to_canon: dict[str, str] = {}
        if m is not None:
            for r in m.execute(
                    "SELECT term_id, canonical_id FROM term_canonical_map"):
                term_to_canon[r["term_id"]] = r["canonical_id"]
        cache: dict[str, list[str]] = {}
        for bid, c in conns().items():
            for r in c.execute(
                    "SELECT src_id AS term_id, dst_id AS node_id FROM graph_edges "
                    "WHERE label = 'indexed_explanation'"):
                canon = term_to_canon.get(r["term_id"])
                if canon:
                    cache.setdefault(r["node_id"], [])
                    if canon not in cache[r["node_id"]]:
                        cache[r["node_id"]].append(canon)
        _node_concept_cache = cache
    return {nid: _node_concept_cache.get(nid, []) for nid in node_ids}


def _semantic_paragraph_concepts(
    query: str, limit: int, book_id: str | None = None,
) -> list[str]:
    """Concept ids reached by the query's nearest prose paragraphs, best-first.
    Empty when the embed box is down or no paragraph clears the similarity floor.
    A concept's rank is that of its best-matching paragraph."""
    qv = _embed_query(query, prefix="search_query: ")
    if qv is None:
        return []
    ids, mat = _node_emb_matrix()
    if not len(ids):
        return []
    sims = mat @ qv
    ordered_concepts: list[str] = []
    seen: set[str] = set()
    # Scan enough top paragraphs to surface a full pool of distinct concepts.
    examined = 0
    for i in np.argsort(-sims):
        if book_id and _book_of(ids[i]) != book_id:
            continue
        if float(sims[i]) < SIM_FLOOR:
            break
        examined += 1
        for cid in _node_concepts([ids[i]]).get(ids[i], []):
            if cid not in seen:
                seen.add(cid)
                ordered_concepts.append(cid)
        if len(ordered_concepts) >= limit:
            break
        if examined >= limit * 8:
            break
    return ordered_concepts


def _concepts_lexical(
    c: sqlite3.Connection, tokens: list[str], limit: int, book_id: str | None = None,
) -> tuple[list[str], str]:
    """Ordered lexical concept-id candidates: FTS bm25 (label-weighted) when the
    index is up, else an escaped scored-OR LIKE that ranks by how many query
    tokens the concept matches. Returns (ids, mode)."""
    f = _fts_conn()
    if f is not None:
        try:
            if book_id:
                rows = f.execute(
                    "SELECT fts_concepts.concept_id FROM fts_concepts "
                    "JOIN concept_books cb ON cb.concept_id=fts_concepts.concept_id "
                    "WHERE fts_concepts MATCH ? AND cb.book_id = ? "
                    "ORDER BY bm25(fts_concepts, 10.0, 4.0, 1.0) LIMIT ?",
                    (_fts_match(tokens), book_id, limit),
                ).fetchall()
            else:
                rows = f.execute(
                    "SELECT concept_id FROM fts_concepts "
                    "WHERE fts_concepts MATCH ? "
                    "ORDER BY bm25(fts_concepts, 10.0, 4.0, 1.0) LIMIT ?",
                    (_fts_match(tokens), limit),
                ).fetchall()
            return [r["concept_id"] for r in rows], "fts"
        except sqlite3.OperationalError as e:
            log.warning("concept FTS query failed (%s); LIKE fallback", e)

    conds, params = [], []
    for t in tokens:
        et = _like_escape(t)
        conds.append("(lower(c.label) LIKE '%'||?||'%' ESCAPE '\\' "
                     "OR c.key LIKE '%'||?||'%' ESCAPE '\\' "
                     "OR lower(m.original_label) LIKE '%'||?||'%' ESCAPE '\\')")
        params += [et, et, et]
    matched = " + ".join(f"MAX(CASE WHEN {cond} THEN 1 ELSE 0 END)" for cond in conds)
    where = " OR ".join(conds)
    sql = (f"SELECT c.id, ({matched}) AS matched "
           f"FROM canonical_terms c "
           f"LEFT JOIN term_canonical_map m ON m.canonical_id = c.id "
           f"WHERE {where} GROUP BY c.id "
           f"ORDER BY matched DESC, length(c.label) ASC LIMIT ?")
    if book_id:
        sql = sql.replace(
            "WHERE ",
            "WHERE c.id IN (SELECT canonical_id FROM term_canonical_map WHERE book_id = ?) AND ",
            1,
        )
        rows = c.execute(sql, [book_id] + params + params + [limit]).fetchall()
    else:
        rows = c.execute(sql, params + params + [limit]).fetchall()
    return [r["id"] for r in rows], "like"


# ── tools ────────────────────────────────────────────────────────────────────

@mcp.tool()
def search_concepts(query: str, limit: int = 10, book_id: str | None = None) -> dict:
    """
    Find the best canonical concepts for a natural query. Robust to phrasing:
    stopwords are dropped and remaining tokens are matched as an OR (any may
    hit) via a bm25 full-text index, then *fused* with embedding similarity over
    the concept vectors — both tiers always run and are combined by reciprocal
    rank, so "how does quicksort partition work" and a bare "quicksort" both land
    the right concept. Exact/prefix label matches are boosted and mangled index
    labels demoted. Returns concept ids, labels, glosses, book coverage, aliases,
    evidence counts, a fused `score`, and per-hit `match` provenance
    (lexical/semantic/both). Use it to pick the retrieval atom, then get_content.
    """
    c = master_conn()
    if c is None:
        return {"tool": "search_concepts", "query": query, "book_id": book_id,
                "limit": limit, "count": 0, "results": [], "error": "master DB not found"}

    targets, err = _resolve_book(book_id)
    if err:
        return {"tool": "search_concepts", "query": query, "limit": limit,
                "count": 0, "results": [], **err}

    tokens = _content_tokens(query)
    if not tokens:
        return {"tool": "search_concepts", "query": query, "book_id": book_id,
                "limit": limit, "count": 0, "results": [],
                "usage_hint": "Pass at least one content word to match."}

    # Pull a generous candidate pool from each tier, then fuse + rerank.
    pool = max(limit * 5, 40)
    K = 60.0  # reciprocal-rank-fusion damping constant

    scores: dict[str, float] = {}
    lex_rank: dict[str, int] = {}
    lex_ids, lexical_mode = _concepts_lexical(c, tokens, pool, book_id=book_id)
    for rank, cid in enumerate(lex_ids):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (K + rank)
        lex_rank[cid] = rank

    sem_ids, sem_sim, semantic_on = _semantic_ranked(query, pool, book_id=book_id)
    sem_set = set(sem_ids)
    for rank, cid in enumerate(sem_ids):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (K + rank)

    # Third tier: concepts reached via the query's nearest prose paragraphs.
    # This is what lets a natural-language question find its concept even when
    # the concept's own label embeds poorly against the question.
    para_ids = _semantic_paragraph_concepts(query, pool, book_id=book_id)
    para_set = set(para_ids)
    for rank, cid in enumerate(para_ids):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (K + rank)

    if not scores:
        return {"tool": "search_concepts", "query": query, "book_id": book_id,
                "limit": limit, "semantic": semantic_on, "lexical_mode": lexical_mode,
                "count": 0, "results": [],
                "usage_hint": "No concept matched; try search_paragraphs for full-text."}

    cand = list(scores)
    ph = ",".join("?" * len(cand))
    meta = {r["id"]: r for r in c.execute(
        f"SELECT id, label, key FROM canonical_terms WHERE id IN ({ph})", cand)}
    alias_map: dict[str, list[str]] = {}
    alias_sql = (f"SELECT canonical_id, lower(original_label) AS ol "
                 f"FROM term_canonical_map WHERE canonical_id IN ({ph})")
    alias_params: list[Any] = list(cand)
    if book_id:
        alias_sql += " AND book_id = ?"
        alias_params.append(book_id)
    for r in c.execute(alias_sql, alias_params):
        alias_map.setdefault(r["canonical_id"], []).append(r["ol"])

    evidence: dict[str, int] = {cid: 0 for cid in cand}
    if book_id:
        evidence_rows = c.execute(
            f"SELECT canonical_id, count(DISTINCT node_id) AS n "
            f"FROM canonical_explanations WHERE canonical_id IN ({ph}) AND book_id = ? "
            f"GROUP BY canonical_id",
            (*cand, book_id),
        )
    else:
        evidence_rows = c.execute(
            f"SELECT canonical_id, count(DISTINCT book_id || char(31) || node_id) AS n "
            f"FROM canonical_explanations WHERE canonical_id IN ({ph}) GROUP BY canonical_id",
            cand,
        )
    for r in evidence_rows:
        evidence[r["canonical_id"]] = r["n"]

    # Book scoping: keep only concepts that actually appear in the requested book.
    if book_id:
        keep = {r["canonical_id"] for r in c.execute(
            f"SELECT DISTINCT canonical_id FROM term_canonical_map "
            f"WHERE canonical_id IN ({ph}) AND book_id = ?", (*cand, book_id))}
        cand = [x for x in cand if x in keep]

    q = query.lower()
    qkey = "-".join(tokens)
    ranked: list[tuple[float, str]] = []
    for cid in cand:
        m = meta.get(cid)
        if m is None:
            continue
        s = scores[cid]
        lab = (m["label"] or "").lower()
        als = alias_map.get(cid, [])
        if q == lab or qkey == (m["key"] or "") or q in als:
            s += 0.5   # exact hit floats to the top
        elif lab.startswith(q) or any(a.startswith(q) for a in als):
            s += 0.2   # prefix hit
        overlap, coverage = _label_match_features(tokens, lab, als)
        s += 0.015 * min(overlap, 4)
        if overlap >= 2 and coverage == 1.0:
            s += 0.04
        if overlap == 0 and cid in lex_rank and cid not in sem_set and cid not in para_set:
            s -= 0.02  # lexical hit came only from the canonical gloss
        n_evidence = evidence.get(cid, 0)
        if n_evidence:
            s += 0.015 * min(math.log2(n_evidence + 1), 3.0)
        else:
            s -= 0.03
        s -= 0.15 * _label_penalty(m["label"])
        ranked.append((s, cid))
    ranked.sort(key=lambda t: -t[0])

    # Rep passages (the old "gloss" body) are fetched on demand from book DBs
    # for just the returned slice — one batched lookup, not one per candidate.
    top_ids = [cid for _, cid in ranked[:limit]]
    rep = _rep_passage_texts(top_ids)

    out = []
    for s, cid in ranked[:limit]:
        m = meta[cid]
        rp = rep.get(cid)
        d = _enrich_concept(c, {"concept_id": cid, "label": m["label"],
                                "key": m["key"],
                                "gloss": rp["text"] if rp else None})
        if rp:
            d["representative_passage_id"] = rp["passage_id"]
        d.update(_concept_counts(c, cid))
        d["n_scoped_passages"] = evidence.get(cid, 0)
        overlap, coverage = _label_match_features(tokens, m["label"] or "", alias_map.get(cid, []))
        d["label_overlap"] = overlap
        d["label_coverage"] = round(coverage, 4)
        d["score"] = round(s, 4)
        if cid in sem_sim:
            d["similarity"] = round(sem_sim[cid], 4)
        tiers = []
        if cid in lex_rank:
            tiers.append("lexical")
        if cid in sem_set:
            tiers.append("label")       # semantic match on the concept label
        if cid in para_set:
            tiers.append("paragraph")   # semantic match on the concept's prose
        # Back-compat: preserve the old three-value vocabulary in `match`, add
        # the granular tier list in `match_tiers`.
        d["match"] = ("both" if cid in lex_rank and (cid in sem_set or cid in para_set)
                      else "lexical" if cid in lex_rank else "semantic")
        d["match_tiers"] = tiers
        out.append(d)

    return {
        "tool": "search_concepts",
        "query": query,
        "book_id": book_id,
        "limit": limit,
        "semantic": semantic_on,
        "lexical_mode": lexical_mode,
        "count": len(out),
        "results": out,
        "usage_hint": "Use results[].concept_id with get_content, or call lookup() to do both.",
    }


def _neighbor_context(book_id: str, node_id: str, window: int) -> tuple[str | None, str | None]:
    """Adjacent prose in the same section, so a passage can be quoted in context."""
    bc = conns().get(book_id)
    if bc is None or window < 1:
        return None, None
    nr = bc.execute(
        "SELECT ordinal, section_id FROM document_nodes WHERE id = ?", (node_id,)
    ).fetchone()
    if nr is None or nr["section_id"] is None:
        return None, None
    rows = bc.execute(
        """
        SELECT ordinal, text FROM document_nodes
        WHERE section_id = ? AND id != ? AND ordinal BETWEEN ? AND ?
          AND kind IN ('paragraph','callout','quote','rule_block','code_block')
          AND text IS NOT NULL AND length(text) > 40
        ORDER BY ordinal
        """,
        (nr["section_id"], node_id, nr["ordinal"] - window, nr["ordinal"] + window),
    ).fetchall()
    before = " ".join(r["text"] for r in rows if r["ordinal"] < nr["ordinal"]).strip()
    after = " ".join(r["text"] for r in rows if r["ordinal"] > nr["ordinal"]).strip()
    return (before[-700:] or None), (after[:700] or None)


_SNIPPET_CHARS = 200  # leading-truncation length for a derived passage snippet


def _fill_passage_text(rows: list[dict]) -> None:
    """Populate `text` (and a derived `snippet`) on canonical-explanation rows by
    reading the node text from each row's book DB. master.db no longer caches the
    passage body, so this is the read-time join to source truth. Batched per book;
    mutates rows in place. Rows whose node can't be resolved get text=None."""
    if not rows:
        return
    by_book: dict[str, list[dict]] = {}
    for r in rows:
        by_book.setdefault(r["book_id"], []).append(r)
    for book_id, brows in by_book.items():
        bc = conns().get(book_id)
        text_of: dict[str, str] = {}
        if bc is not None:
            node_ids = list({r["node_id"] for r in brows})
            nph = ",".join("?" * len(node_ids))
            for row in bc.execute(
                f"SELECT id, text FROM document_nodes WHERE id IN ({nph})", node_ids
            ):
                text_of[row["id"]] = row["text"]
        for r in brows:
            t = text_of.get(r["node_id"])
            r["text"] = t
            r["snippet"] = (t[:_SNIPPET_CHARS] if t else None)


# Child-term explanations, shaped like canonical_explanations rows.
_CHILD_EXPL_SQL = """
    SELECT e.src_id || ':' || e.dst_id AS id,
           e.dst_id  AS node_id,
           dn.kind   AS kind,
           json_extract(e.payload_json, '$.page')           AS page,
           json_extract(e.payload_json, '$.section_number') AS section_number,
           json_extract(e.payload_json, '$.section_title')  AS section_title,
           json_extract(e.payload_json, '$.role')           AS role,
           json_extract(e.payload_json, '$.snippet')        AS snippet,
           dn.text AS text
    FROM graph_edges e
    JOIN document_nodes dn ON dn.id = e.dst_id
    WHERE e.src_id = ? AND e.label = 'indexed_explanation'
    ORDER BY CAST(page AS INTEGER), dn.ordinal
"""


@mcp.tool()
def get_content(
    concept_ids: list[str] | str,
    book_ids: list[str] | str | None = None,
    max_passages_per_concept: int = 12,
    context_neighbors: int = 1,
) -> dict:
    """
    Deprecated compatibility workflow. New clients should traverse canonical
    mappings and explanation edges explicitly, then fetch source passages.

    Return teaching context for one or more canonical concepts. `concept_ids` may
    be a single concept id or an iterable. The result keeps concepts as retrieval
    atoms and includes aliases plus selected source passages with coarse roles
    such as definition, motivation, explanation, proof, example, exercise, and
    follow_on. Printed-index parent entries often carry their page references on
    sub-entries, so when a concept has fewer direct passages than requested, the
    passages of its child index terms are rolled up (tagged `via_child_term`).
    Each passage also carries `context_before`/`context_after` — adjacent prose
    from the same section (`context_neighbors` nodes each side; 0 disables) —
    so exact quotes come with their surroundings. The MCP retrieves context;
    the agent should synthesize the lesson.
    """
    conns()
    changed = _generation_error()
    if changed:
        return {
            "tool": "get_content", "requested_concept_ids": _as_list(concept_ids),
            "book_ids": _as_list(book_ids), "count": 0, "concepts": [], **changed,
        }
    c = master_conn()
    if c is None:
        return {
            "tool": "get_content",
            "requested_concept_ids": _as_list(concept_ids),
            "book_ids": _as_list(book_ids),
            "count": 0,
            "concepts": [],
            "error": "master DB not found",
        }

    ids = _as_list(concept_ids)
    books = set(_as_list(book_ids))
    if not ids:
        return {
            "tool": "get_content",
            "requested_concept_ids": [],
            "book_ids": sorted(books),
            "count": 0,
            "concepts": [],
            "usage_hint": "Pass one or more concept ids from search_concepts.",
        }

    out = []
    for concept_id in ids:
        concept = c.execute(
            """
            SELECT id AS concept_id, label, key,
                   (SELECT count(DISTINCT book_id)
                    FROM term_canonical_map WHERE canonical_id = canonical_terms.id) AS n_books,
                   (SELECT count(DISTINCT book_id || char(31) || node_id)
                    FROM canonical_explanations WHERE canonical_id = canonical_terms.id) AS n_passages
            FROM canonical_terms
            WHERE id = ?
            """,
            (concept_id,),
        ).fetchone()
        if concept is None:
            out.append({"concept_id": concept_id, "error": "not found"})
            continue
        concept = dict(concept)
        # gloss body now lives in the book DB; fetch the representative passage.
        _rp = _rep_passage_texts([concept_id]).get(concept_id)
        concept["gloss"] = _rp["text"] if _rp else None
        if _rp:
            concept["representative_passage_id"] = _rp["passage_id"]

        alias_rows = c.execute(
            """
            SELECT book_id, term_id, original_label AS label, method, score
            FROM term_canonical_map
            WHERE canonical_id = ?
            ORDER BY book_id, score DESC, original_label
            """,
            (concept_id,),
        ).fetchall()
        aliases = [dict(r) for r in alias_rows if not books or r["book_id"] in books]

        has_role = any(r["name"] == "role" for r in c.execute(
            "PRAGMA table_info(canonical_explanations)"
        ))
        role_projection = "role" if has_role else "NULL AS role"
        passage_rows = [dict(r) for r in c.execute(
            f"""
            SELECT id, book_id, node_id, kind, page, section_number,
                   section_title, {role_projection}
            FROM canonical_explanations
            WHERE canonical_id = ?
            ORDER BY book_id, page, id
            """,
            (concept_id,),
        )]
        # Passage text is no longer cached in master; it lives in the book DBs.
        # The child-rollup branch below already reads dn.text live — do the same
        # for these primary passages so text/snippet come from source truth.
        _fill_passage_text(passage_rows)
        if books:
            passage_rows = [r for r in passage_rows if r["book_id"] in books]

        # Parent index entries often have no direct page refs — the printed
        # index hangs those on sub-entries. Roll child-term passages up until
        # the budget is met.
        n_rolled_up = 0
        if len(passage_rows) < max_passages_per_concept:
            seen_nodes = {(r["book_id"], r["node_id"]) for r in passage_rows}
            for alias in alias_rows:
                if books and alias["book_id"] not in books:
                    continue
                bc = conns().get(alias["book_id"])
                if bc is None:
                    continue
                for child in bc.execute(
                    f"SELECT id, {_LABEL} AS label FROM terms t WHERE t.parent_term_id = ?",
                    (alias["term_id"],),
                ):
                    for r in bc.execute(_CHILD_EXPL_SQL, (child["id"],)):
                        key = (alias["book_id"], r["node_id"])
                        if key in seen_nodes:
                            continue
                        seen_nodes.add(key)
                        d = dict(r)
                        d["book_id"] = alias["book_id"]
                        d["via_child_term"] = child["label"]
                        passage_rows.append(d)
                        n_rolled_up += 1

        # Rank by the grounded teaching role, then collapse multiple book terms
        # that project the same canonical/node pair. The cache intentionally
        # retains term-level provenance; the serving API returns passages.
        for r in passage_rows:
            r["role"] = _classify_context(r)
        deduped: dict[tuple[str, str], dict] = {}
        for r in passage_rows:
            key = (r["book_id"], r["node_id"])
            incumbent = deduped.get(key)
            if incumbent is None or (
                _ROLE_PRIORITY.get(r["role"], 8),
                1 if r.get("via_child_term") else 0,
            ) < (
                _ROLE_PRIORITY.get(incumbent["role"], 8),
                1 if incumbent.get("via_child_term") else 0,
            ):
                deduped[key] = r
        passage_rows = list(deduped.values())
        passage_rows.sort(key=lambda r: (
            _ROLE_PRIORITY.get(r["role"], 8),
            1 if r.get("via_child_term") else 0,
            r["page"] if r["page"] is not None else 1 << 30,
        ))
        selected = passage_rows[:max_passages_per_concept]

        for p in selected:
            before, after = _neighbor_context(p["book_id"], p["node_id"], context_neighbors)
            if before:
                p["context_before"] = before
            if after:
                p["context_after"] = after

        out.append({
            "concept": dict(concept),
            "aliases": aliases,
            "n_rolled_up_from_children": n_rolled_up,
            "passages": selected,
        })
    return {
        "tool": "get_content",
        "deprecated": (
            "use get_canonicals, get_term_mappings, "
            "get_term_explanation_edges, and get_explanations"
        ),
        "requested_concept_ids": ids,
        "book_ids": sorted(books) if books else None,
        "max_passages_per_concept": max_passages_per_concept,
        "count": len(out),
        "concepts": out,
    }


@mcp.tool()
def list_books() -> dict:
    """
    List every textbook available in the knowledge graph, with its id, title,
    and a count of indexed terms. Use a returned book_id to scope other tools.
    """
    books = conns()
    changed = _generation_error()
    if changed:
        return {"tool": "list_books", "count": 0, "books": [], **changed}
    out = []
    for book_id, c in books.items():
        row = c.execute(
            "SELECT (SELECT title FROM books LIMIT 1) AS title, "
            "(SELECT count(*) FROM terms) AS n_terms"
        ).fetchone()
        out.append({"book_id": book_id, "title": row["title"], "n_terms": row["n_terms"]})
    return {
        "tool": "list_books",
        "count": len(out),
        "books": out,
        "usage_hint": "Use books[].book_id to scope search_concepts, search_terms, or search_paragraphs.",
    }


@mcp.tool()
def get_terms(term_ids: list[str] | str) -> dict:
    """
    Fetch source-book term entities by globally namespaced id. Returns only the
    term row and its source metadata; mappings, relationships, grounding edges,
    and destination passages are separate retrieval operations.
    """
    conns()
    changed = _generation_error()
    ids = _as_list(term_ids)
    if changed:
        return {"tool": "get_terms", "requested_term_ids": ids,
                "count": 0, "terms": [], **changed}

    out: list[dict] = []
    missing: list[str] = []
    for term_id in ids:
        c = _conn_for(term_id)
        if c is None:
            missing.append(term_id)
            continue
        row = c.execute(
            """
            SELECT id AS term_id, book_id, label, normalized_label,
                   parent_term_id, canonical_term_id, source, metadata_json
            FROM terms WHERE id = ?
            """,
            (term_id,),
        ).fetchone()
        if row is None:
            missing.append(term_id)
            continue
        d = dict(row)
        d["metadata"] = _json_object(d.pop("metadata_json", None))
        out.append(d)
    return {
        "tool": "get_terms",
        "requested_term_ids": ids,
        "count": len(out),
        "terms": out,
        "not_found": missing,
    }


@mcp.tool()
def get_canonicals(canonical_ids: list[str] | str) -> dict:
    """
    Fetch canonical concept entities by id without expanding source terms or
    passages. Glosses and embeddings are explicitly reported as derived serving
    metadata; use get_term_mappings to traverse to source-book terms.
    """
    ids = _as_list(canonical_ids)
    c = master_conn()
    if c is None:
        return {"tool": "get_canonicals", "requested_canonical_ids": ids,
                "count": 0, "canonicals": [], "not_found": ids,
                "error": "master DB not found"}
    changed = _generation_error()
    if changed:
        return {"tool": "get_canonicals", "requested_canonical_ids": ids,
                "count": 0, "canonicals": [], **changed}

    e = embeddings_conn()
    rep = _rep_passage_texts(ids)
    out: list[dict] = []
    missing: list[str] = []
    for canonical_id in ids:
        row = c.execute(
            """
            SELECT id AS canonical_id, key, label, rep_book_id, rep_node_id,
                   source_book, n_books, created_at
            FROM canonical_terms WHERE id = ?
            """,
            (canonical_id,),
        ).fetchone()
        if row is None:
            missing.append(canonical_id)
            continue
        d = dict(row)
        rp = rep.get(canonical_id)
        emb_row = e.execute(
            "SELECT dim FROM canonical_embeddings WHERE canonical_id = ? AND model = ?",
            (canonical_id, EMBED_MODEL),
        ).fetchone() if e is not None else None
        # The representative passage is a validated reference into a book DB, not
        # copied text; the gloss text is fetched from source on demand.
        rep_id = f"{d['rep_book_id']}::{d['rep_node_id']}" if d.get("rep_node_id") else None
        d.pop("rep_book_id", None)
        d.pop("rep_node_id", None)
        d["derived"] = {
            "gloss": rp["text"] if rp else None,
            "representative_passage_id": rep_id,
            "embedding_model": EMBED_MODEL if emb_row else None,
            "embedding_dim": emb_row["dim"] if emb_row else None,
        }
        out.append(d)
    return {
        "tool": "get_canonicals",
        "requested_canonical_ids": ids,
        "count": len(out),
        "canonicals": out,
        "not_found": missing,
    }


@mcp.tool()
def get_term_mappings(
    canonical_ids: list[str] | str | None = None,
    term_ids: list[str] | str | None = None,
) -> dict:
    """
    Fetch explicit source-term/canonical mappings in either direction. At least
    one canonical id or source term id is required. Mapping method and score are
    derived deduplication provenance, not textbook assertions.
    """
    cids = _as_list(canonical_ids)
    tids = _as_list(term_ids)
    c = master_conn()
    if c is None:
        return {"tool": "get_term_mappings", "canonical_ids": cids,
                "term_ids": tids, "count": 0, "mappings": [],
                "error": "master DB not found"}
    changed = _generation_error()
    if changed:
        return {"tool": "get_term_mappings", "canonical_ids": cids,
                "term_ids": tids, "count": 0, "mappings": [], **changed}
    if not cids and not tids:
        return {"tool": "get_term_mappings", "canonical_ids": [],
                "term_ids": [], "count": 0, "mappings": [],
                "error": "pass canonical_ids, term_ids, or both"}

    clauses: list[str] = []
    params: list[str] = []
    if cids:
        clauses.append(f"canonical_id IN ({','.join('?' * len(cids))})")
        params.extend(cids)
    if tids:
        clauses.append(f"term_id IN ({','.join('?' * len(tids))})")
        params.extend(tids)
    rows = [dict(r) for r in c.execute(
        f"""
        SELECT canonical_id, term_id, book_id, original_label,
               method, score, created_at
        FROM term_canonical_map
        WHERE {' OR '.join(clauses)}
        ORDER BY canonical_id, book_id, original_label
        """,
        params,
    )]
    return {
        "tool": "get_term_mappings",
        "canonical_ids": cids,
        "term_ids": tids,
        "count": len(rows),
        "mappings": rows,
        "metadata_note": "method and score are derived deduplication provenance",
    }


@mcp.tool()
def search_terms(query: str, book_id: str | None = None, limit: int = 30) -> dict:
    """
    Search index terms by substring (matches both the printed label and its
    normalized form). Returns each term's id, display label, book, and how many
    explanatory passages and page references are linked to it. Pass book_id
    (e.g. 'clrs4', 'sedgewick4', 'tapl', 'ddia', 'dbconcepts', 'sipser') to scope to one
    book; omit it to search every book.

    Feed a returned `term_id` into get_term_explanations / get_term_pages /
    get_related_terms.
    """
    targets, err = _resolve_book(book_id)
    if err:
        return {"tool": "search_terms", "query": query, "limit": limit,
                "count": 0, "terms": [], **err}
    tokens = _content_tokens(query)
    if not tokens:
        return {"tool": "search_terms", "query": query, "book_id": book_id,
                "limit": limit, "count": 0, "terms": [],
                "usage_hint": "Pass at least one content word to match."}

    meta_sql = (f"SELECT t.id AS term_id, {_LABEL} AS label, "
                f"t.normalized_label AS normalized_label, "
                f"(SELECT count(*) FROM graph_edges e WHERE e.src_id=t.id "
                f" AND e.label='indexed_explanation') AS n_explanations, "
                f"(SELECT count(*) FROM graph_edges e WHERE e.src_id=t.id "
                f" AND e.label='indexed_page_ref') AS n_pages "
                f"FROM terms t WHERE t.id IN ({{ph}})")

    rows: list[dict] = []
    lexical_mode = "like"
    f = _fts_conn()
    if f is not None:
        try:
            if book_id:
                frows = f.execute(
                    "SELECT book_id, term_id, bm25(fts_terms) AS score FROM fts_terms "
                    "WHERE fts_terms MATCH ? AND book_id = ? "
                    "ORDER BY bm25(fts_terms) LIMIT ?",
                    (_fts_match(tokens), book_id, limit * 4),
                ).fetchall()
            else:
                frows = f.execute(
                    "SELECT book_id, term_id, bm25(fts_terms) AS score FROM fts_terms "
                    "WHERE fts_terms MATCH ? ORDER BY bm25(fts_terms) LIMIT ?",
                    (_fts_match(tokens), limit * 4),
                ).fetchall()
            lexical_mode = "fts"
        except sqlite3.OperationalError:
            frows = []
        by_book: dict[str, list[str]] = {}
        score_of: dict[tuple[str, str], float] = {}
        for fr in frows:
            if book_id and fr["book_id"] != book_id:
                continue
            by_book.setdefault(fr["book_id"], []).append(fr["term_id"])
            score_of[(fr["book_id"], fr["term_id"])] = -float(fr["score"])
        for bid, tids in by_book.items():
            c = conns().get(bid)
            if c is None:
                continue
            ph = ",".join("?" * len(tids))
            for r in c.execute(meta_sql.format(ph=ph), tids):
                d = dict(r)
                d["book_id"] = bid
                d["score"] = round(score_of[(bid, r["term_id"])], 4)
                rows.append(d)
        rows.sort(key=lambda d: -d["score"])

    if not rows:  # FTS down or no hit → escaped scored-OR LIKE
        lexical_mode = "like"
        conds, lp = [], []
        for t in tokens:
            et = _like_escape(t)
            conds.append("(t.label LIKE '%'||?||'%' ESCAPE '\\' "
                         "OR t.normalized_label LIKE '%'||?||'%' ESCAPE '\\')")
            lp += [et, et]
        sql = (f"SELECT t.id AS term_id, {_LABEL} AS label, "
               f"t.normalized_label AS normalized_label, "
               f"(SELECT count(*) FROM graph_edges e WHERE e.src_id=t.id "
               f" AND e.label='indexed_explanation') AS n_explanations, "
               f"(SELECT count(*) FROM graph_edges e WHERE e.src_id=t.id "
               f" AND e.label='indexed_page_ref') AS n_pages "
               f"FROM terms t WHERE {' OR '.join(conds)} "
               f"ORDER BY n_explanations DESC, length({_LABEL}) ASC LIMIT ?")
        for bid, c in targets.items():
            for r in c.execute(sql, lp + [limit]):
                d = dict(r)
                d["book_id"] = bid
                rows.append(d)
        rows.sort(key=lambda d: (-d["n_explanations"], len(d["label"])))

    rows = rows[:limit]
    return {
        "tool": "search_terms",
        "query": query,
        "book_id": book_id,
        "limit": limit,
        "lexical_mode": lexical_mode,
        "count": len(rows),
        "terms": rows,
        "usage_hint": "Use terms[].term_id with get_term_explanations, get_term_pages, or get_related_terms.",
    }


def _term_edges(term_ids: list[str], label: str) -> tuple[list[dict], list[str]]:
    """Read one stored edge class without expanding its destinations."""
    out: list[dict] = []
    missing: list[str] = []
    for term_id in term_ids:
        c = _conn_for(term_id)
        if c is None or c.execute(
            "SELECT 1 FROM terms WHERE id = ?", (term_id,)
        ).fetchone() is None:
            missing.append(term_id)
            continue
        for row in c.execute(
            """
            SELECT id AS edge_id, book_id, src_id AS term_id,
                   dst_type, dst_id, label, confidence, source,
                   evidence_node_id, payload_json, created_at
            FROM graph_edges
            WHERE src_type = 'term' AND src_id = ? AND label = ?
            ORDER BY dst_id, id
            """,
            (term_id, label),
        ):
            d = dict(row)
            d["metadata"] = _json_object(d.pop("payload_json", None))
            out.append(d)
    return out, missing


@mcp.tool()
def get_term_explanation_edges(term_ids: list[str] | str) -> dict:
    """
    Fetch stored `indexed_explanation` edges from source-book terms to source
    passage node ids. Destinations are not expanded or ranked; pass returned
    dst_ids to get_explanations.
    """
    conns()
    ids = _as_list(term_ids)
    changed = _generation_error()
    if changed:
        return {"tool": "get_term_explanation_edges", "term_ids": ids,
                "count": 0, "edges": [], **changed}
    rows, missing = _term_edges(ids, "indexed_explanation")
    return {"tool": "get_term_explanation_edges", "term_ids": ids,
            "count": len(rows), "edges": rows, "not_found": missing}


@mcp.tool()
def get_term_page_edges(term_ids: list[str] | str) -> dict:
    """
    Fetch stored `indexed_page_ref` edges from source-book terms to source page
    ids. Page references are weaker index evidence and are never returned as
    explanatory passages.
    """
    conns()
    ids = _as_list(term_ids)
    changed = _generation_error()
    if changed:
        return {"tool": "get_term_page_edges", "term_ids": ids,
                "count": 0, "edges": [], **changed}
    rows, missing = _term_edges(ids, "indexed_page_ref")
    return {"tool": "get_term_page_edges", "term_ids": ids,
            "count": len(rows), "edges": rows, "not_found": missing}


@mcp.tool()
def get_term_explanations(term_id: str, limit: int = 50) -> dict:
    """
    Compatibility projection (deprecated for new clients). Prefer
    get_term_explanation_edges followed by get_explanations so the stored edge
    and destination entity remain explicit.

    Return the explanatory passages (paragraphs, figures, rule blocks, exercises,
    etc.) the book index links to this term, ordered by page. Each result
    carries the full source text plus its page, section number/title, node kind,
    and a snippet centred on the mention. `term_id` comes from search_terms.
    """
    conns()
    changed = _generation_error()
    if changed:
        return {"tool": "get_term_explanations", "term_id": term_id,
                "limit": limit, "count": 0, "explanations": [], **changed}
    c = _conn_for(term_id)
    if c is None:
        return {
            "tool": "get_term_explanations",
            "term_id": term_id,
            "limit": limit,
            "count": 0,
            "explanations": [],
            "error": "unknown book id in term_id",
        }
    sql = """
        SELECT e.dst_id       AS node_id,
               dn.kind        AS kind,
               dn.title       AS node_title,
               dn.text        AS text,
               json_extract(e.payload_json, '$.page')           AS page,
               json_extract(e.payload_json, '$.section_number') AS section_number,
               json_extract(e.payload_json, '$.section_title')  AS section_title,
               json_extract(e.payload_json, '$.snippet')        AS snippet
        FROM graph_edges e
        JOIN document_nodes dn ON dn.id = e.dst_id
        WHERE e.src_id = ? AND e.label = 'indexed_explanation'
        ORDER BY CAST(page AS INTEGER), dn.ordinal
        LIMIT ?
    """
    rows = [dict(r) for r in c.execute(sql, (term_id, limit))]
    return {
        "tool": "get_term_explanations",
        "term_id": term_id,
        "limit": limit,
        "count": len(rows),
        "explanations": rows,
    }


@mcp.tool()
def get_term_pages(term_id: str) -> dict:
    """
    Compatibility projection (deprecated for new clients). Prefer
    get_term_page_edges, which returns the stored edge without conflating it
    with a page entity.

    Return the printed-index page references for a term (the raw page numbers the
    index points at), with a snippet from each page. Complements
    get_term_explanations, which returns the grounded passages. `term_id` comes
    from search_terms.
    """
    conns()
    changed = _generation_error()
    if changed:
        return {"tool": "get_term_pages", "term_id": term_id,
                "count": 0, "pages": [], **changed}
    c = _conn_for(term_id)
    if c is None:
        return {
            "tool": "get_term_pages",
            "term_id": term_id,
            "count": 0,
            "pages": [],
            "error": "unknown book id in term_id",
        }
    sql = """
        SELECT p.printed_page AS page,
               e.dst_id       AS page_id,
               json_extract(e.payload_json, '$.snippet') AS snippet
        FROM graph_edges e
        JOIN pages p ON p.id = e.dst_id
        WHERE e.src_id = ? AND e.label = 'indexed_page_ref'
        ORDER BY p.printed_page
    """
    rows = [dict(r) for r in c.execute(sql, (term_id,))]
    return {
        "tool": "get_term_pages",
        "term_id": term_id,
        "count": len(rows),
        "pages": rows,
    }


@mcp.tool()
def get_related_terms(term_id: str) -> dict:
    """
    Return terms related to this one within the same book: index cross-references
    ('see' / 'see_also'), the parent term, and child terms. Each result includes
    the relation, the related term's id (when resolved in this book), and its
    label. `term_id` comes from search_terms.
    """
    conns()
    changed = _generation_error()
    if changed:
        return {"tool": "get_related_terms", "term_id": term_id,
                "count": 0, "related_terms": [], **changed}
    c = _conn_for(term_id)
    if c is None:
        return {
            "tool": "get_related_terms",
            "term_id": term_id,
            "count": 0,
            "related_terms": [],
            "error": "unknown book id in term_id",
        }
    out: list[dict] = []
    # index cross-references (see / see_also / alias_candidate)
    for r in c.execute(
        """SELECT x.label AS rel, x.dst_term_id AS related_id, x.dst_label AS label
           FROM term_crossrefs x WHERE x.src_term_id = ?""",
        (term_id,),
    ):
        out.append(dict(r))
    # parent
    for r in c.execute(
        """SELECT 'parent' AS rel, p.id AS related_id,
                  COALESCE(NULLIF(p.label, ''), p.normalized_label) AS label
           FROM terms t JOIN terms p ON p.id = t.parent_term_id
           WHERE t.id = ?""",
        (term_id,),
    ):
        out.append(dict(r))
    # children
    for r in c.execute(
        f"""SELECT 'child' AS rel, t.id AS related_id, {_LABEL} AS label
            FROM terms t WHERE t.parent_term_id = ? ORDER BY {_LABEL} LIMIT 50""",
        (term_id,),
    ):
        out.append(dict(r))
    return {
        "tool": "get_related_terms",
        "term_id": term_id,
        "count": len(out),
        "related_terms": out,
    }


def _fetch_explanation_nodes(node_ids: list[str]) -> tuple[list[dict], list[str]]:
    """Fetch source document nodes in request order without edge traversal."""
    out: list[dict] = []
    missing: list[str] = []
    for node_id in node_ids:
        c = _conn_for(node_id)
        if c is None:
            missing.append(node_id)
            continue
        row = c.execute(
            """
            SELECT dn.id AS node_id, dn.book_id, dn.kind, dn.parent_id,
                   dn.page_id, dn.section_id, dn.number, dn.title,
                   dn.ordinal, dn.page_start, dn.page_end, dn.text,
                   dn.image_path, dn.bbox_json, dn.metadata_json,
                   p.printed_page, p.physical_page,
                   sec.number AS section_number, sec.title AS section_title
            FROM document_nodes dn
            LEFT JOIN pages p ON p.id = dn.page_id
            LEFT JOIN document_nodes sec ON sec.id = dn.section_id
            WHERE dn.id = ?
            """,
            (node_id,),
        ).fetchone()
        if row is None:
            missing.append(node_id)
            continue
        d = dict(row)
        d["metadata"] = _json_object(d.pop("metadata_json", None))
        if d.get("bbox_json"):
            try:
                d["bbox"] = json.loads(d.pop("bbox_json"))
            except (TypeError, ValueError):
                d["bbox"] = None
        else:
            d.pop("bbox_json", None)
        out.append(d)
    return out, missing


@mcp.tool()
def get_explanations(node_ids: list[str] | str) -> dict:
    """
    Fetch source explanation/passage entities by globally namespaced document
    node id. This performs no term traversal, ranking, role selection, roll-up,
    or fallback.
    """
    conns()
    ids = _as_list(node_ids)
    changed = _generation_error()
    if changed:
        return {"tool": "get_explanations", "requested_node_ids": ids,
                "count": 0, "explanations": [], **changed}
    rows, missing = _fetch_explanation_nodes(ids)
    return {"tool": "get_explanations", "requested_node_ids": ids,
            "count": len(rows), "explanations": rows, "not_found": missing}


def _search_explanations_lexical(
    query: str, book_id: str | None = None, limit: int = 15,
) -> dict:
    """
    Private lexical passage retrieval shared by the primitive and compatibility
    tool surfaces.
    """
    targets, err = _resolve_book(book_id)
    if err:
        return {"tool": "search_paragraphs", "query": query, "limit": limit,
                "count": 0, "paragraphs": [], **err}
    tokens = _content_tokens(query)
    if not tokens:
        return {"tool": "search_paragraphs", "query": query, "book_id": book_id,
                "limit": limit, "count": 0, "paragraphs": [],
                "usage_hint": "Pass at least one content word to match."}

    meta_sql = ("SELECT dn.id AS node_id, dn.kind AS kind, dn.title AS node_title, "
                "dn.number AS number, dn.text AS text, "
                "p.printed_page AS page, "
                "sec.number AS section_number, sec.title AS section_title "
                "FROM document_nodes dn "
                "LEFT JOIN document_nodes sec ON sec.id = dn.section_id "
                "LEFT JOIN pages p ON p.id = dn.page_id "
                f"WHERE dn.id IN ({{ph}}) AND dn.kind IN {_PROSE_KINDS_SQL}")

    rows: list[dict] = []
    lexical_mode = "like"
    f = _fts_conn()
    if f is not None:
        try:
            if book_id:
                frows = f.execute(
                    "SELECT book_id, node_id, bm25(fts_nodes) AS score FROM fts_nodes "
                    "WHERE fts_nodes MATCH ? AND book_id = ? "
                    "ORDER BY bm25(fts_nodes) LIMIT ?",
                    (_fts_match(tokens), book_id, limit * 3),
                ).fetchall()
            else:
                frows = f.execute(
                    "SELECT book_id, node_id, bm25(fts_nodes) AS score FROM fts_nodes "
                    "WHERE fts_nodes MATCH ? ORDER BY bm25(fts_nodes) LIMIT ?",
                    (_fts_match(tokens), limit * 3),
                ).fetchall()
            lexical_mode = "fts"
        except sqlite3.OperationalError:
            frows = []
        by_book: dict[str, list[str]] = {}
        score_of: dict[tuple[str, str], float] = {}
        for fr in frows:
            if book_id and fr["book_id"] != book_id:
                continue
            by_book.setdefault(fr["book_id"], []).append(fr["node_id"])
            score_of[(fr["book_id"], fr["node_id"])] = -float(fr["score"])
        for bid, nids in by_book.items():
            c = conns().get(bid)
            if c is None:
                continue
            ph = ",".join("?" * len(nids))
            for r in c.execute(meta_sql.format(ph=ph), nids):
                d = dict(r)
                d["book_id"] = bid
                d["score"] = round(score_of[(bid, r["node_id"])], 4)
                rows.append(d)
        rows.sort(key=lambda d: -d["score"])

    if not rows:  # FTS down or no hit → escaped OR LIKE (any content word)
        lexical_mode = "like"
        conds, lp = [], []
        for t in tokens:
            conds.append("dn.text LIKE '%'||?||'%' ESCAPE '\\'")
            lp.append(_like_escape(t))
        sql = ("SELECT dn.id AS node_id, dn.kind AS kind, dn.title AS node_title, "
               "dn.number AS number, dn.text AS text, "
               "p.printed_page AS page, "
               "sec.number AS section_number, sec.title AS section_title "
               "FROM document_nodes dn "
               "LEFT JOIN document_nodes sec ON sec.id = dn.section_id "
               "LEFT JOIN pages p ON p.id = dn.page_id "
               f"WHERE ({' OR '.join(conds)}) "
               f"AND dn.kind IN {_PROSE_KINDS_SQL} "
               "ORDER BY length(dn.text) ASC LIMIT ?")
        for bid, c in targets.items():
            for r in c.execute(sql, lp + [limit]):
                d = dict(r)
                d["book_id"] = bid
                rows.append(d)
        rows.sort(key=lambda d: len(d["text"] or ""))

    rows = rows[:limit]
    return {
        "tool": "_search_explanations_lexical",
        "query": query,
        "book_id": book_id,
        "limit": limit,
        "lexical_mode": lexical_mode,
        "count": len(rows),
        "paragraphs": rows,
    }


@mcp.tool()
def search_explanations(
    query: str,
    mode: str = "lexical",
    book_id: str | None = None,
    limit: int = 15,
) -> dict:
    """
    Search source explanation passages directly. `mode='lexical'` uses the
    corpus full-text index; `mode='semantic'` uses stored node embeddings.
    Results identify the selected retrieval mode and score. Search establishes
    candidate relevance only, never a term-grounding edge.
    """
    targets, err = _resolve_book(book_id)
    if err:
        return {"tool": "search_explanations", "query": query, "mode": mode,
                "book_id": book_id, "limit": limit, "count": 0,
                "explanations": [], **err}
    if mode not in {"lexical", "semantic"}:
        return {"tool": "search_explanations", "query": query, "mode": mode,
                "book_id": book_id, "limit": limit, "count": 0,
                "explanations": [],
                "error": "mode must be 'lexical' or 'semantic'"}

    if mode == "lexical":
        result = _search_explanations_lexical(query, book_id=book_id, limit=limit)
        return {
            "tool": "search_explanations",
            "query": query,
            "mode": "lexical",
            "lexical_mode": result.get("lexical_mode"),
            "book_id": book_id,
            "limit": limit,
            "count": result.get("count", 0),
            "explanations": result.get("paragraphs", []),
            **({"error": result["error"]} if "error" in result else {}),
        }

    if not query.strip():
        return {"tool": "search_explanations", "query": query,
                "mode": "semantic", "book_id": book_id, "limit": limit,
                "count": 0, "explanations": [],
                "error": "query must not be empty"}
    query_vector = _embed_query(query, prefix="search_query: ")
    if query_vector is None:
        return {"tool": "search_explanations", "query": query,
                "mode": "semantic", "book_id": book_id, "limit": limit,
                "count": 0, "explanations": [],
                "error": "embedding endpoint unavailable"}
    node_ids, matrix = _node_emb_matrix()
    if not node_ids:
        return {"tool": "search_explanations", "query": query,
                "mode": "semantic", "book_id": book_id, "limit": limit,
                "count": 0, "explanations": [],
                "error": "node embeddings not found"}

    allowed_books = set(targets)
    scored = [
        (float(score), node_id)
        for node_id, score in zip(node_ids, matrix @ query_vector)
        if _book_of(node_id) in allowed_books
    ]
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    selected = scored[:max(0, limit)]
    rows, missing = _fetch_explanation_nodes([node_id for _, node_id in selected])
    score_by_id = {node_id: score for score, node_id in selected}
    for row in rows:
        row["score"] = round(score_by_id[row["node_id"]], 4)
    return {
        "tool": "search_explanations",
        "query": query,
        "mode": "semantic",
        "embedding_model": EMBED_MODEL,
        "book_id": book_id,
        "limit": limit,
        "count": len(rows),
        "explanations": rows,
        "not_found": missing,
    }


@mcp.tool()
def search_paragraphs(query: str, book_id: str | None = None, limit: int = 15) -> dict:
    """
    Deprecated compatibility name for lexical source-passage search. New
    clients should call search_explanations(mode='lexical').
    """
    result = _search_explanations_lexical(query, book_id=book_id, limit=limit)
    result["tool"] = "search_paragraphs"
    result["deprecated"] = "use search_explanations(mode='lexical')"
    return result


@mcp.tool()
def lookup(query: str, book_id: str | None = None, max_passages: int = 8) -> dict:
    """
    Deprecated compatibility workflow. It composes searches, passage selection,
    child roll-up, and fallback. New learning workflows should compose primitive
    entity and edge retrieval operations outside the MCP.

    One-call teaching retrieval. Give it a
    natural question or concept ("how does a B-tree split", "red-black tree
    balancing", "CAP theorem") and it: (1) finds the best canonical concept,
    (2) returns its index-grounded source passages with roles and surrounding
    context, (3) lists alternative concepts it also considered, and (4) adds a
    few direct full-text paragraph matches as a fallback when the concept layer
    is thin. Scope with book_id to stay inside one textbook. Drop to
    search_concepts + get_content when you need finer control over ranking or
    which concepts to expand. The MCP retrieves; the agent synthesizes and cites.
    """
    _, err = _resolve_book(book_id)
    if err:
        return {"tool": "lookup", "query": query, **err,
                "concept": None, "alternatives": [], "paragraph_matches": []}

    found = search_concepts(query, limit=5, book_id=book_id)
    results = found.get("results", [])

    concept = None
    if results:
        content = get_content(results[0]["concept_id"], book_ids=book_id,
                              max_passages_per_concept=max_passages)
        concepts = content.get("concepts", [])
        if concepts and "error" not in concepts[0]:
            concept = concepts[0]

    paras = search_paragraphs(query, book_id=book_id, limit=5)

    return {
        "tool": "lookup",
        "deprecated": "compose primitive retrieval tools in the agent or learning skill",
        "query": query,
        "book_id": book_id,
        "semantic": found.get("semantic"),
        "concept": concept,
        "alternatives": [
            {"concept_id": r["concept_id"], "label": r["label"],
             "gloss": r.get("gloss"), "score": r.get("score"),
             "n_books": r.get("n_books"), "match": r.get("match")}
            for r in results[1:]
        ],
        "paragraph_matches": paras.get("paragraphs", []),
        "usage_hint": ("concept.passages are index-grounded (roles + page cites); "
                       "paragraph_matches are full-text fallback. Synthesize the "
                       "lesson and cite the book/page you drew from."),
    }


# ── research papers (papers.db — see papers/schema.sql) ─────────────────────

_papers_conn: sqlite3.Connection | None = None


def papers_conn() -> sqlite3.Connection | None:
    """Open the research-paper DB read-only, if present."""
    global _papers_conn
    if _papers_conn is not None:
        return _papers_conn
    path = DB_DIR / "papers.db"
    if not path.exists():
        return None
    _papers_conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    _papers_conn.row_factory = sqlite3.Row
    return _papers_conn


def _paper_row(c: sqlite3.Connection, r: sqlite3.Row) -> dict:
    authors = [a["name"] for a in c.execute(
        "SELECT name FROM paper_authors WHERE paper_id=? ORDER BY position", (r["id"],))]
    return {
        "paper_id": r["id"], "title": r["title"], "authors": authors,
        "year": r["year"], "venue": r["venue"], "doi": r["doi"], "url": r["url"],
        "kind": r["kind"], "status": r["status"], "tags": r["tags"],
        "relevance": r["relevance"],
    }


@mcp.tool()
def list_papers(tag: str | None = None, status: str | None = None) -> dict:
    """
    List research papers in the thesis bibliography, optionally filtered by a
    tag (e.g. 'nix', 'stig', 'reproducibility') or reading status
    ('to_read'|'reading'|'read'|'skimmed'). Use paper_id with get_paper.
    """
    c = papers_conn()
    if c is None:
        return {"tool": "list_papers", "count": 0, "papers": [],
                "note": "db/papers.db not found — run papers/ingest.py first"}
    rows = c.execute("SELECT * FROM papers ORDER BY year, id").fetchall()
    out = []
    for r in rows:
        if tag and tag not in r["tags"].split():
            continue
        if status and r["status"] != status:
            continue
        out.append(_paper_row(c, r))
    return {"tool": "list_papers", "count": len(out), "papers": out}


@mcp.tool()
def search_papers(query: str, limit: int = 10) -> dict:
    """
    Full-text search over research papers: titles, abstracts, notes, relevance,
    and any attached PDF page text. Returns matching papers with a snippet.
    """
    c = papers_conn()
    if c is None:
        return {"tool": "search_papers", "count": 0, "results": [],
                "note": "db/papers.db not found — run papers/ingest.py first"}
    like = f"%{query}%"
    hits: dict[str, dict] = {}
    for r in c.execute(
        "SELECT * FROM papers WHERE title LIKE ? OR abstract LIKE ? "
        "OR notes LIKE ? OR relevance LIKE ? LIMIT ?",
        (like, like, like, like, limit),
    ):
        hits[r["id"]] = {**_paper_row(c, r), "matched": "metadata"}
    for r in c.execute(
        "SELECT paper_id, page, text FROM paper_nodes WHERE text LIKE ? LIMIT ?",
        (like, limit),
    ):
        if r["paper_id"] not in hits:
            p = c.execute("SELECT * FROM papers WHERE id=?", (r["paper_id"],)).fetchone()
            i = r["text"].lower().find(query.lower())
            snippet = r["text"][max(0, i - 120):i + 240].replace("\n", " ")
            hits[r["paper_id"]] = {**_paper_row(c, p), "matched": f"page {r['page']}",
                                   "snippet": snippet}
    out = list(hits.values())[:limit]
    return {"tool": "search_papers", "query": query, "count": len(out), "results": out}


@mcp.tool()
def rank_citations(seed_paper_ids: list[str], direction: str = "backward",
                   restart_probability: float = 0.15, limit: int = 25,
                   include_seeds: bool = False) -> dict:
    """
    Personalized PageRank over mechanically observed citation edges. Seeds are
    paper ids from list_papers. `backward` ranks cited predecessors, `forward`
    ranks known citing works, and `both` treats citations as bidirectional.
    Results distinguish metadata-only `discovered` works from ingested papers
    and report whether an ingested paper's references have been expanded.
    `frontier_mass` is PageRank probability currently resting on discovered,
    unexpanded works. No semantic relevance links or network calls are used.
    """
    c = papers_conn()
    if c is None:
        return {"tool": "rank_citations", "error": "db/papers.db not found"}
    try:
        result = _rank_citations(
            c, seed_paper_ids, direction=direction,
            restart_probability=restart_probability, limit=limit,
            include_seeds=include_seeds,
        )
    except ValueError as exc:
        return {"tool": "rank_citations", "error": str(exc)}
    return {"tool": "rank_citations", **result}


@mcp.tool()
def get_paper(paper_id: str) -> dict:
    """
    Orientation card for one paper — the expert's first pass, computed:
    metadata, abstract, the section outline (with mechanical roles:
    intro/related/method/eval/conclusion), top backbone concepts it assumes
    (textbook terms found in its text), reference list, which papers in the
    store cite it, and its bibliographic-coupling neighbors (papers working
    the same problem). Drill in with get_paper_section / get_citation_context.
    """
    c = papers_conn()
    if c is None:
        return {"tool": "get_paper", "error": "db/papers.db not found"}
    r = c.execute("SELECT * FROM papers WHERE id=?", (paper_id,)).fetchone()
    if r is None:
        return {"tool": "get_paper", "error": f"no paper {paper_id!r}"}
    refs = [
        {"title": x["dst_title"], "year": x["dst_year"], "doi": x["dst_doi"],
         "in_store": x["dst_paper_id"]}
        for x in c.execute(
            "SELECT * FROM citations WHERE src_paper_id=? ORDER BY ordinal", (paper_id,))
    ]
    cited_by = [x["src_paper_id"] for x in c.execute(
        "SELECT DISTINCT src_paper_id FROM citations WHERE dst_paper_id=?", (paper_id,))]
    n_pages = c.execute(
        "SELECT count(*) FROM paper_nodes WHERE paper_id=? AND kind='page'",
        (paper_id,)).fetchone()[0]
    outline = [
        {"number": s["number"], "title": s["title"], "level": s["level"],
         "role": s["role"], "page": s["page_start"]}
        for s in c.execute(
            "SELECT * FROM paper_sections WHERE paper_id=? AND ordinal > 0 "
            "ORDER BY ordinal", (paper_id,))
    ]
    top_terms = [
        {"term": t["canonical_label"], "hits": t["hits"]}
        for t in c.execute(
            "SELECT canonical_label, sum(hits) AS hits FROM paper_term_hits "
            "WHERE paper_id=? GROUP BY canonical_id, canonical_label "
            "ORDER BY hits DESC LIMIT 12", (paper_id,))
    ]
    coupled = [
        {"paper_id": b["other"], "shared_refs": b["shared_refs"]}
        for b in c.execute(
            "SELECT CASE WHEN paper_a=? THEN paper_b ELSE paper_a END AS other, "
            "shared_refs FROM bibliographic_coupling WHERE ? IN (paper_a, paper_b) "
            "ORDER BY shared_refs DESC LIMIT 8", (paper_id, paper_id))
    ]
    return {
        "tool": "get_paper",
        **_paper_row(c, r),
        "abstract": r["abstract"],
        "bibtex": r["bibtex"],
        "notes": r["notes"],
        "pdf_attached_pages": n_pages,
        "outline": outline or "no section spine — page-granular (see papers/sections.py)",
        "top_backbone_terms": top_terms,
        "coupled_papers": coupled,
        "references": refs,
        "cited_by_in_store": cited_by,
    }


def _work_label(c: sqlite3.Connection, dst_key: str) -> dict:
    """Hydrate an opaque co-citation key (openalex:W… / doi: / s2: / ti:) to a
    readable work. The key is a work's identity across every citation row that
    names it; any one row carries its title/year, and dst_paper_id is set when
    we hold the work ourselves."""
    r = c.execute(
        "SELECT dst_title, dst_year, dst_doi, dst_paper_id FROM citations "
        "WHERE dst_key=? AND dst_title IS NOT NULL "
        "ORDER BY dst_paper_id IS NULL, dst_year LIMIT 1", (dst_key,)).fetchone()
    if r is None:
        return {"key": dst_key, "title": None}
    return {"key": dst_key, "title": r["dst_title"], "year": r["dst_year"],
            "doi": r["dst_doi"], "in_store": r["dst_paper_id"]}


@mcp.tool()
def cocitations(paper_id: str = "", min_cocitations: int = 2,
                limit: int = 25) -> dict:
    """
    Small co-citation: works our papers cite *together*. Two works co-cited by
    many papers are the shared canon of a research front — the field's spine,
    independent of whether we hold those works. Empty `paper_id` gives the
    corpus-wide canon (most co-cited work pairs overall). With `paper_id`, the
    canon around one paper: pairs where at least one work is something that
    paper itself cites — "what gets invoked alongside what this paper leans on."
    `min_cocitations` is the floor on how many of our papers co-cite a pair
    (default 2; 1 is just 'same single citer' noise). Complements get_paper's
    bibliographic coupling (shared reference lists) with the citing-together
    signal. Works are hydrated to titles; opaque keys mean we lack a title.
    """
    c = papers_conn()
    if c is None:
        return {"tool": "cocitations", "error": "db/papers.db not found"}
    params: list = [max(1, min_cocitations)]
    scope = ""
    if paper_id:
        if c.execute("SELECT 1 FROM papers WHERE id=?", (paper_id,)).fetchone() is None:
            return {"tool": "cocitations", "error": f"no paper {paper_id!r}"}
        scope = ("AND (work_a IN (SELECT dst_key FROM citations WHERE src_paper_id=?) "
                 "  OR work_b IN (SELECT dst_key FROM citations WHERE src_paper_id=?)) ")
        params += [paper_id, paper_id]
    params.append(max(1, limit))
    rows = c.execute(
        f"SELECT work_a, work_b, cociting_papers FROM cocitations "
        f"WHERE cociting_papers >= ? {scope}"
        f"ORDER BY cociting_papers DESC, work_a, work_b LIMIT ?", params).fetchall()
    pairs = []
    for r in rows:
        a, b = _work_label(c, r["work_a"]), _work_label(c, r["work_b"])
        citers = [x["src_paper_id"] for x in c.execute(
            "SELECT DISTINCT ca.src_paper_id FROM citations ca JOIN citations cb "
            "ON ca.src_paper_id = cb.src_paper_id "
            "WHERE ca.dst_key=? AND cb.dst_key=? ORDER BY 1",
            (r["work_a"], r["work_b"]))]
        pairs.append({"cociting_papers": r["cociting_papers"],
                      "work_a": a, "work_b": b, "cocited_by": citers})
    return {"tool": "cocitations",
            "scope": paper_id or "corpus-wide",
            "min_cocitations": max(1, min_cocitations),
            "count": len(pairs), "pairs": pairs}


def _sentence_at(text: str, pos: int) -> str:
    """Sentence of text enclosing pos (display helper, ~400-char window);
    blank lines (block boundaries) are hard stops."""
    lo, hi = max(0, pos - 400), min(len(text), pos + 400)
    para = text.rfind("\n\n", lo, pos)
    if para != -1:
        lo = para + 2
    para = text.find("\n\n", pos, hi)
    if para != -1:
        hi = para
    s = text.rfind(". ", lo, pos)
    s = s + 2 if s != -1 else lo
    e = text.find(". ", pos, hi)
    e = e + 1 if e != -1 else hi
    return text[s:e].strip()


@mcp.tool()
def get_paper_section(paper_id: str, section: str = "") -> dict:
    """
    One section of a paper, by number ('4.1') or title substring ('related').
    Returns the verbatim section text plus which backbone concepts and cited
    works appear in it. Empty `section` lists the outline to pick from.
    """
    c = papers_conn()
    if c is None:
        return {"tool": "get_paper_section", "error": "db/papers.db not found"}
    secs = c.execute(
        "SELECT * FROM paper_sections WHERE paper_id=? ORDER BY ordinal",
        (paper_id,)).fetchall()
    if not secs:
        return {"tool": "get_paper_section",
                "error": f"no section spine for {paper_id!r} — page-granular; "
                         "use search_papers for its text"}
    hit = None
    if section:
        for s in secs:
            if s["number"] == section.strip().rstrip("."):
                hit = s
                break
        else:
            for s in secs:
                if section.lower() in s["title"].lower():
                    hit = s
                    break
    if hit is None:
        return {"tool": "get_paper_section", "paper_id": paper_id,
                "note": "pick a section" if section == "" else f"no section matching {section!r}",
                "outline": [{"number": s["number"], "title": s["title"],
                             "role": s["role"], "page": s["page_start"]}
                            for s in secs]}
    node = c.execute("SELECT text FROM paper_nodes WHERE id=?",
                     (hit["node_id"],)).fetchone()
    text = node["text"]
    terms = [{"term": t["canonical_label"], "hits": t["hits"]}
             for t in c.execute(
                 "SELECT canonical_label, sum(hits) AS hits FROM paper_term_hits "
                 "WHERE node_id=? GROUP BY canonical_id, canonical_label "
                 "ORDER BY hits DESC LIMIT 10", (hit["node_id"],))]
    cites = [{"marker": m["marker"], "title": m["dst_title"],
              "year": m["dst_year"], "in_store": m["dst_paper_id"]}
             for m in c.execute(
                 "SELECT DISTINCT m.marker, c2.dst_title, c2.dst_year, c2.dst_paper_id "
                 "FROM citation_mentions m JOIN citations c2 "
                 "ON c2.src_paper_id = m.src_paper_id AND c2.ordinal = m.ordinal "
                 "WHERE m.node_id=? ORDER BY m.char_start", (hit["node_id"],))]
    return {
        "tool": "get_paper_section", "paper_id": paper_id,
        "number": hit["number"], "title": hit["title"], "role": hit["role"],
        "page": hit["page_start"],
        "text": text[:12000] + ("\n[truncated]" if len(text) > 12000 else ""),
        "backbone_terms": terms,
        "cited_here": cites,
    }


@mcp.tool()
def get_citation_context(paper_id: str, term: str = "") -> dict:
    """
    The sentences where a paper invokes its references (citances), each with
    the cited work resolved and typed by the section it appears in
    (related/method/eval...). With `term`, only citances in sentences where
    that backbone concept also occurs — "who is this paper talking to about
    X" — plus the paper's other mentions of the term. Without `term`, the
    paper's whole conversation: every citance, grouped by section.
    """
    c = papers_conn()
    if c is None:
        return {"tool": "get_citation_context", "error": "db/papers.db not found"}
    mentions = c.execute(
        """SELECT m.*, s.number, s.title AS sec_title, s.role,
                  c2.dst_title, c2.dst_year, c2.dst_paper_id
           FROM citation_mentions m
           JOIN paper_sections s ON s.node_id = m.node_id
           JOIN citations c2 ON c2.src_paper_id = m.src_paper_id
                            AND c2.ordinal = m.ordinal
           WHERE m.src_paper_id=? ORDER BY m.node_id, m.char_start""",
        (paper_id,)).fetchall()
    if not mentions and not term:
        return {"tool": "get_citation_context",
                "error": f"no citation mentions for {paper_id!r} — no spine, "
                         "author-year bibliography, or mentions.py not run"}

    def _cite(m):
        return {"marker": m["marker"], "cites": m["dst_title"],
                "year": m["dst_year"], "in_store": m["dst_paper_id"]}

    if not term:
        out = []
        seen: set[tuple] = set()
        for m in mentions:
            key = (m["node_id"], m["sent_start"])
            if key in seen:
                out[-1]["citations"].append(_cite(m))
                continue
            seen.add(key)
            out.append({"section": f"{m['number'] or '·'} {m['sec_title']}",
                        "role": m["role"], "sentence": m["sentence"],
                        "citations": [_cite(m)]})
        return {"tool": "get_citation_context", "paper_id": paper_id,
                "citances": out}

    # resolve term -> canonical ids this paper actually grounds
    like = f"%{term.lower()}%"
    canon = c.execute(
        "SELECT DISTINCT canonical_id, canonical_label FROM paper_term_hits "
        "WHERE paper_id=? AND (lower(canonical_label) LIKE ? OR lower(surface) LIKE ?)",
        (paper_id, like, like)).fetchall()
    if not canon:
        return {"tool": "get_citation_context", "paper_id": paper_id,
                "error": f"{term!r} doesn't ground in this paper — "
                         "see get_paper's top_backbone_terms"}
    ids = [r["canonical_id"] for r in canon]
    occs = c.execute(
        f"""SELECT o.node_id, o.char_start, s.number, s.title AS sec_title, s.role
            FROM paper_term_occurrences o
            JOIN paper_sections s ON s.node_id = o.node_id
            WHERE o.paper_id=? AND o.canonical_id IN ({','.join('?' * len(ids))})
            ORDER BY o.node_id, o.char_start""",
        [paper_id] + ids).fetchall()
    with_cite, without_cite = [], []
    seen = set()
    for o in occs:
        near = [m for m in mentions
                if m["node_id"] == o["node_id"]
                and m["sent_start"] <= o["char_start"] < m["sent_end"]]
        sec = f"{o['number'] or '·'} {o['sec_title']}"
        if near:
            key = (o["node_id"], near[0]["sent_start"])
            if key in seen:
                continue
            seen.add(key)
            with_cite.append({"section": sec, "role": o["role"],
                              "sentence": near[0]["sentence"],
                              "citations": [_cite(m) for m in near]})
        elif len(without_cite) < 10:
            node_text = c.execute("SELECT text FROM paper_nodes WHERE id=?",
                                  (o["node_id"],)).fetchone()["text"]
            sent = _sentence_at(node_text, o["char_start"])
            if not any(w["sentence"] == sent for w in without_cite):
                without_cite.append({"section": sec, "role": o["role"],
                                     "sentence": sent})
    return {"tool": "get_citation_context", "paper_id": paper_id,
            "term": [r["canonical_label"] for r in canon],
            "cited_alongside": with_cite,
            "other_mentions": without_cite}


@mcp.tool()
def get_paper_context(paper_id: str, term: str = "",
                      limit_terms: int = 8, per_term: int = 3) -> dict:
    """
    The paper → textbook bridge. For a paper's backbone concepts (its top
    grounded terms, or one concept via `term`): where the paper uses each
    concept, and where the textbooks explain it — book, page, section, and
    the explanatory passage. A paper's assumed vocabulary becomes teachable
    context with citable addresses. Chain deeper with
    get_term_explanations(term_id) for any explanation's full passage list.
    """
    conns()
    changed = _generation_error()
    if changed:
        return {"tool": "get_paper_context", "paper_id": paper_id, **changed}
    pc = papers_conn()
    mc = master_conn()
    if pc is None or mc is None:
        return {"tool": "get_paper_context",
                "error": "papers.db or master.db not found"}
    if pc.execute("SELECT 1 FROM papers WHERE id=?", (paper_id,)).fetchone() is None:
        return {"tool": "get_paper_context", "error": f"no paper {paper_id!r}"}

    if term:
        like = f"%{term.lower()}%"
        canon = pc.execute(
            "SELECT canonical_id, canonical_label, sum(hits) AS hits "
            "FROM paper_term_hits WHERE paper_id=? "
            "AND (lower(canonical_label) LIKE ? OR lower(surface) LIKE ?) "
            "GROUP BY canonical_id, canonical_label ORDER BY hits DESC",
            (paper_id, like, like)).fetchall()
        if not canon:
            return {"tool": "get_paper_context", "paper_id": paper_id,
                    "error": f"{term!r} doesn't ground in this paper — "
                             "see get_paper's top_backbone_terms"}
    else:
        canon = pc.execute(
            "SELECT canonical_id, canonical_label, sum(hits) AS hits "
            "FROM paper_term_hits WHERE paper_id=? "
            "GROUP BY canonical_id, canonical_label "
            "ORDER BY hits DESC LIMIT ?", (paper_id, limit_terms)).fetchall()
        if not canon:
            return {"tool": "get_paper_context", "paper_id": paper_id,
                    "error": "no backbone grounding — run papers/lexicon_hits.py"}

    contexts, unexplained = [], []
    for r in canon:
        where = [
            (f"{s['number']} {s['title']}" if s["number"]
             else s["title"] or f"page {s['page']}")
            for s in pc.execute(
                """SELECT DISTINCT ps.number, ps.title, n.page
                   FROM paper_term_hits h
                   JOIN paper_nodes n ON n.id = h.node_id
                   LEFT JOIN paper_sections ps ON ps.node_id = h.node_id
                   WHERE h.paper_id=? AND h.canonical_id=?
                   ORDER BY n.ordinal""", (paper_id, r["canonical_id"]))
        ]
        rows = [dict(x) for x in mc.execute(
            "SELECT id, book_id, node_id, page, section_number, section_title, kind "
            "FROM canonical_explanations WHERE canonical_id=? "
            "ORDER BY book_id, page LIMIT 60", (r["canonical_id"],)).fetchall()]
        # round-robin across books so one book can't crowd out the others
        by_book: dict[str, list] = {}
        for e in rows:
            by_book.setdefault(e["book_id"], []).append(e)
        picked = []
        while len(picked) < per_term and any(by_book.values()):
            for k in list(by_book):
                if by_book[k] and len(picked) < per_term:
                    picked.append(by_book[k].pop(0))
        if not picked:
            unexplained.append(r["canonical_label"])
            continue
        # passage text now lives in the book DBs — fetch for the picked rows
        _fill_passage_text(picked)
        contexts.append({
            "term": r["canonical_label"],
            "paper_hits": r["hits"],
            "paper_locations": where[:8],
            "explanations": [
                {"book": e["book_id"], "page": e["page"],
                 "section": (f"{e['section_number'] or ''} "
                             f"{e['section_title'] or ''}").strip() or None,
                 "kind": e["kind"],
                 "term_id": e["id"].rsplit(":", 1)[0],
                 "text": (e["text"] or e["snippet"] or "")[:900]}
                for e in picked],
        })
    return {"tool": "get_paper_context", "paper_id": paper_id,
            "contexts": contexts,
            "grounded_but_unexplained": unexplained}


# ── entrypoint ────────────────────────────────────────────────────────────────

def main() -> None:
    _discover()
    log.info("Textbook KG MCP server starting on %s:%d  (%d books)", HOST, PORT, len(_conns))
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
