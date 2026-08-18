# Textbook retrieval model

The MCP is a read-only interface to stored entities, indexes, and edges. It is
not the teaching workflow. An agent or skill may compare sources, diagnose a
misconception, choose evidence, or conduct a dialectic lesson by composing
these primitives; the MCP does not encode those decisions.

## Stored objects

```text
canonical concept
    |
    +-- term_canonical_map --> source-book term
                                   |
                                   +-- indexed_explanation --> source passage
                                   +-- indexed_page_ref -----> source page
```

- A **source term** is a book's printed-index entry in `terms`.
- A **canonical concept** is a cross-book deduplicated identity in
  `canonical_terms`.
- An **explanation** is a source `document_nodes` row. It remains meaningful
  independently of any term link.
- An **explanation edge** is the evidence that a source term is grounded to a
  passage. It is not interchangeable with a page reference.
- A **page-reference edge** preserves weaker printed-index evidence when no
  explanatory passage was grounded.
- An **embedding** is a regenerable retrieval index over concepts or passages.
  Similarity locates candidates; it does not establish a grounding edge.

`master.db` is a regenerable serving projection. In particular,
`canonical_explanations` caches the path from canonical concept through source
term to explanation; the per-book databases remain the source of truth.

## Primitive MCP surface

| Operation | Purpose |
|---|---|
| `search_terms` | Lexically locate source-book terms. |
| `get_terms` | Fetch source-term records by ID. |
| `search_concepts` | Locate canonical concepts through the available retrieval indexes. |
| `get_canonicals` | Fetch canonical records by ID, without expanding passages. |
| `get_term_mappings` | Traverse canonical-concept/source-term mappings in either direction. |
| `search_explanations` | Search source passages directly, lexically or semantically. |
| `get_explanations` | Fetch source passages by node ID. |
| `get_term_explanation_edges` | Fetch stored source-term-to-passage grounding edges. |
| `get_term_page_edges` | Fetch stored source-term-to-page-reference edges. |

All returned records retain stable IDs and provenance. Search results identify
their retrieval mode and score. Derived fields such as canonical glosses,
deduplication scores, and grounding roles are labeled as derived metadata, not
source facts.

## Compatibility tools

No existing tool is removed. `get_content` and `lookup` are deprecated
convenience workflows because they apply selection policy, child roll-up,
fallback, and multi-step composition. `search_paragraphs`,
`get_term_explanations`, and `get_term_pages` remain compatibility projections
over the primitive entity/edge model.
