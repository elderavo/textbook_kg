"""Smoke tests for the retrieval layer's newer pieces.

These exercise the live per-book / master / embeddings DBs under DB_DIR and are
skipped when those are absent (e.g. CI without the corpus). They guard against
silent regressions in: the stray-DB skip, the figure/table kind filter, the
node-embedding BLOB decode, and the paragraph→concept fusion route.
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import server


def _has_corpus() -> bool:
    return bool(server.conns()) and server.master_conn() is not None


@unittest.skipUnless(_has_corpus(), "textbook corpus not present under DB_DIR")
class RetrievalSmokeTest(unittest.TestCase):
    def test_discovery_is_exactly_the_manifest(self):
        self.assertEqual(list(server.conns()), server._manifest_stems())
        # Every opened DB proves the identity asserted by its manifest stem.
        for bid, c in server.conns().items():
            got = c.execute(
                "SELECT id FROM books LIMIT 1").fetchone()
            self.assertEqual(got["id"], bid)

    def test_list_books_does_not_throw(self):
        r = server.list_books()
        self.assertNotIn("error", r)
        self.assertTrue(r.get("books"))

    def test_primitive_term_canonical_mapping_round_trip(self):
        mapping = server.master_conn().execute(
            "SELECT term_id, canonical_id FROM term_canonical_map LIMIT 1"
        ).fetchone()
        term = server.get_terms(mapping["term_id"])
        self.assertEqual(term["terms"][0]["term_id"], mapping["term_id"])
        self.assertIn("metadata", term["terms"][0])

        canonical = server.get_canonicals(mapping["canonical_id"])
        self.assertEqual(canonical["canonicals"][0]["canonical_id"],
                         mapping["canonical_id"])
        self.assertIn("derived", canonical["canonicals"][0])
        self.assertNotIn("embedding", canonical["canonicals"][0])

        by_term = server.get_term_mappings(term_ids=mapping["term_id"])
        by_canonical = server.get_term_mappings(
            canonical_ids=mapping["canonical_id"])
        self.assertEqual(by_term["mappings"][0]["canonical_id"],
                         mapping["canonical_id"])
        self.assertIn(mapping["term_id"],
                      {row["term_id"] for row in by_canonical["mappings"]})

    def test_explicit_explanation_edge_then_entity_fetch(self):
        sample = None
        for c in server.conns().values():
            sample = c.execute(
                "SELECT src_id AS term_id, dst_id AS node_id FROM graph_edges "
                "WHERE label='indexed_explanation' LIMIT 1"
            ).fetchone()
            if sample is not None:
                break
        if sample is None:
            self.skipTest("corpus has no indexed_explanation edges")
        edges = server.get_term_explanation_edges(sample["term_id"])
        self.assertIn(sample["node_id"], {e["dst_id"] for e in edges["edges"]})
        self.assertTrue(all(e["label"] == "indexed_explanation"
                            for e in edges["edges"]))

        fetched = server.get_explanations(sample["node_id"])
        self.assertEqual(fetched["explanations"][0]["node_id"], sample["node_id"])
        self.assertTrue(fetched["explanations"][0]["text"])
        self.assertIsNotNone(fetched["explanations"][0]["printed_page"])

    def test_page_edges_remain_distinct_from_explanations(self):
        sample = None
        for c in server.conns().values():
            sample = c.execute(
                "SELECT src_id AS term_id FROM graph_edges "
                "WHERE label='indexed_page_ref' LIMIT 1"
            ).fetchone()
            if sample is not None:
                break
        if sample is None:
            self.skipTest("corpus has no indexed_page_ref edges")
        result = server.get_term_page_edges(sample["term_id"])
        self.assertTrue(result["edges"])
        self.assertTrue(all(e["label"] == "indexed_page_ref"
                            and e["dst_type"] == "page"
                            for e in result["edges"]))

    def test_search_explanations_is_direct_passage_search(self):
        result = server.search_explanations(
            "red black tree rotation", mode="lexical", limit=10)
        self.assertEqual(result["mode"], "lexical")
        self.assertTrue(result["explanations"])
        self.assertTrue(all("node_id" in row and "text" in row
                            for row in result["explanations"]))

    def test_search_paragraphs_excludes_figures_and_tables(self):
        r = server.search_paragraphs("red black tree rotation", limit=20)
        kinds = {p["kind"] for p in r["paragraphs"]}
        self.assertFalse(kinds & {"figure", "table"},
                         f"figure/table leaked into results: {kinds}")
        self.assertTrue(all(p["page"] is not None for p in r["paragraphs"]))

    def test_node_embedding_matrix_decodes(self):
        ids, mat = server._node_emb_matrix()
        if not ids:
            self.skipTest("embeddings.db empty or absent")
        self.assertEqual(mat.shape[0], len(ids))
        self.assertEqual(mat.shape[1], 768)  # nomic dim
        embedded = set(ids)
        self.assertTrue(all(server._book_of(nid) in server.conns() for nid in ids))
        for bid, c in server.conns().items():
            invalid = {r["id"] for r in c.execute(
                f"SELECT id FROM document_nodes WHERE kind NOT IN {server._PROSE_KINDS_SQL}"
            )}
            self.assertFalse(embedded & invalid, f"non-prose embedding leaked from {bid}")

    def test_get_content_deduplicates_projected_nodes(self):
        row = server.master_conn().execute(
            "SELECT canonical_id FROM canonical_explanations "
            "GROUP BY canonical_id,book_id,node_id HAVING count(*) > 1 LIMIT 1"
        ).fetchone()
        if row is None:
            self.skipTest("master has no duplicate projections")
        r = server.get_content(row["canonical_id"], max_passages_per_concept=50,
                               context_neighbors=0)
        passages = r["concepts"][0]["passages"]
        keys = [(p["book_id"], p["node_id"]) for p in passages]
        self.assertEqual(len(keys), len(set(keys)))

    def test_explicit_label_evidence_beats_gloss_neighbours(self):
        old_sem = server._semantic_ranked
        old_para = server._semantic_paragraph_concepts
        try:
            server._semantic_ranked = lambda query, limit, book_id=None: ([], {}, False)
            server._semantic_paragraph_concepts = lambda query, limit, book_id=None: []
            cases = [
                ("What does Euler's formula say for planar graphs?", "graphtheory", "formula"),
                ("What is a residual network and how is residual capacity computed?",
                 "clrs4", "residual"),
            ]
            for query, book_id, expected in cases:
                with self.subTest(query=query):
                    result = server.search_concepts(query, limit=5, book_id=book_id)
                    self.assertIn(expected, result["results"][0]["label"].lower())
                    self.assertGreater(result["results"][0]["n_scoped_passages"], 0)
        finally:
            server._semantic_ranked = old_sem
            server._semantic_paragraph_concepts = old_para

    def test_paragraph_tier_reaches_concepts(self):
        # Runs only when the embed box answers; otherwise the tier is empty by
        # design and there is nothing to assert.
        if server._embed_query("halting") is None:
            self.skipTest("embed endpoint unavailable")
        cids = server._semantic_paragraph_concepts("halting", limit=10)
        self.assertIsInstance(cids, list)


class RetrievalUnitTest(unittest.TestCase):
    def test_possessive_does_not_create_single_s_token(self):
        self.assertEqual(server._content_tokens("Dijkstra's algorithm"),
                         ["dijkstra", "algorithm"])
        self.assertEqual(server._content_tokens("Euler’s formula"),
                         ["euler", "formula"])

    def test_paragraph_query_uses_nomic_query_prefix(self):
        seen = []
        old = server._embed_query_uncached
        try:
            server._query_emb_cache.clear()
            server._embed_query_uncached = lambda text: seen.append(text) or None
            server._embed_query("residual network", prefix="search_query: ")
        finally:
            server._embed_query_uncached = old
            server._query_emb_cache.clear()
        self.assertEqual(seen, ["search_query: residual network"])

    def test_generation_change_fails_closed(self):
        old = server._source_snapshot
        try:
            with TemporaryDirectory() as td:
                p = Path(td) / "book.db"
                p.write_text("v1")
                server._source_snapshot = {p: server._file_signature(p)}
                self.assertIsNone(server._generation_error())
                p.write_text("version two")
                err = server._generation_error()
                self.assertIn("restart", err["error"])
                self.assertEqual(err["changed_files"], [str(p)])
        finally:
            server._source_snapshot = old

    def test_search_explanations_rejects_unknown_mode(self):
        result = server.search_explanations("trees", mode="magic")
        self.assertIn("mode must be", result["error"])


if __name__ == "__main__":
    unittest.main()
