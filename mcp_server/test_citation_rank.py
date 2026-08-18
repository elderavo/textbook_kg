import sqlite3
import unittest

from citation_rank import rank_citations


SCHEMA = """
CREATE TABLE papers (
  id TEXT PRIMARY KEY, title TEXT, year INTEGER, doi TEXT, s2_id TEXT,
  openalex_id TEXT
);
CREATE TABLE citations (
  src_paper_id TEXT, ordinal INTEGER, dst_paper_id TEXT, dst_doi TEXT,
  dst_title TEXT, dst_year INTEGER, dst_s2_id TEXT, dst_openalex_id TEXT,
  dst_key TEXT, source TEXT
);
"""


class CitationRankTest(unittest.TestCase):
    def setUp(self):
        self.con = sqlite3.connect(":memory:")
        self.con.executescript(SCHEMA)
        self.con.executemany(
            "INSERT INTO papers VALUES (?,?,?,?,?,?)",
            [
                ("root", "Root", 2020, None, None, "W1"),
                ("prior", "Prior", 2010, None, None, "W2"),
            ],
        )
        self.con.executemany(
            "INSERT INTO citations VALUES (?,?,?,?,?,?,?,?,?,?)",
            [
                ("root", 0, "prior", None, "Prior", 2010, None, "W2",
                 "openalex:W2", "openalex"),
                ("root", 1, None, None, "External", 2005, None, "W3",
                 "openalex:W3", "openalex"),
            ],
        )

    def test_backward_rank_and_states(self):
        result = rank_citations(self.con, ["root"], limit=10)
        by_key = {row["work_key"]: row for row in result["results"]}
        self.assertEqual(by_key["openalex:W2"]["state"], "ingested")
        self.assertEqual(by_key["openalex:W3"]["state"], "discovered")
        self.assertGreater(result["frontier_mass"], 0)
        self.assertTrue(result["convergence"]["converged"])

    def test_rejects_unknown_seed(self):
        with self.assertRaisesRegex(ValueError, "unknown seed"):
            rank_citations(self.con, ["missing"])


if __name__ == "__main__":
    unittest.main()
