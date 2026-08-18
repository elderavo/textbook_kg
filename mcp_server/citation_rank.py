"""Deterministic Personalized PageRank over papers.db citation edges."""

from __future__ import annotations

import re
import sqlite3
from collections import defaultdict


_TITLE_NORM = re.compile(r"[^a-z0-9]+")


def _title_key(title: str | None) -> str | None:
    normalized = _TITLE_NORM.sub("-", (title or "").lower()).strip("-")
    return f"ti:{normalized}" if normalized else None


def _paper_key(row: sqlite3.Row) -> str:
    if row["openalex_id"]:
        return f"openalex:{row['openalex_id']}"
    if row["doi"]:
        return f"doi:{row['doi'].lower()}"
    if row["s2_id"]:
        return f"s2:{row['s2_id']}"
    return _title_key(row["title"]) or f"paper:{row['id']}"


def rank_citations(
    con: sqlite3.Connection,
    seed_paper_ids: list[str],
    *,
    direction: str = "backward",
    restart_probability: float = 0.15,
    limit: int = 25,
    include_seeds: bool = False,
    tolerance: float = 1e-12,
    max_iterations: int = 200,
) -> dict:
    """Rank works by proximity to seeds using only observed citation edges.

    ``backward`` follows references, ``forward`` follows citing works, and
    ``both`` treats citations as bidirectional. External citation targets are
    discovered frontier nodes; held papers are ingested, and ``expanded`` says
    whether their own reference list is present.
    """
    if direction not in {"backward", "forward", "both"}:
        raise ValueError("direction must be 'backward', 'forward', or 'both'")
    if not 0.0 < restart_probability < 1.0:
        raise ValueError("restart_probability must be between 0 and 1")
    if not seed_paper_ids:
        raise ValueError("at least one seed paper id is required")

    con.row_factory = sqlite3.Row
    paper_rows = con.execute("SELECT * FROM papers ORDER BY id").fetchall()
    papers = {row["id"]: row for row in paper_rows}
    missing = sorted(set(seed_paper_ids) - papers.keys())
    if missing:
        raise ValueError(f"unknown seed paper ids: {', '.join(missing)}")

    key_by_paper = {pid: _paper_key(row) for pid, row in papers.items()}
    metadata: dict[str, dict] = {
        key_by_paper[pid]: {
            "paper_id": pid,
            "title": row["title"],
            "year": row["year"],
            "doi": row["doi"],
            "openalex_id": row["openalex_id"],
            "state": "ingested",
        }
        for pid, row in papers.items()
    }
    outgoing: dict[str, set[str]] = defaultdict(set)
    expanded_papers: set[str] = set()

    for row in con.execute("SELECT * FROM citations ORDER BY src_paper_id, ordinal"):
        src = key_by_paper.get(row["src_paper_id"])
        if not src:
            continue
        dst = (key_by_paper.get(row["dst_paper_id"])
               if row["dst_paper_id"] else row["dst_key"])
        if not dst:
            continue
        expanded_papers.add(row["src_paper_id"])
        metadata.setdefault(dst, {
            "paper_id": None,
            "title": row["dst_title"],
            "year": row["dst_year"],
            "doi": row["dst_doi"],
            "openalex_id": row["dst_openalex_id"],
            "state": "discovered",
        })
        if direction in {"backward", "both"}:
            outgoing[src].add(dst)
        if direction in {"forward", "both"}:
            outgoing[dst].add(src)

    nodes = set(metadata)
    for src, targets in outgoing.items():
        nodes.add(src)
        nodes.update(targets)
    seeds = {key_by_paper[pid] for pid in seed_paper_ids}
    seed_weight = 1.0 / len(seeds)
    personalization = {node: (seed_weight if node in seeds else 0.0) for node in nodes}
    scores = dict(personalization)
    damping = 1.0 - restart_probability

    converged = False
    delta = 0.0
    for iteration in range(1, max_iterations + 1):
        updated = {node: restart_probability * personalization[node] for node in nodes}
        dangling = 0.0
        for node, score in scores.items():
            targets = outgoing.get(node)
            if targets:
                share = damping * score / len(targets)
                for target in targets:
                    updated[target] += share
            else:
                dangling += damping * score
        if dangling:
            for seed in seeds:
                updated[seed] += dangling * seed_weight
        delta = sum(abs(updated[node] - scores[node]) for node in nodes)
        scores = updated
        if delta <= tolerance:
            converged = True
            break

    ranked = []
    for key, score in sorted(scores.items(), key=lambda item: (-item[1], item[0])):
        if score <= 0 or (not include_seeds and key in seeds):
            continue
        item = dict(metadata[key])
        item.update({
            "work_key": key,
            "score": score,
            "expanded": item["paper_id"] in expanded_papers if item["paper_id"] else False,
            "is_seed": key in seeds,
        })
        ranked.append(item)

    frontier_mass = sum(
        score for key, score in scores.items()
        if metadata[key]["state"] == "discovered"
    )
    return {
        "seed_paper_ids": seed_paper_ids,
        "direction": direction,
        "restart_probability": restart_probability,
        "graph": {
            "works": len(nodes),
            "edges": sum(len(targets) for targets in outgoing.values()),
            "ingested": len(papers),
            "expanded": len(expanded_papers),
            "discovered": sum(m["state"] == "discovered" for m in metadata.values()),
        },
        "convergence": {
            "converged": converged,
            "iterations": iteration,
            "l1_delta": delta,
        },
        "frontier_mass": frontier_mass,
        "results": ranked[:max(1, limit)],
    }
