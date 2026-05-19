"""
kg.py — Query the knowledge graph extracted by extract.py.

Examples this enables that pure vector RAG cannot:
  - most_common_methods()       : top methods across the corpus
  - papers_using_method(...)    : all papers using a given method
  - papers_using_methods(...)   : papers using ALL of a set of methods
  - method_cooccurrence()       : which methods co-occur in the same papers

These are analytical queries about the corpus as a whole, not retrieval queries
about specific chunks. The KG layer complements RAG; it does not replace it.
"""

import os
import pickle
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import networkx as nx
from dotenv import load_dotenv

from .citation_keys import load_key_map, zot_to_apa

load_dotenv()


def load_graph() -> nx.MultiDiGraph:
    kg_path = Path(os.environ.get("KG_PATH", "./data/kg.pkl"))
    with kg_path.open("rb") as f:
        return pickle.load(f)


def most_common_methods(G: nx.MultiDiGraph, top_n: int = 20) -> list[tuple[str, int]]:
    """Methods ranked by number of papers that use them."""
    c = Counter()
    for n, d in G.nodes(data=True):
        if d.get("type") == "method":
            c[d.get("label", n)] = G.in_degree(n)
    return c.most_common(top_n)


def papers_using_method(G: nx.MultiDiGraph, method_substr: str) -> list[tuple[str, str]]:
    """All papers whose method label contains the given substring (case-insensitive)."""
    method_substr = method_substr.lower()
    method_nodes = [
        n for n, d in G.nodes(data=True)
        if d.get("type") == "method" and method_substr in (d.get("canonical") or d.get("label", "")).lower()
    ]
    out = []
    seen = set()
    for m in method_nodes:
        for u, _v, _k in G.in_edges(m, keys=True):
            if G.nodes[u].get("type") == "paper" and u not in seen:
                seen.add(u)
                out.append((u, G.nodes[u].get("title", "")))
    return out


def method_cooccurrence(G: nx.MultiDiGraph, top_n: int = 15) -> list[tuple[tuple[str, str], int]]:
    """Pairs of methods that appear together in the same paper, ranked by count."""
    paper_methods: dict[str, list[str]] = defaultdict(list)
    for n, d in G.nodes(data=True):
        if d.get("type") != "paper":
            continue
        for _u, v, _k in G.out_edges(n, keys=True):
            if G.nodes[v].get("type") == "method":
                paper_methods[n].append(G.nodes[v].get("label", v))
    pairs = Counter()
    for methods in paper_methods.values():
        for a, b in combinations(sorted(set(methods)), 2):
            pairs[(a, b)] += 1
    return pairs.most_common(top_n)


def methods_per_paper_distribution(G: nx.MultiDiGraph) -> Counter:
    """How many methods does each paper have? Returns a Counter of counts -> num_papers."""
    counts = Counter()
    for n, d in G.nodes(data=True):
        if d.get("type") != "paper":
            continue
        m_count = sum(
            1 for _u, v, _k in G.out_edges(n, keys=True)
            if G.nodes[v].get("type") == "method"
        )
        counts[m_count] += 1
    return counts


def main() -> None:
    G = load_graph()
    km = load_key_map()
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"Papers: {sum(1 for _, d in G.nodes(data=True) if d.get('type') == 'paper')}")
    print(f"Methods: {sum(1 for _, d in G.nodes(data=True) if d.get('type') == 'method')}")
    print(f"Datasets: {sum(1 for _, d in G.nodes(data=True) if d.get('type') == 'dataset')}")

    print("\nTop 15 methods across the corpus:")
    for m, c in most_common_methods(G, 15):
        print(f"  {c:3d}  {m}")

    print("\nDistribution of methods per paper:")
    dist = methods_per_paper_distribution(G)
    for k in sorted(dist):
        print(f"  {k} methods: {dist[k]:3d} papers")

    print("\nTop 10 method co-occurrences:")
    for (a, b), c in method_cooccurrence(G, 10):
        print(f"  {c:3d}  {a}  +  {b}")

    print("\nSample: papers using 'survey simulation':")
    for pid, title in papers_using_method(G, "survey simulation")[:8]:
        apa = zot_to_apa(pid, km)
        print(f"  [@{apa}] {title[:70]}")


if __name__ == "__main__":
    main()
