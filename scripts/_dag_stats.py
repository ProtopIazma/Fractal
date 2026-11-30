# ==============================================================================
# ФАЙЛ: _dag_stats.py
# НАЗНАЧЕНИЕ: Замер DAG WordNet (multi-parent).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Быстрый замер: насколько WordNet — DAG, а не дерево (multi-hypernym)."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.ontology_io import load_wordnet, single_parent  # noqa: E402

onto = load_wordnet(os.path.join(ROOT, "data", "wordnet"))
n_decl = [len(ps) for ps in onto.parents.values()]
n = onto.n_nodes
multi = sum(1 for x in n_decl if x > 1)
edges_all = sum(n_decl)
sp = single_parent(onto.parents)                      # считать ОДИН раз (было O(n*E))
edges_tree = sum(1 for c in sp if sp[c] is not None)
hist: dict = {}
for x in n_decl:
    hist[x] = hist.get(x, 0) + 1
lines = [
    f"FULL WordNet nouns: nodes={n}",
    f"  nodes with >1 hypernym : {multi} ({100*multi/n:.2f}%)",
    f"  max hypernyms          : {max(n_decl)}",
    f"  is-a edges (all)       : {edges_all}",
    f"  is-a edges (single par): {edges_tree}",
    f"  dropped by single_parent:{edges_all - edges_tree} "
    f"({100*(edges_all-edges_tree)/max(edges_all,1):.2f}%)",
    f"  parent-count histogram : {dict(sorted(hist.items()))}",
]
out_dir = os.path.join(ROOT, "results", "stage4")
os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, "dag_stats.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))
