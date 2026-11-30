# ==============================================================================
# ФАЙЛ: _ru_stats.py
# НАЗНАЧЕНИЕ: Замер RuWordNet (корни/глубины).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Быстрый замер RuWordNet (существительные): корни и глубина поддерева (BFS)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.ontology_io import load_ruwordnet, single_parent  # noqa: E402

onto = load_ruwordnet(os.path.join(ROOT, "data", "ruwordnet", "ruwordnet.db"),
                      pos_marker="N")
sp = single_parent(onto.parents)
child_of_parent: dict = {}
for c, p in sp.items():
    if p is not None:
        child_of_parent.setdefault(p, []).append(c)
roots = [n for n in onto.node_ids if sp.get(n) is None]


def bfs(root, limit):
    order, seen, dep = [root], {root}, {root: 0}
    i = 0
    while i < len(order) and len(order) < limit:
        u = order[i]
        i += 1
        for c in child_of_parent.get(u, ()):
            if c not in seen:
                seen.add(c)
                dep[c] = dep[u] + 1
                order.append(c)
    return len(order), max(dep.values())


top = []
for r in roots:
    cc = len(child_of_parent.get(r, ()))
    if cc >= 5:
        sz, dp = bfs(r, 4000)
        top.append((dp, sz, r, cc, onto.labels.get(r)))
top.sort(reverse=True)
lines = [f"RuWordNet(nouns): nodes={onto.n_nodes} "
         f"edges={sum(len(v) for v in onto.parents.values())} roots={len(roots)}",
         "top roots by (subtree depth, size):"]
for dp, sz, r, cc, lab in top[:12]:
    lines.append(f"  root {r} depth={dp} size<={sz} children={cc} labels={lab}")
out = os.path.join(ROOT, "results", "stage4", "ru_stats.txt")
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))
