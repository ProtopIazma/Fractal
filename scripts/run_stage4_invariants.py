# ==============================================================================
# ФАЙЛ: run_stage4_invariants.py
# НАЗНАЧЕНИЕ: Инварианты: фрактальность, параллелизм, слияние.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — отчёт по инвариантам (главный критерий): фрактальность, параллелизм, слияние.

  1) структурно: `merge_trees` масштабирует d_p ровно на 1/q (I11);
  2) обучаемо: параллельная тренировка K групп (непересекающиеся поддеревья) + `merge_encoders`
     должна сохранить MRR на held-out vs совместного обучения (точная декомпозиция, I12);
     кросс-групповые d_p = 1 (I11).

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\run_stage4_invariants.py --limit 1200 --epochs 40
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import stage4_eval as ev                                  # noqa: E402
from src.baselines import PoincareEmbedding, poincare_distance     # noqa: E402
from src.ontology_io import Ontology, load_wordnet, single_parent  # noqa: E402
from src.padic_encoder import PadicEncoder, merge_encoders         # noqa: E402
from src.padic_object import build_padic_tree, merge_trees, split_tree  # noqa: E402


def bfs_subgraph(child_of_parent, root, limit):
    order, seen = [root], {root}
    i = 0
    while i < len(order) and len(order) < limit:
        p = order[i]
        i += 1
        for c in child_of_parent.get(p, ()):
            if c not in seen:
                seen.add(c)
                order.append(c)
                if len(order) >= limit:
                    break
    return order


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "wordnet"))
    ap.add_argument("--limit", type=int, default=1200)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--dim", type=int, default=12)
    ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    onto = load_wordnet(args.data_dir)
    sp = single_parent(onto.parents)
    child_of_parent: dict = {}
    for c, p in sp.items():
        if p is not None:
            child_of_parent.setdefault(p, []).append(c)
    roots = [n for n in onto.node_ids if sp.get(n) is None]
    root = roots[0] if roots else onto.node_ids[0]
    nodes = bfs_subgraph(child_of_parent, root, args.limit)
    index = {nid: i for i, nid in enumerate(nodes)}
    n = len(nodes)
    edges = [(index[c], index[sp[c]]) for c in nodes if sp.get(c) in index]
    depths, par = ev.depths(n, edges)
    _, by_depth = ev.nodes_by_depth(n, edges)
    lines = [f"subgraph root={root} nodes={n} edges={len(edges)}"]

    # 1) структурная фрактальность: merge под новый корень -> d_p * 1/q
    sub = Ontology(name="sub", node_ids=tuple(nodes),
                   labels={nid: onto.labels.get(nid, ()) for nid in nodes},
                   parents={nid: tuple(p for p in [sp.get(nid)] if p in index) for nid in nodes})
    t = build_padic_tree(sub)
    m1 = merge_trees([t])
    dev = max(abs(m1.d_p(i + 1, j + 1) - t.d_p(i, j) / t.q)
              for i in range(t.n_nodes) for j in range(i + 1, t.n_nodes))
    lines.append(f"[structural] fractality max|d_p(merged) - d_p/q| = {dev:.2e}  (q={t.q})")

    s2 = split_tree(merge_trees([t]), 0)
    si, ti = s2.index(), t.index()
    ids = list(t.ids)
    dev_split = max(abs(s2.d_p(si[u], si[v]) - t.d_p(ti[u], ti[v]))
                    for i in range(len(ids)) for j in range(i + 1, len(ids))
                    for u, v in [(ids[i], ids[j])])
    lines.append(f"[structural] merge->split round-trip: ids_match={set(s2.ids) == set(t.ids)} "
                 f"max|Δd_p|={dev_split:.2e}")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(edges))
    n_held = max(1, int(0.2 * len(edges)))
    held = [edges[i] for i in perm[:n_held]]
    train = [edges[i] for i in perm[n_held:]]
    cand_of = lambda c: ev.parent_level_candidates(c, depths, by_depth)   # noqa: E731
    mrr_of = lambda d_fn: ev.mrr(ev.link_prediction(d_fn, held, cand_of))  # noqa: E731
    return _report(args, n, par, depths, train, mrr_of, lines)


def _report(args, n, par, depths, train, mrr_of, lines):
    K = max(2, args.groups)
    root_children = [c for c in range(n) if par[c] == 0]
    pos = {c: k for k, c in enumerate(root_children)}

    def depth1(i):
        v = i
        while par[v] != -1 and depths[v] > 1:
            v = par[v]
        return v

    group = {i: (pos.get(depth1(i), 0) % K) for i in range(n)}
    members = [[i for i in range(n) if group[i] == g] for g in range(K)]
    lines.append(f"[parallel] groups={K} sizes={[len(x) for x in members]}")

    encoders = []
    for g in range(K):
        local = {i: k for k, i in enumerate(members[g])}
        le = [(local[a], local[b]) for a, b in train
              if group.get(a) == g and group.get(b) == g]
        enc = PadicEncoder(len(members[g]), dim=args.dim, q=2, seed=args.seed + g)
        enc.fit(le, negatives=5, epochs=args.epochs, lr=0.05, seed=args.seed + g)
        encoders.append(enc)
    merged, msizes = merge_encoders(encoders)
    offs = np.cumsum([0] + list(msizes))
    gmap = {i: int(offs[g]) + k for g in range(K) for k, i in enumerate(members[g])}
    merged_mrr = mrr_of(lambda i, j: merged.hard_distance(gmap[int(i)], gmap[int(j)]))

    joint = PadicEncoder(n, dim=args.dim, q=2, seed=args.seed)
    joint.fit(train, negatives=5, epochs=args.epochs, lr=0.05, seed=args.seed)
    joint_mrr = mrr_of(joint.dist_fn())
    lines.append(f"[padic]    joint MRR={joint_mrr:.4f}  parallel+merge MRR={merged_mrr:.4f}  "
                 f"gap={merged_mrr - joint_mrr:+.4f}")

    # Poincaré: совместное обучение vs параллельная тренировка + слияние "как есть"
    pn_joint = PoincareEmbedding(n, dim=args.dim, seed=args.seed)
    pn_joint.fit(train, negatives=5, epochs=args.epochs, lr=0.1, seed=args.seed)
    pn_joint_mrr = mrr_of(lambda i, j: pn_joint.distance(int(i), int(j)))
    emb = np.zeros((n, args.dim))
    for g in range(K):
        local = {i: k for k, i in enumerate(members[g])}
        le = [(local[a], local[b]) for a, b in train
              if group.get(a) == g and group.get(b) == g]
        e = PoincareEmbedding(len(members[g]), dim=args.dim, seed=args.seed + g)
        e.fit(le, negatives=5, epochs=args.epochs, lr=0.1, seed=args.seed + g)
        for k, i in enumerate(members[g]):
            emb[i] = e.emb[k]
    pn_merge_mrr = mrr_of(lambda i, j: float(poincare_distance(emb[int(i)], emb[int(j)])))
    lines.append(f"[poincare] joint MRR={pn_joint_mrr:.4f}  parallel+copy MRR={pn_merge_mrr:.4f}  "
                 f"gap={pn_merge_mrr - pn_joint_mrr:+.4f}  (слияние без выравнивания)")

    out_dir = os.path.join(ROOT, "results", "stage4")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "invariants_report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"report -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
