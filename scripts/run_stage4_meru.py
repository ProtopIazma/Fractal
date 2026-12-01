# ==============================================================================
# ФАЙЛ: run_stage4_meru.py
# НАЗНАЧЕНИЕ: MERU-конусы (DAG) vs Poincaré vs Беркович.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — MERU-конусы (DAG) vs Poincaré vs Беркович: link-prediction на WordNet-подграфе.

MERU обрабатывает частичный порядок (DAG) напрямую; сравниваем с Poincaré и Беркович-энкодером.
Оценка — link-prediction MRR на отложенных is-a рёбрах (кандидаты — уровень depth-1 по дереву).

ЧЕСТНОЕ сравнение — **только при равной информации** (см. docs/EVALUATION.md §5):
  * train-рёбра: `meru(dag)` vs `poincare`;
  * полный граф (oracle): `meru_oracle` vs `berk_oracle` vs `poincare_oracle`.
`berk_oracle` обучается на **полном** графе, поэтому с `meru(dag)`/`poincare` (train) сравнивать
его нельзя — именно для этого добавлены oracle-контрпартнёры.

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\run_stage4_meru.py --limit 1000 --epochs 40
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import stage4_eval as ev                                      # noqa: E402
from src.baselines import PoincareEmbedding                           # noqa: E402
from src.berkovich_encoder import BerkovichEncoder                    # noqa: E402
from src.meru import MERUEmbedding                                    # noqa: E402
from src.ontology_io import Ontology, load_wordnet, single_parent     # noqa: E402
from src.padic_object import build_padic_tree                         # noqa: E402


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
    ap.add_argument("--root", default="animal")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    onto = load_wordnet(args.data_dir)
    sp = single_parent(onto.parents)
    child_of_parent: dict = {}
    for c, p in sp.items():
        if p is not None:
            child_of_parent.setdefault(p, []).append(c)
    roots = [n for n in onto.node_ids if sp.get(n) is None]
    if args.root in sp:
        root = args.root
    else:
        key = args.root.lower()
        cands = sorted(n for n in onto.node_ids
                       if any(key in w for w in onto.labels.get(n, ())))
        root = cands[0] if cands else (roots[0] if roots else onto.node_ids[0])
    nodes = bfs_subgraph(child_of_parent, root, args.limit)
    index = {nid: i for i, nid in enumerate(nodes)}
    sub = Ontology(name="sub", node_ids=tuple(nodes),
                   labels={nid: onto.labels.get(nid, ()) for nid in nodes},
                   parents={nid: tuple(p for p in [sp.get(nid)] if p in index) for nid in nodes})
    t = build_padic_tree(sub, synthetic_root=False)
    n = t.n_nodes
    tree_edges = t.edges()
    dag_edges = sorted({(index[nid], index[p]) for nid in nodes
                        for p in onto.parents.get(nid, ()) if p in index})
    depth, _ = ev.depths(n, tree_edges)
    _, by_depth = ev.nodes_by_depth(n, tree_edges)
    G = ev.graph_dist_matrix(n, dag_edges)
    dim = max(2, t.max_depth)
    print(f"root={root} nodes={n} tree_edges={len(tree_edges)} dag_edges={len(dag_edges)} "
          f"q={t.q} dim={dim}")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(dag_edges))
    n_held = max(1, int(0.2 * len(dag_edges)))
    held = [dag_edges[i] for i in perm[:n_held]]
    train = [dag_edges[i] for i in perm[n_held:]]
    cand_of = lambda c: ev.parent_level_candidates(c, depth, by_depth)     # noqa: E731

    results: dict = {}

    def run(name, d_fn):
        ranks = ev.link_prediction(d_fn, held, cand_of)
        results[name] = (ev.mrr(ranks), ev.hits_at_k(ranks, 1), ev.hits_at_k(ranks, 10))
        print(f"{name:12s} MRR={results[name][0]:.4f} H@1={results[name][1]:.3f} "
              f"H@10={results[name][2]:.3f}")

    r2 = np.random.default_rng(args.seed + 1)
    M = r2.random((n, n)); M = (M + M.T) / 2.0; np.fill_diagonal(M, 0.0)
    run("random", lambda i, j: float(M[int(i), int(j)]))

    t0 = time.time()
    pn = PoincareEmbedding(n, dim=dim, seed=args.seed)
    pn.fit(train, negatives=10, epochs=args.epochs, lr=0.1, seed=args.seed)
    run("poincare", lambda i, j: pn.distance(int(i), int(j)))
    print(f"  (poincare {time.time()-t0:.1f}s)")

    t0 = time.time()
    mr = MERUEmbedding(n, dim=dim, seed=args.seed)
    mr.fit(train, negatives=10, epochs=max(args.epochs, 80), lr=0.05, seed=args.seed)
    run("meru(dag)", mr.dist_fn())
    print(f"  (meru {time.time()-t0:.1f}s)")

    # --- oracle-контрпартнёры: та же модель, но на ПОЛНОМ графе (равная информация с berk_oracle) ---
    t0 = time.time()
    pn_or = PoincareEmbedding(n, dim=dim, seed=args.seed)
    pn_or.fit(dag_edges, negatives=10, epochs=args.epochs, lr=0.1, seed=args.seed)
    run("poincare_ora", lambda i, j: pn_or.distance(int(i), int(j)))
    print(f"  (poincare_oracle {time.time()-t0:.1f}s)")

    t0 = time.time()
    mr_or = MERUEmbedding(n, dim=dim, seed=args.seed)
    mr_or.fit(dag_edges, negatives=10, epochs=max(args.epochs, 80), lr=0.05, seed=args.seed)
    run("meru_oracle", mr_or.dist_fn())
    print(f"  (meru_oracle {time.time()-t0:.1f}s)")

    iu = np.triu_indices(n, 1)
    pairs = np.stack([iu[0], iu[1]], axis=1)
    T = G[pairs[:, 0], pairs[:, 1]]
    t0 = time.time()
    enc = BerkovichEncoder(n, dim=dim, q=t.q, seed=args.seed)
    enc.fit(pairs, T, epochs=args.epochs, lr=0.05, batch=2048, seed=args.seed)
    run("berk_oracle", enc.dist_fn())
    print(f"  (berk {time.time()-t0:.1f}s)")

    fair = [
        ("train-информация", "meru(dag)", "poincare"),
        ("полный граф", "meru_oracle", "berk_oracle"),
        ("полный граф", "meru_oracle", "poincare_ora"),
    ]
    verdicts = [f"[fair] {info:16s} {a:12s} {results[a][0]:.4f}  vs {b:12s} {results[b][0]:.4f}"
                f"  (d={results[a][0]-results[b][0]:+.4f})"
                for info, a, b in fair if a in results and b in results]
    for ln in verdicts:
        print(ln)

    out_dir = os.path.join(ROOT, "results", "stage4")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "meru_report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"root={root} nodes={n} tree_edges={len(tree_edges)} dag_edges={len(dag_edges)} "
                 f"held={n_held} q={t.q} dim={dim} seed={args.seed}\n\n")
        fh.write(f"{'model':12s} {'MRR':>7s} {'H@1':>6s} {'H@10':>6s}\n")
        for name, (m, h1, h10) in results.items():
            fh.write(f"{name:12s} {m:7.4f} {h1:6.3f} {h10:6.3f}\n")
        fh.write("\nСравнения только при равной информации:\n" + "\n".join(verdicts) + "\n")
    print(f"report -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
