# ==============================================================================
# ФАЙЛ: run_stage4_berkovich_dag.py
# НАЗНАЧЕНИЕ: DAG/полисемия: tree- vs dag-цели.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — DAG/полисимия: насколько мульти-гиперонимия (DAG, а не дерево) влияет.

WordNet-nouns почти дерево: узлов с >1 гиперонимом ~2.7%, ``single_parent`` отбрасывает
~2.7% рёбер. Здесь сравниваем fit-цели: **tree** (дистанция от ``single_parent``) против
**dag** (дистанция по всем is-a рёбрам с учётом «шорткатов»), при одинаковом видимом графе
и одинаковой tree-based оценке (link-prediction). Плюс — замер расхождения tree- и dag-дистанций.

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\run_stage4_berkovich_dag.py --limit 1000 --epochs 50
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import stage4_eval as ev                                          # noqa: E402
from src.berkovich_encoder import BerkovichEncoder, build_routes           # noqa: E402
from src.baselines import PoincareEmbedding                                # noqa: E402
from src.ontology_io import Ontology, load_wordnet, single_parent          # noqa: E402
from src.padic_object import build_padic_tree                              # noqa: E402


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
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--route-weight", type=float, default=0.5)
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
        cands = sorted(n for n in onto.node_ids
                       if any(args.root.lower() in w for w in onto.labels.get(n, ())))
        root = cands[0] if cands else (roots[0] if roots else onto.node_ids[0])
    nodes = bfs_subgraph(child_of_parent, root, args.limit)
    index = {nid: i for i, nid in enumerate(nodes)}
    sub = Ontology(name="sub", node_ids=tuple(nodes),
                   labels={nid: onto.labels.get(nid, ()) for nid in nodes},
                   parents={nid: tuple(p for p in [sp.get(nid)] if p in index) for nid in nodes})
    t = build_padic_tree(sub, synthetic_root=False)
    n = t.n_nodes
    tree_edges = t.edges()
    dag_edges = []
    for nid in nodes:
        for p in onto.parents.get(nid, ()):
            if p in index:
                dag_edges.append((index[nid], index[p]))
    dag_edges = sorted(set(dag_edges))
    multi = sum(1 for nid in nodes
                if len([p for p in onto.parents.get(nid, ()) if p in index]) > 1)

    depth, _ = ev.depths(n, tree_edges)
    _, by_depth = ev.nodes_by_depth(n, tree_edges)
    G_tree = ev.graph_dist_matrix(n, tree_edges)
    G_dag = ev.graph_dist_matrix(n, dag_edges)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(dag_edges))
    n_held = max(1, int(0.2 * len(dag_edges)))
    held = [dag_edges[i] for i in perm[:n_held]]
    train_dag = [dag_edges[i] for i in perm[n_held:]]
    cand_of = lambda c: ev.parent_level_candidates(c, depth, by_depth)     # noqa: E731
    mrr_of = lambda d: ev.mrr(ev.link_prediction(d, held, cand_of))        # noqa: E731

    iu = np.triu_indices(n, 1)
    pairs = np.stack([iu[0], iu[1]], axis=1)
    T_tree = G_tree[pairs[:, 0], pairs[:, 1]]
    T_dag = G_dag[pairs[:, 0], pairs[:, 1]]
    routes = build_routes(t, max_candidates=32, seed=args.seed)

    a, b = ev.sample_pairs(n, 3000, seed=args.seed)
    rho_diff = ev.spearman(G_tree[a, b], G_dag[a, b])
    n_diff = int(np.sum(G_tree[a, b] != G_dag[a, b]))

    results: dict = {}

    def run(name, fn):
        results[name] = mrr_of(fn)

    r2 = np.random.default_rng(args.seed + 1)
    M = r2.random((n, n)); M = (M + M.T) / 2.0; np.fill_diagonal(M, 0.0)
    run("random", lambda i, j: float(M[int(i), int(j)]))
    pn = PoincareEmbedding(n, dim=max(2, t.max_depth), seed=args.seed)
    pn.fit(train_dag, negatives=10, epochs=args.epochs, lr=0.1, seed=args.seed)
    run("poincare(dag)", lambda i, j: pn.distance(int(i), int(j)))
    for tag, T in [("berk_tree", T_tree), ("berk_dag", T_dag)]:
        t0 = time.time()
        enc = BerkovichEncoder(n, dim=max(2, t.max_depth), q=t.q, seed=args.seed)
        enc.fit(pairs, T, epochs=args.epochs, lr=args.lr, batch=args.batch, seed=args.seed,
                routes=routes, route_weight=args.route_weight)
        run(tag, enc.dist_fn())
        print(f"  ({tag} {time.time()-t0:.1f}s)")

    lines = [
        f"subgraph root={root} nodes={n} tree_edges={len(tree_edges)} dag_edges={len(dag_edges)} "
        f"multi_parent_nodes={multi} q={t.q}",
        f"[dag] dropped-by-single_parent={len(dag_edges)-len(tree_edges)} "
        f"({100*(len(dag_edges)-len(tree_edges))/len(dag_edges):.2f}%)",
        f"[dag] Spearman(G_tree, G_dag)={rho_diff:+.4f}  differing pairs={n_diff}/{len(a)}",
        "",
        f"{'model':14s} {'MRR':>8s}",
    ]
    for name, mrr in results.items():
        lines.append(f"{name:14s} {mrr:8.4f}")
    out_dir = os.path.join(ROOT, "results", "stage4")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "berkovich_dag_report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"report -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
