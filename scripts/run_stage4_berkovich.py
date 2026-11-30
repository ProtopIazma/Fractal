# ==============================================================================
# ФАЙЛ: run_stage4_berkovich.py
# НАЗНАЧЕНИЕ: Сравнение: random/poincare/padic/berk (онтология-цель, routing).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — энкодер Берковича (онтология как цель + континуум тип-2/3) vs baselines (K3).

Сравнивает на WordNet-подграфе:
  * ``berkovich``  — BerkovichEncoder: фит путевой метрики d_B к граф-дистанции
    онтологии (targets из обучающего графа), уровень ℓ ∈ R (непрерывный);
  * ``poincare``   — Poincaré-эмбеддинги (главный конкурент);
  * ``padic``      — прежний p-адический энкодер (A1/L1, soft-d contrastive);
  * ``random``     — контроль.

Метрики: K1 (link-prediction MRR / Hits@k), K2 (Spearman(d, graph-dist)).

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\run_stage4_berkovich.py --limit 1500 --epochs 60
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import stage4_eval as ev                                  # noqa: E402
from src.berkovich_encoder import BerkovichEncoder, build_routes   # noqa: E402
from src.baselines import PoincareEmbedding                        # noqa: E402
from src.ontology_io import Ontology, load_wordnet, single_parent  # noqa: E402
from src.padic_encoder import PadicEncoder                         # noqa: E402
from src.padic_object import build_padic_tree                      # noqa: E402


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
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--pairs", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--route-weight", type=float, default=0.0,
                    help="вес prefix/routing-CE (0 = только фит дистанции)")
    ap.add_argument("--max-cand", type=int, default=32,
                    help="макс. кандидатов (братьев) на ветвление в routing-CE")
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
    t = build_padic_tree(sub)
    n = t.n_nodes
    edges = t.edges()
    depth, _ = ev.depths(n, edges)
    _, by_depth = ev.nodes_by_depth(n, edges)
    G = ev.graph_dist_matrix(n, edges)
    print(f"subgraph root={root} nodes={n} edges={len(edges)} q={t.q} max_depth={t.max_depth}")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(edges))
    n_held = max(1, int(0.2 * len(edges)))
    held = [edges[i] for i in perm[:n_held]]
    train = [edges[i] for i in perm[n_held:]]
    cand_of = lambda c: ev.parent_level_candidates(c, depth, by_depth)   # noqa: E731

    results = {}

    def evaluate(name, d_fn):
        ranks = ev.link_prediction(d_fn, held, cand_of)
        rho = ev.spearman_dp_graph(d_fn, n, G, m=2000, seed=args.seed)
        results[name] = (ev.mrr(ranks), ev.hits_at_k(ranks, 1),
                         ev.hits_at_k(ranks, 10), rho, len(ranks))
        print(f"{name:12s} MRR={results[name][0]:.4f} H@1={results[name][1]:.3f} "
              f"H@10={results[name][2]:.3f} rho={results[name][3]:+.3f}")

    # baselines
    r2 = np.random.default_rng(args.seed + 1)
    M = r2.random((n, n)); M = (M + M.T) / 2.0; np.fill_diagonal(M, 0.0)
    evaluate("random", lambda i, j: float(M[int(i), int(j)]))
    t0 = time.time()
    pn = PoincareEmbedding(n, dim=max(2, t.max_depth), seed=args.seed)
    pn.fit(train, negatives=10, epochs=args.epochs, lr=0.1, seed=args.seed)
    evaluate("poincare", lambda i, j: pn.distance(int(i), int(j)))
    print(f"  (poincare {time.time() - t0:.1f}s)")
    t0 = time.time()
    flat = PadicEncoder(n, dim=max(2, t.max_depth), q=2, seed=args.seed)
    flat.fit(train, negatives=10, epochs=args.epochs, lr=0.05, seed=args.seed)
    evaluate("padic", flat.dist_fn())
    print(f"  (padic {time.time() - t0:.1f}s)")

    # berkovich (онтология как цель + континуум): полное дерево и видимый граф
    iu = np.triu_indices(n, 1)
    a, b = iu[0], iu[1]
    if args.pairs > 0 and args.pairs < a.size:
        sel = rng.choice(a.size, size=args.pairs, replace=False)
        a, b = a[sel], b[sel]
    full_t = G[a, b]                                     # ontology-as-target (полная)
    vis_G = ev.graph_dist_matrix(n, train)
    vis_t = vis_G[a, b]                                  # без утечки (видимый граф)
    vis_ok = np.isfinite(vis_t)
    routes = (build_routes(t, max_candidates=args.max_cand, seed=args.seed)
              if args.route_weight > 0 else None)
    for tag, tt, keep in [("berk_oracle", full_t, np.ones_like(vis_ok, dtype=bool)),
                          ("berk_visib", vis_t, vis_ok)]:
        pr = np.stack([a[keep], b[keep]], axis=1)
        tg = tt[keep]
        t0 = time.time()
        enc = BerkovichEncoder(n, dim=max(2, t.max_depth), q=t.q, seed=args.seed)
        enc.fit(pr, tg, epochs=args.epochs, lr=args.lr, batch=args.batch, seed=args.seed)
        evaluate(tag, enc.dist_fn())
        print(f"  ({tag} {time.time() - t0:.1f}s pairs={len(pr)} "
              f"loss {enc.loss_history_[0]:.2f}->{enc.loss_history_[-1]:.3f})")
        if routes is not None:
            t0 = time.time()
            enc2 = BerkovichEncoder(n, dim=max(2, t.max_depth), q=t.q, seed=args.seed)
            enc2.fit(pr, tg, epochs=args.epochs, lr=args.lr, batch=args.batch, seed=args.seed,
                     routes=routes, route_weight=args.route_weight)
            evaluate(tag + "+rt", enc2.dist_fn())
            print(f"  ({tag}+rt {time.time() - t0:.1f}s loss "
                  f"{enc2.loss_history_[0]:.2f}->{enc2.loss_history_[-1]:.3f})")

    out_dir = os.path.join(ROOT, "results", "stage4")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "berkovich_report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"subgraph root={root} nodes={n} edges={len(edges)} held={n_held} "
                 f"q={t.q} max_depth={t.max_depth}\n")
        fh.write(f"config: limit={args.limit} epochs={args.epochs} pairs={args.pairs} "
                 f"lr={args.lr} batch={args.batch} seed={args.seed}\n\n")
        fh.write(f"{'model':12s} {'MRR':>7s} {'H@1':>6s} {'H@10':>6s} {'rho':>7s}\n")
        for name, (mrr, h1, h10, rho, _) in results.items():
            fh.write(f"{name:12s} {mrr:7.4f} {h1:6.3f} {h10:6.3f} {rho:+7.3f}\n")
    print(f"report -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
