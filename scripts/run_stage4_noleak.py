# ==============================================================================
# ФАЙЛ: run_stage4_noleak.py
# НАЗНАЧЕНИЕ: Честный no-leak: routing из видимого графа vs фит.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — no-leak качество: routing-CE из ВИДИМОГО графа (без утечки) + фит.

Проверяет, помогает ли prefix/routing-CE, построенный ТОЛЬКО по обучающим рёбрам (held-out
рёбра не видны), при честной link-prediction. Сравнивает: poincare, berk_visib (только фит),
berk_visib_rt (фит + видимый routing).

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\run_stage4_noleak.py --limit 1000 --epochs 40
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import stage4_eval as ev                                          # noqa: E402
from src.berkovich_encoder import BerkovichEncoder, build_routes_visible   # noqa: E402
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
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--route-weight", type=float, default=0.5)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()

    onto = load_wordnet(args.data_dir)
    sp = single_parent(onto.parents)
    child_of_parent: dict = {}
    for c, p in sp.items():
        if p is not None:
            child_of_parent.setdefault(p, []).append(c)
    roots = [n for n in onto.node_ids if sp.get(n) is None]
    if args.root in sp:
        root_id = args.root
    else:
        key = args.root.lower()
        cands = sorted(n for n in onto.node_ids
                       if any(key in w for w in onto.labels.get(n, ())))
        root_id = cands[0] if cands else (roots[0] if roots else onto.node_ids[0])
    nodes = bfs_subgraph(child_of_parent, root_id, args.limit)
    index = {nid: i for i, nid in enumerate(nodes)}
    sub = Ontology(name="sub", node_ids=tuple(nodes),
                   labels={nid: onto.labels.get(nid, ()) for nid in nodes},
                   parents={nid: tuple(p for p in [sp.get(nid)] if p in index) for nid in nodes})
    t = build_padic_tree(sub, synthetic_root=False)
    n = t.n_nodes
    edges = t.edges()
    depth, by_depth = ev.depths(n, edges)[0], ev.nodes_by_depth(n, edges)[1]
    dim, q = max(2, t.max_depth), t.q
    iu = np.triu_indices(n, 1)
    pairs_all = np.stack([iu[0], iu[1]], axis=1)

    models = ["poincare", "berk_visib", "berk_visib_rt"]
    acc = {m: [] for m in models}
    for seed in [int(s) for s in args.seeds.split(",")]:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(edges))
        n_held = max(1, int(0.2 * len(edges)))
        held = [edges[i] for i in perm[:n_held]]
        train = [edges[i] for i in perm[n_held:]]
        cand_of = lambda c: ev.parent_level_candidates(c, depth, by_depth)   # noqa: E731
        train_G = ev.graph_dist_matrix(n, train)
        Tv = train_G[pairs_all[:, 0], pairs_all[:, 1]]
        fin = np.isfinite(Tv)
        pairs, targets = pairs_all[fin], Tv[fin]
        vis_parent = ev.depths(n, train)[1]
        routes_vis = build_routes_visible(n, vis_parent, max_candidates=32, seed=seed)

        pn = PoincareEmbedding(n, dim=dim, seed=seed)
        pn.fit(train, negatives=10, epochs=args.epochs, lr=0.1, seed=seed)
        acc["poincare"].append(ev.mrr(ev.link_prediction(
            lambda i, j: pn.distance(int(i), int(j)), held, cand_of)))

        for name, rt in [("berk_visib", None), ("berk_visib_rt", routes_vis)]:
            enc = BerkovichEncoder(n, dim=dim, q=q, seed=seed)
            enc.fit(pairs, targets, epochs=args.epochs, lr=0.05, batch=2048, seed=seed,
                    routes=rt, route_weight=(args.route_weight if rt else 0.0))
            acc[name].append(ev.mrr(ev.link_prediction(enc.dist_fn(), held, cand_of)))

    lines = [f"no-leak | root={root_id} nodes={n} seeds={args.seeds} epochs={args.epochs}", ""]
    for m in models:
        lines.append(f"{m:14s} MRR(mean)={np.mean(acc[m]):.4f} ± {np.std(acc[m]):.4f}")
    d = np.mean(acc["berk_visib_rt"]) - np.mean(acc["berk_visib"])
    lines.append(f"[routing(видимый)] berk_visib_rt - berk_visib = {d:+.4f}")
    out_dir = os.path.join(ROOT, "results", "stage4")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "noleak_report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"report -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
