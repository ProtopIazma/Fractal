# ==============================================================================
# ФАЙЛ: run_stage4_berkovich_base.py
# НАЗНАЧЕНИЕ: Абляция базы q (алиасинг; q~p99 достаточно).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — абляция базы ``q`` (контракт Q1a): ``max_arity`` — выброс (664 у WordNet nouns).

Идея. Метрика ``d_B`` использует **индекс первого несовпадающего разряда**, а не значения
цифр; поэтому база ``q`` влияет на чтение только через **алиасинг**: если ``q`` меньше
ветвления узла, сиблинги не могут получить разные цифры (``round(θ) mod q``) и метрика
теряет разрешение. Дерево (цели/маршруты) строится с ``q = max_arity`` (структура),
а **энкодер** обучается с разными ``q`` — так изолируется эффект базы.

Вывод: какой ``q`` достаточен; можно ли опустить ``q`` ниже выброса ``max_arity`` без потери.

Внимание (B-lite): ``q`` обязано быть ПРОСТЫМ (см. ``src/padic_base.py``) — сетка по
умолчанию 2,3,5,7,11. Историческая сетка 2,4,8,16,32 (составные базы) ломает поле
вычетов ``F_q``/мультипликативность ``v_q`` и оставлена лишь как демонстрация алиасинга.

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\run_stage4_berkovich_base.py --limit 1000 --epochs 50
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
    ap.add_argument("--qgrid", default="2,3,5,7,11",
                    help="ПРОСТЫЕ базы q для энкодера (max_arity добавляется автоматически); "
                         "составные базы не p-адичны — см. src/padic_base.py")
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
    edges = t.edges()
    depth, _ = ev.depths(n, edges)
    _, by_depth = ev.nodes_by_depth(n, edges)
    G = ev.graph_dist_matrix(n, edges)
    dim = max(2, t.max_depth)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(edges))
    n_held = max(1, int(0.2 * len(edges)))
    held = [edges[i] for i in perm[:n_held]]
    cand_of = lambda c: ev.parent_level_candidates(c, depth, by_depth)     # noqa: E731
    mrr_of = lambda d: ev.mrr(ev.link_prediction(d, held, cand_of))        # noqa: E731

    iu = np.triu_indices(n, 1)
    pairs = np.stack([iu[0], iu[1]], axis=1)
    targets = G[pairs[:, 0], pairs[:, 1]]
    routes = build_routes(t, max_candidates=32, seed=args.seed)

    ar = np.array([len(c) for c in t.children if c], dtype=float)
    stats = (f"arity: max={int(ar.max())} p99={int(np.percentile(ar,99))} "
             f"p95={int(np.percentile(ar,95))} median={int(np.median(ar))}")

    grid = sorted({int(x) for x in args.qgrid.split(",")} | {t.q})
    lines = [f"subgraph root={root} nodes={n} edges={len(edges)} q_tree={t.q} "
             f"max_depth={t.max_depth} dim={dim}", stats,
             f"config: limit={args.limit} epochs={args.epochs} route_weight={args.route_weight} "
             f"seed={args.seed}", "",
             "(MRR/rho — по d_B (цель обучения); MRRp/rho_p — по d_p (метрика ЧТЕНИЯ))",
             f"{'q':>6s} {'MRR':>8s} {'H@1':>6s} {'H@10':>6s} {'rho':>7s} "
             f"{'MRRp':>8s} {'rho_p':>7s} {'sec':>6s}"]
    for q in grid:
        t0 = time.time()
        enc = BerkovichEncoder(n, dim=dim, q=q, seed=args.seed)
        enc.fit(pairs, targets, epochs=args.epochs, lr=args.lr, batch=args.batch,
                seed=args.seed, routes=routes, route_weight=args.route_weight)
        dfn = enc.dist_fn()                                    # d_B — цель обучения
        dpn = enc.dp_fn()                                      # d_p — метрика чтения
        ranks = ev.link_prediction(dfn, held, cand_of)
        ranks_p = ev.link_prediction(dpn, held, cand_of)
        rho = ev.spearman_dp_graph(dfn, n, G, m=2000, seed=args.seed)
        rho_p = ev.spearman_dp_graph(dpn, n, G, m=2000, seed=args.seed)
        lines.append(f"{q:6d} {ev.mrr(ranks):8.4f} {ev.hits_at_k(ranks,1):6.3f} "
                     f"{ev.hits_at_k(ranks,10):6.3f} {rho:+7.3f} "
                     f"{ev.mrr(ranks_p):8.4f} {rho_p:+7.3f} {time.time()-t0:6.1f}")

    out_dir = os.path.join(ROOT, "results", "stage4")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "berkovich_base_report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"report -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
