# ==============================================================================
# ФАЙЛ: run_stage4_k3v2.py
# НАЗНАЧЕНИЕ: Замороженный протокол K3-v2 (EN/RU/масштаб), 5 сидов, вердикт.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — K3-v2: замороженный протокол (docs/K3_V2_CRITERION.md), 5 сидов.

Сравнивает на WordNet-подграфе: random / one-hot+Euclid / co-occurrence+PCA / Poincaré /
``berk_visib`` (no-leak: fit-цели из видимого графа) / ``berk_oracle`` (онтология-как-цель:
полный граф + routing-CE) / ``poincare_oracle`` (Poincaré на полном графе — честный
контрпартнер oracle). Метрики K1 (link-prediction MRR/Hits) и K2 (Spearman).

Вердикты считаются только между моделями **равной информации** (см. docs/K3_V2_CRITERION.md);
legacy-сравнение ``berk_oracle vs poincare`` печатается отдельно как НЕЧЕСТНОЕ.

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\run_stage4_k3v2.py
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
from src.baselines import (                                                # noqa: E402
    PoincareEmbedding,
    cooccurrence_embedding,
    onehot_embedding,
)
from src.ontology_io import (                                              # noqa: E402
    Ontology,
    load_ruwordnet,
    load_wordnet,
    single_parent,
)
from src.padic_object import build_padic_tree                              # noqa: E402

MODELS = ["random", "onehot+euc", "cooc+pca", "poincare", "poincare_oracle",
          "berk_visib", "berk_oracle"]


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


def verdict(berk_mrr, base_mrr, berk_rho, base_rho):
    m = np.asarray(berk_mrr) - np.asarray(base_mrr)
    rng = np.random.default_rng(0)
    boot = np.array([m[rng.integers(0, len(m), len(m))].mean() for _ in range(5000)])
    lo = float(np.quantile(boot, 0.025))
    mean_ok = np.mean(berk_mrr) >= np.mean(base_mrr)
    rho_ok = np.mean(berk_rho) >= np.mean(base_rho)
    if mean_ok and lo > 0 and rho_ok:
        v = "PASS"
    elif mean_ok:
        v = "WEAK"
    else:
        v = "FAIL"
    return v, float(np.mean(m)), lo


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en", choices=["en", "ru"])
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "wordnet"))
    ap.add_argument("--db", default=os.path.join(ROOT, "data", "ruwordnet", "ruwordnet.db"))
    ap.add_argument("--ru-pos", default="N", help="POS для RuWordNet (N/V/A; '' = все)")
    ap.add_argument("--root", default="")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--route-weight", type=float, default=0.5)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--tag", default="", help="суффикс имени отчёта (напр. _scale3000)")
    ap.add_argument("--protocol", choices=("v2", "v2.1"), default="v2",
                    help="v2: кандидаты K1 = узлы уровня depth-1 (нужен полный граф, "
                         "т.е. уровень известен); v2.1: ПОЛНОЕ ранжирование (без уровня) — "
                         "снимает утечку уровня честно")
    args = ap.parse_args()

    onto = (load_ruwordnet(args.db, pos_marker=(args.ru_pos or None))
            if args.lang == "ru" else load_wordnet(args.data_dir))
    sp = single_parent(onto.parents)
    child_of_parent: dict = {}
    for c, p in sp.items():
        if p is not None:
            child_of_parent.setdefault(p, []).append(c)
    roots = [n for n in onto.node_ids if sp.get(n) is None]
    root = None
    if args.root and args.root in sp:
        root = args.root
    elif args.root:
        key = args.root.lower()
        cands = sorted(n for n in onto.node_ids
                       if any(key in w for w in onto.labels.get(n, ())))
        root = cands[0] if cands else None
    if root is None:                                    # авто: корень с максимумом детей
        cc: dict = {}
        for c, p in sp.items():
            if p is not None:
                cc[p] = cc.get(p, 0) + 1
        root = max(roots, key=lambda x: cc.get(x, 0)) if roots else onto.node_ids[0]
    print(f"lang={args.lang} root={root} labels={onto.labels.get(root)}")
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
    q = t.q
    iu = np.triu_indices(n, 1)
    pairs = np.stack([iu[0], iu[1]], axis=1)
    routes = build_routes(t, max_candidates=32, seed=0)
    seeds = [int(s) for s in args.seeds.split(",")]
    acc = {m: {"mrr": [], "h1": [], "h10": [], "rho": [], "rho_p": [], "n": []} for m in MODELS}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(edges))
        n_held = max(1, int(0.2 * len(edges)))
        held = [edges[i] for i in perm[:n_held]]
        train = [edges[i] for i in perm[n_held:]]
        if args.protocol == "v2.1":
            # без ограничения уровня: кандидаты — все узлы. Уровень ребёнка held-ребра в
            # train-графе не определён (его родитель скрыт), поэтому "train-глубина" вырождает
            # кандидатов; полное ранжирование снимает утечку уровня честно.
            cand_of = lambda c: [x for x in range(n) if x != int(c)]         # noqa: E731
        else:
            cand_of = lambda c: ev.parent_level_candidates(c, depth, by_depth)   # noqa: E731

        def rec(name, d_fn, d_p_fn=None):
            ranks = ev.link_prediction(d_fn, held, cand_of)
            acc[name]["mrr"].append(ev.mrr(ranks))
            acc[name]["h1"].append(ev.hits_at_k(ranks, 1))
            acc[name]["h10"].append(ev.hits_at_k(ranks, 10))
            acc[name]["n"].append(int(ranks.shape[0]))
            acc[name]["rho"].append(ev.spearman_dist_graph(d_fn, n, G, m=2000, seed=seed))
            acc[name]["rho_p"].append(
                ev.spearman_dist_graph(d_p_fn, n, G, m=2000, seed=seed)
                if d_p_fn is not None else float("nan"))

        r2 = np.random.default_rng(seed + 1)
        M = r2.random((n, n)); M = (M + M.T) / 2.0; np.fill_diagonal(M, 0.0)
        rec("random", lambda i, j: float(M[int(i), int(j)]))
        rec("onehot+euc", ev.euclid_dist_fn(onehot_embedding(n)))
        rec("cooc+pca", ev.euclid_dist_fn(
            cooccurrence_embedding(n, train, dim=min(dim, n - 1), seed=seed)))
        pn = PoincareEmbedding(n, dim=dim, seed=seed)
        pn.fit(train, negatives=10, epochs=args.epochs, lr=0.1, seed=seed)
        rec("poincare", lambda i, j: pn.distance(int(i), int(j)))

        pn_or = PoincareEmbedding(n, dim=dim, seed=seed)              # ORACLE-контрпартнер:
        pn_or.fit(edges, negatives=10, epochs=args.epochs, lr=0.1, seed=seed)   # полный граф
        rec("poincare_oracle", lambda i, j: pn_or.distance(int(i), int(j)))

        train_G = ev.graph_dist_matrix(n, train)                 # no-leak цели
        Tv = train_G[pairs[:, 0], pairs[:, 1]]
        fin = np.isfinite(Tv)
        enc = BerkovichEncoder(n, dim=dim, q=q, seed=seed)
        enc.fit(pairs[fin], Tv[fin], epochs=args.epochs, lr=args.lr, batch=args.batch, seed=seed)
        rec("berk_visib", enc.dist_fn(), enc.dp_fn())

        Tf = G[pairs[:, 0], pairs[:, 1]]                         # онтология-как-цель + routing
        enc2 = BerkovichEncoder(n, dim=dim, q=q, seed=seed)
        enc2.fit(pairs, Tf, epochs=args.epochs, lr=args.lr, batch=args.batch, seed=seed,
                 routes=routes, route_weight=args.route_weight)
        rec("berk_oracle", enc2.dist_fn(), enc2.dp_fn())
        print(f"seed {seed} done")
    return _report(args, root, n, len(edges), t, seeds, acc)


def _report(args, root, n, n_edges, t, seeds, acc) -> int:
    n_held = max(1, int(0.2 * n_edges))
    lines = [f"K3-v2 (frozen) | protocol={args.protocol} lang={args.lang} root={root} nodes={n} "
             f"edges={n_edges} q={t.q} max_depth={t.max_depth} seeds={seeds} epochs={args.epochs}",
             "критерий/правила: docs/K3_V2_CRITERION.md", ""]
    lines.append(f"{'model':17s} {'MRR(mean±std)':>18s} {'H@1':>7s} {'H@10':>7s} "
                 f"{'rho':>7s} {'rho_p':>7s} {'eval%':>6s}")
    for name in MODELS:
        a = acc[name]
        rp = float(np.mean(a["rho_p"]))
        rp_s = f"{rp:+7.3f}" if np.isfinite(rp) else f"{'-':>7s}"
        ev = 100.0 * float(np.mean(a["n"])) / max(1, n_held)
        lines.append(f"{name:17s} {np.mean(a['mrr']):8.4f}±{np.std(a['mrr']):.4f} "
                     f"{np.mean(a['h1']):7.3f} {np.mean(a['h10']):7.3f} "
                     f"{np.mean(a['rho']):+7.3f} {rp_s} {ev:6.1f}")
    lines.append("")
    lines.append("K2: rho — Spearman по d_B (метрика обучения); rho_p — по d_p (метрика ЧТЕНИЯ).")
    lines.append("")
    lines.append("Вердикты — только между моделями РАВНОЙ информации (docs/K3_V2_CRITERION.md):")
    for tag, berk, base, note in [
        ("(A) fair/no-leak", "berk_visib", "poincare", "train-информация"),
        ("(B) fair/oracle ", "berk_oracle", "poincare_oracle", "полная информация (upper bound)"),
    ]:
        v, dm, lo = verdict(acc[berk]["mrr"], acc[base]["mrr"],
                            acc[berk]["rho"], acc[base]["rho"])
        lines.append(f"{tag}  {berk:12s} vs {base:16s} dMRR={dm:+.4f} CI95_low={lo:+.4f} "
                     f"drho={np.mean(acc[berk]['rho'])-np.mean(acc[base]['rho']):+.3f} "
                     f"=> {v}  [{note}]")
    v0, dm0, lo0 = verdict(acc["berk_oracle"]["mrr"], acc["poincare"]["mrr"],
                           acc["berk_oracle"]["rho"], acc["poincare"]["rho"])
    lines.append("")
    lines.append(f"[legacy, НЕЧЕСТНО] berk_oracle vs poincare (неравная информация): "
                 f"dMRR={dm0:+.4f} CI95_low={lo0:+.4f} => {v0}")
    lines.append("           (это число из старых отчётов: протекающая модель против честной — "
                 "оставлено для совместимости)")
    out_dir = os.path.join(ROOT, "results", "stage4")
    os.makedirs(out_dir, exist_ok=True)
    suffix = "" if args.lang == "en" else f"_{args.lang}"
    proto = "" if args.protocol == "v2" else f"_{args.protocol}"
    path = os.path.join(out_dir, f"k3v2_report{suffix}{proto}{args.tag}.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"report -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
