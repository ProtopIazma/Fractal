# ==============================================================================
# ФАЙЛ: run_stage4_growth_real.py
# НАЗНАЧЕНИЕ: Рост из корня по реальной ультраметрике онтологии.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — рост дерева по РЕАЛЬНОМУ остатку: стартуем с корня и растим дерево до онтологии.

Цель ``D*`` — настоящая p-адическая ультраметрика подграфа WordNet (``animal``). Генерируем дерево
жадным разбиением по остатку+MDL (``src/padic_growth.grow_tree``) и меряем, восстанавливает ли рост
онтологическую структуру и как падает остаток (cost) с числом узлов.

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\run_stage4_growth_real.py --limit 1000 --sample 28
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.ontology_io import Ontology, load_wordnet, single_parent      # noqa: E402
from src.padic_growth import grow_tree                                 # noqa: E402
from src.padic_object import build_padic_tree                          # noqa: E402
from src.stage4_eval import spearman                                   # noqa: E402


def bfs_first(root, child_of_parent, limit):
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
    ap.add_argument("--sample", type=int, default=28)
    ap.add_argument("--max-items", type=int, default=80,
                    help="верхняя граница размера сэмпла (селектор берёт КРУПНЕЙШЕЕ поддерево)")
    ap.add_argument("--beam", type=int, default=0,
                    help="beam: оценивать только K крупнейших листьев (0 = все)")
    ap.add_argument("--ell", action="store_true",
                    help="пер-листовой 'мягкий остаток' leaf_ell (лист = точка типа III; иначе жёсткая модель)")
    ap.add_argument("--lam-ell", type=float, default=0.0,
                    help="MDL-штраф за каждый лист с ненулевым остатком (работает с --ell)")
    ap.add_argument("--val-frac", type=float, default=0.3,
                    help="доля пар в hold-out для остановки роста (0 = все в train)")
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
        root_id = args.root
    else:
        key = args.root.lower()
        cands = sorted(n for n in onto.node_ids
                       if any(key in w for w in onto.labels.get(n, ())))
        root_id = cands[0] if cands else (roots[0] if roots else onto.node_ids[0])
    nodes0 = bfs_first(root_id, child_of_parent, args.limit)
    index0 = {nid: i for i, nid in enumerate(nodes0)}
    sub0 = Ontology(name="full", node_ids=tuple(nodes0),
                    labels={nid: onto.labels.get(nid, ()) for nid in nodes0},
                    parents={nid: tuple(p for p in [sp.get(nid)] if p in index0) for nid in nodes0})
    t0 = build_padic_tree(sub0, synthetic_root=False)
    n0 = t0.n_nodes
    size = [1] * n0
    for v in range(n0 - 1, -1, -1):                       # дети имеют больший индекс
        for c in t0.children[v]:
            size[v] += size[c]
    cap = min(6 * args.sample, args.max_items)
    cands = [v for v in range(n0) if 12 <= size[v] <= cap and t0.depth(v) >= 3]
    v = max(cands, key=lambda x: size[x]) if cands else 0     # КРУПНЕЙШЕЕ подходящее поддерево
    desc, stack = set(), [v]
    while stack:
        u = stack.pop()
        desc.add(u)
        stack.extend(t0.children[u])
    ids = tuple(t0.ids[u] for u in desc)
    sub = Ontology(name="sample", node_ids=ids,
                   labels={t0.ids[u]: t0.labels.get(t0.ids[u], ()) for u in desc},
                   parents={t0.ids[u]: (() if t0.parent[u] < 0 or t0.parent[u] not in desc
                                         else (t0.ids[t0.parent[u]],)) for u in desc})
    t = build_padic_tree(sub, synthetic_root=False)
    m, q = t.n_nodes, t.q
    Dstar = np.array([[t.d_p(a, b) for b in range(m)] for a in range(m)])
    iu = np.triu_indices(m, 1)

    lines = [f"real residual | root={root_id} sample_nodes={m} q={q} "
             f"ontology_depth={t.max_depth} val_frac={args.val_frac}", "",
             f"{'lam':>6s} {'nodes':>6s} {'ell':>5s} {'n_ell':>5s} {'cost_tr':>9s} "
             f"{'cost_val':>9s} {'rho(dp,D*)':>11s}"]
    rho_free = float("nan")
    for lam in (0.0, 0.01, 0.05):
        tree, info = grow_tree(m, Dstar, q=q, lam=lam, max_nodes=6 * m, seed=args.seed,
                               val_frac=args.val_frac, beam_leaves=args.beam,
                               leaf_ell=None if args.ell else 0.0, lam_ell=args.lam_ell)
        Dg = np.asarray(info["D_hat"])                   # метрика выращенного дерева (с leaf_ell)
        rest = float(((Dg - Dstar) ** 2).sum() / 2)
        rho = spearman(Dg[iu], Dstar[iu])
        cval = info["cost_history_val"][-1] if info["cost_history_val"] else float("nan")
        if lam == 0.0:
            rho_free = rho
        lines.append(f"{lam:6.2f} {info['n_nodes']:6d} {info['leaf_ell']:5.2f} {info['n_ell']:5d} "
                     f"{rest:9.4f} {cval:9.4f} {rho:11.3f}")
    lines.append("")
    lines.append(f"[finding] рост из корня по РЕАЛЬНОЙ ультраметрике онтологии ({m} узлов, q={q}, "
                 f"depth={t.max_depth}): rho(dp,D*)={rho_free:.3f}.")
    lines.append("          Точно для чистых q-арных целей (q=2 -> rho=1.000, это unit-проверка); на "
                 "реальном поддереве rho зависит от формы сэмпла. Ключ: сплит пробует разную арность "
                 "(k=2,3,q) — иначе при q >> фактического ветвления выигрышного разбиения нет вовсе.")
    lines.append("          Остановка роста подтверждается hold-out (cost_val): сплит принимается, "
                 "только если не ухудшает val-остаток.")

    out_dir = os.path.join(ROOT, "results", "stage4")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "growth_real_report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"report -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
