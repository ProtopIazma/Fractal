# ==============================================================================
# ФАЙЛ: run_stage4_berkovich_parallel.py
# НАЗНАЧЕНИЕ: Параллельность: внутри-групповая d_B инвариантна, merge.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — Беркович-энкодер: параллельное обучение групп на разных машинах + точное слияние.

Демонстрирует (P1/I12/I13):
  * структурно: ``merge`` сохраняет ``d_B`` внутри групп точно, между группами = ``ℓ_u+ℓ_v+2``;
  * обучаемо: поддеревья (группы), обученные **независимо**, после ``merge`` дают MRR
    на held-out рёбрах внутри групп не хуже совместного обучения.

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\run_stage4_berkovich_parallel.py --limit 1200 --epochs 60 --groups 3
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
from src.berkovich_encoder import BerkovichEncoder, merge_berkovich_encoders  # noqa: E402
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
    ap.add_argument("--limit", type=int, default=1200)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--groups", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=2048)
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
    t = build_padic_tree(sub, synthetic_root=False)   # корень = сам 'root' (несколько ветвей)
    n = t.n_nodes
    edges = t.edges()
    depth, par = ev.depths(n, edges)
    _, by_depth = ev.nodes_by_depth(n, edges)
    G = ev.graph_dist_matrix(n, edges)
    dim = max(2, t.max_depth + 1)
    print(f"subgraph root={root} nodes={n} edges={len(edges)} q={t.q} max_depth={t.max_depth}")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(edges))
    n_held = max(1, int(0.2 * len(edges)))
    held = [edges[i] for i in perm[:n_held]]
    cand_of = lambda c: ev.parent_level_candidates(c, depth, by_depth)     # noqa: E731
    mrr_of = lambda d_fn, hd: ev.mrr(ev.link_prediction(d_fn, hd, cand_of))  # noqa: E731

    # группы = поддеревья по ребёнку корня (round-robin по K)
    root_children = [c for c in range(n) if par[c] == 0]
    K = max(1, min(args.groups, len(root_children)))
    pos = {c: k for k, c in enumerate(root_children)}

    def depth1(i):
        v = i
        while par[v] not in (-1, 0):
            v = par[v]
        return v

    group = {i: pos.get(depth1(i), 0) % K for i in range(n)}
    members = [[i for i in range(n) if group[i] == g] for g in range(K)]
    gid = np.array([group[i] for i in range(n)])

    iu = np.triu_indices(n, 1)
    allP = np.stack([iu[0], iu[1]], axis=1)
    allT = G[allP[:, 0], allP[:, 1]]

    # совместное обучение (онтология как цель, все пары)
    t0 = time.time()
    joint = BerkovichEncoder(n, dim=dim, q=t.q, seed=args.seed)
    joint.fit(allP, allT, epochs=args.epochs, lr=args.lr, batch=args.batch, seed=args.seed)
    jdfn = joint.dist_fn()
    joint_mrr = mrr_of(jdfn, held)
    print(f"joint: MRR={joint_mrr:.4f} ({time.time() - t0:.1f}s)")

    # параллельно: каждая группа обучается независимо (как на отдельной машине)
    encoders, t0 = [], time.time()
    for g in range(K):
        mem = members[g]
        local = np.full(n, -1, dtype=int)
        for k, node in enumerate(mem):
            local[node] = k
        mask = (gid[allP[:, 0]] == g) & (gid[allP[:, 1]] == g)
        Pg = allP[mask]
        Pl = np.stack([local[Pg[:, 0]], local[Pg[:, 1]]], axis=1)
        enc = BerkovichEncoder(len(mem), dim=dim, q=t.q, seed=args.seed + g)
        enc.fit(Pl, allT[mask], epochs=args.epochs, lr=args.lr, batch=args.batch,
                seed=args.seed + g)
        encoders.append(enc)
    merged, sizes = merge_berkovich_encoders(encoders)
    mdfn = merged.dist_fn()
    offs = np.cumsum([0] + list(sizes))
    gmap = np.empty(n, dtype=int)
    for g in range(K):
        for k, node in enumerate(members[g]):
            gmap[node] = int(offs[g]) + k
    merged_fn = lambda i, j: mdfn(gmap[int(i)], gmap[int(j)])              # noqa: E731
    merged_mrr = mrr_of(merged_fn, held)
    print(f"parallel+merge: MRR={merged_mrr:.4f} ({time.time() - t0:.1f}s)")

    # структурная точность слияния (выборка внутригрупповых пар)
    dev = 0.0
    rr = np.random.default_rng(args.seed)
    for g in range(K):
        mem = members[g]
        if len(mem) < 2:
            continue
        edfn = encoders[g].dist_fn()
        m = min(len(mem) * (len(mem) - 1) // 2, 3000)
        a = rr.integers(0, len(mem), size=m)
        b = rr.integers(0, len(mem), size=m)
        keep = a != b
        for x, y in zip(a[keep], b[keep]):
            dev = max(dev, abs(mdfn(gmap[mem[x]], gmap[mem[y]]) - edfn(int(x), int(y))))

    # MRR только по внутригрупповым held-рёбрам (там слияние обязано совпасть)
    within = [(c, p) for c, p in held if group[c] == group[p]]
    jm_w = mrr_of(jdfn, within)
    mm_w = mrr_of(merged_fn, within)

    lines = [
        f"subgraph root={root} nodes={n} edges={len(edges)} held={n_held} q={t.q} max_depth={t.max_depth}",
        f"[parallel] groups={K} sizes={[len(m) for m in members]} dim={dim}",
        f"[structural] merge preserves within-group d_B: max|delta|={dev:.2e}",
        f"[berkovich] joint MRR={joint_mrr:.4f}  parallel+merge MRR={merged_mrr:.4f}  "
        f"gap={merged_mrr - joint_mrr:+.4f}",
        f"[berkovich] within-group held={len(within)}: joint={jm_w:.4f}  "
        f"parallel+merge={mm_w:.4f}  gap={mm_w - jm_w:+.4f}",
    ]
    out_dir = os.path.join(ROOT, "results", "stage4")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "berkovich_parallel_report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"report -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
