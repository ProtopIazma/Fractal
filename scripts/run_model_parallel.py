# ==============================================================================
# ФАЙЛ: run_model_parallel.py
# НАЗНАЧЕНИЕ: Параллельное обучение под-моделей + точное слияние через диск.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — транспорт поддеревьев между машинами: split -> save -> train -> load -> merge.

Демонстрирует параллельное обучение на разных машинах через диск:
  1) дерево разбивается на K поддеревьев; каждое сохраняется как ``BerkovichModel`` (``parts/part_g``);
  2) каждая под-модель обучается **независимо** (как на отдельной машине) и сохраняется;
  3) модели загружаются с диска и сливаются (``BerkovichModel.merge``) — точное слияние (I12/I13);
  4) сравнение с совместным обучением на том же (слитом) дереве: parallel+merge vs joint.

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\run_model_parallel.py --root animal --limit 1000 --k 3 --epochs 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import stage4_eval as ev                                          # noqa: E402
from src.berkovich_encoder import BerkovichEncoder                         # noqa: E402
from src.berkovich_model import BerkovichModel                             # noqa: E402
from src.ontology_io import Ontology, load_wordnet, single_parent          # noqa: E402
from src.padic_object import build_padic_tree                             # noqa: E402
from src.parallel import train_part, update_manifest_entry, verify_manifest, write_manifest  # noqa: E402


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


def _train(model, epochs, rw, seed, sample=20000):
    """Обучить под-модель — тонкая обёртка над общим кодом ``src.parallel.train_part``.

    (Логика вынесена в модуль, чтобы CLI-воркер ``fractal-ai train-part`` и этот демо-скрипт
    использовали ровно одну реализацию.)
    """
    return train_part(model, epochs=epochs, route_weight=rw, seed=seed, sample=sample)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "wordnet"))
    ap.add_argument("--root", default="animal")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--route-weight", type=float, default=0.5)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "model_parallel"))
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
    nodes = bfs_subgraph(child_of_parent, root_id, args.limit)
    index = {nid: i for i, nid in enumerate(nodes)}
    sub = Ontology(name="model", node_ids=tuple(nodes),
                   labels={nid: onto.labels.get(nid, ()) for nid in nodes},
                   parents={nid: tuple(p for p in [sp.get(nid)] if p in index) for nid in nodes})
    t0 = build_padic_tree(sub, synthetic_root=False)
    dim0, q0 = max(2, t0.max_depth), t0.q
    full = BerkovichModel(t0, BerkovichEncoder(t0.n_nodes, dim=dim0, q=q0, seed=args.seed),
                          lang="en", root=root_id)
    parts = full.split_into_models(args.k, seed=args.seed)
    pdir = os.path.join(args.out, "parts")
    os.makedirs(pdir, exist_ok=True)
    for g, part in enumerate(parts):
        part.save(os.path.join(pdir, f"part_{g}"))                    # мастер -> диск/сеть
    write_manifest(pdir, parts, kind="split", parent=root_id)         # состав + sha256 + версии

    for g in range(len(parts)):                                       # "на каждой машине"
        pm = BerkovichModel.load(os.path.join(pdir, f"part_{g}"), strict=True)
        train_part(pm, epochs=args.epochs, route_weight=args.route_weight, seed=args.seed + g)
        pm.save(os.path.join(pdir, f"part_{g}"))
        update_manifest_entry(pdir, f"part_{g}")                      # воркер фиксирует свой sha256

    man = verify_manifest(pdir)                                       # проверка перед слиянием
    loaded = [BerkovichModel.load(os.path.join(pdir, e["path"]), strict=True)
              for e in man["parts"]]
    parallel = BerkovichModel.merge(loaded)                            # load from disk + merge
    os.makedirs(os.path.join(args.out, "merged"), exist_ok=True)
    parallel.save(os.path.join(args.out, "merged"))

    mt = parallel.tree
    joint = BerkovichModel(mt, BerkovichEncoder(mt.n_nodes, dim=max(2, mt.max_depth),
                                                q=mt.q, seed=args.seed), lang="en")
    _train(joint, args.epochs, args.route_weight, args.seed)

    edges = mt.edges()
    rng = np.random.default_rng(args.seed)
    held = [edges[i] for i in rng.permutation(len(edges))[:max(1, len(edges) // 5)]]
    depth, _ = ev.depths(mt.n_nodes, edges)
    _, by_depth = ev.nodes_by_depth(mt.n_nodes, edges)
    cand_of = lambda c: ev.parent_level_candidates(c, depth, by_depth)   # noqa: E731
    joint_mrr = ev.mrr(ev.link_prediction(joint.dist_fn(), held, cand_of))
    par_mrr = ev.mrr(ev.link_prediction(parallel.dist_fn(), held, cand_of))

    # узлы слитого дерева: 0 — новый корень, далее блоки частей
    part_of = np.zeros(parallel.tree.n_nodes, dtype=int)
    dev, off = 0.0, 1
    for g, pm in enumerate(loaded):
        part_of[off:off + pm.tree.n_nodes] = g + 1
        for a in range(pm.tree.n_nodes):
            for b in range(a + 1, pm.tree.n_nodes):
                dev = max(dev, abs(parallel.hard_distance(off + a, off + b)
                                   - pm.encoder.hard_distance(a, b)))
        off += pm.tree.n_nodes
    intra = [(a, b) for (a, b) in held if part_of[a] == part_of[b] and part_of[a] != 0]
    oracle = (ev.mrr(ev.link_prediction(parallel.dist_fn(), intra, cand_of))
              if intra else float("nan"))

    lines = [
        f"root={root_id} nodes={t0.n_nodes} k={len(parts)} "
        f"sizes={[p.tree.n_nodes for p in parts]} q={q0} dim0={dim0}",
        f"[transport] parts saved/loaded: {len(loaded)} dirs; merged -> {args.out}\\merged",
        f"[structural] merge preserves within-part d_B: max|delta|={dev:.2e}",
        f"[guarantee] внутри части d_B ТОЧНА; между частями d_B = l_u + l_v + 2 (первый разряд)",
        f"[parallel] joint MRR={joint_mrr:.4f}  parallel+merge MRR={par_mrr:.4f}  "
        f"gap={par_mrr - joint_mrr:+.4f}",
        f"[oracle] parallel ВНУТРИ частей (гарантия I12): MRR={oracle:.4f} "
        f"на {len(intra)}/{len(held)} held-рёбрах",
    ]
    path = os.path.join(args.out, "report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(json.dumps({"info": parallel.info()}, ensure_ascii=False))
    print("\n".join(lines))
    print(f"report -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
