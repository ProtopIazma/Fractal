# ==============================================================================
# ФАЙЛ: run_model.py
# НАЗНАЧЕНИЕ: CLI модели: train / classify / place / info.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""CLI руннабл-модели: train (обучить и сохранить) / classify (слово) / info.

Пример:
    python scripts\\run_model.py --mode train --lang en --root entity --limit 3000 \\
        --epochs 20 --route-weight 0.5 --out results/model_en
    python scripts\\run_model.py --mode classify --out results/model_en --word "cat" --level 4
    python scripts\\run_model.py --mode info --out results/model_en
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.berkovich_encoder import BerkovichEncoder, build_routes, tree_targets  # noqa: E402
from src.berkovich_model import BerkovichModel                                  # noqa: E402
from src.ontology_io import (                                                   # noqa: E402
    Ontology,
    load_ruwordnet,
    load_wordnet,
    single_parent,
)
from src.padic_object import build_padic_tree                                   # noqa: E402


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


def _build(onto: Ontology, root: str, limit: int):
    sp = single_parent(onto.parents)
    child_of_parent: dict = {}
    for c, p in sp.items():
        if p is not None:
            child_of_parent.setdefault(p, []).append(c)
    roots = [n for n in onto.node_ids if sp.get(n) is None]
    root_id = None
    if root and root in sp:
        root_id = root
    elif root:
        key = root.lower()
        cands = sorted(n for n in onto.node_ids
                       if any(key in w for w in onto.labels.get(n, ())))
        root_id = cands[0] if cands else None
    if root_id is None:
        cc: dict = {}
        for c, p in sp.items():
            if p is not None:
                cc[p] = cc.get(p, 0) + 1
        root_id = max(roots, key=lambda x: cc.get(x, 0)) if roots else onto.node_ids[0]
    nodes = bfs_subgraph(child_of_parent, root_id, limit)
    index = {nid: i for i, nid in enumerate(nodes)}
    sub = Ontology(name="model", node_ids=tuple(nodes),
                   labels={nid: onto.labels.get(nid, ()) for nid in nodes},
                   parents={nid: tuple(p for p in [sp.get(nid)] if p in index) for nid in nodes})
    return build_padic_tree(sub, synthetic_root=False), root_id


def cmd_train(args) -> int:
    onto = (load_ruwordnet(args.db, pos_marker=(args.ru_pos or None))
            if args.lang == "ru" else load_wordnet(args.data_dir))
    t, root_id = _build(onto, args.root, args.limit)
    n = t.n_nodes
    rng = np.random.default_rng(args.seed)
    edges = t.edges()
    ra = rng.integers(0, n, size=args.sample)
    rb = rng.integers(0, n, size=args.sample)
    msk = ra != rb
    ra, rb = ra[msk], rb[msk]
    ea = np.asarray([e[0] for e in edges], dtype=int)
    eb = np.asarray([e[1] for e in edges], dtype=int)
    pairs = np.stack([np.concatenate([ra, ea]), np.concatenate([rb, eb])], axis=1)
    T = tree_targets(t, pairs)
    routes = (build_routes(t, max_candidates=32, seed=args.seed)
              if args.route_weight > 0 else None)
    enc = BerkovichEncoder(n, dim=max(2, t.max_depth), q=t.q, seed=args.seed)
    enc.fit(pairs, T, epochs=args.epochs, lr=args.lr, batch=args.batch, seed=args.seed,
            routes=routes, route_weight=args.route_weight)
    model = BerkovichModel(t, enc, lang=args.lang, root=root_id, glosses=onto.glosses)
    sha = model.save(args.out)
    print(json.dumps({"saved": args.out, "sha256": sha, "info": model.info(),
                      "loss": [round(enc.loss_history_[0], 3), round(enc.loss_history_[-1], 3)]},
                     ensure_ascii=False))
    return 0


def cmd_classify(args) -> int:
    model = BerkovichModel.load(args.out)
    res = model.classify(args.word, level=args.level)
    print(json.dumps({"word": args.word, "n_synsets": len(res), "results": res},
                     ensure_ascii=False, indent=2))
    return 0


def cmd_place(args) -> int:
    """Разместить слово: известное -> узел синсета; НЕИЗВЕСТНОЕ -> индуктивная позиция."""
    model = BerkovichModel.load(args.out)
    res = model.place(args.word, level=args.level)
    print(json.dumps({"word": args.word, "results": res}, ensure_ascii=False, indent=2))
    return 0


def cmd_info(args) -> int:
    print(json.dumps(BerkovichModel.load(args.out).info(), ensure_ascii=False))
    return 0


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")            # корректный вывод кириллицы
    except Exception:                                       # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="train", choices=["train", "classify", "place", "info"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "model_en"))
    ap.add_argument("--lang", default="en", choices=["en", "ru"])
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "wordnet"))
    ap.add_argument("--db", default=os.path.join(ROOT, "data", "ruwordnet", "ruwordnet.db"))
    ap.add_argument("--ru-pos", default="N")
    ap.add_argument("--root", default="")
    ap.add_argument("--limit", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--sample", type=int, default=200000)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--route-weight", type=float, default=0.5)
    ap.add_argument("--word", default="")
    ap.add_argument("--level", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    return {"train": cmd_train, "classify": cmd_classify, "place": cmd_place,
            "info": cmd_info}[args.mode](args)


if __name__ == "__main__":
    raise SystemExit(main())
