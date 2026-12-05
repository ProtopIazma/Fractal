# ==============================================================================
# ФАЙЛ: build_unilan.py
# НАЗНАЧЕНИЕ: Собрать и обучить многоязычную модель: EN-дерево + леммы OMW/RU-OMW.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Многоязычная («unilan») модель: одно дерево, слова разных языков → один узел.

Как это устроено: берём подграф WordNet (EN) и **дописываем в узлы леммы других языков**
по offset синсета (OMW-1.4: ita/fra/nld/pol… + RU из ``omw-ru.tab``). Дерево остаётся одно,
поэтому «cat», «кошка», «gatto» указывают на тот же узел — язык становится алиасом, а не
отдельной моделью.

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\build_unilan.py --root animal --limit 1000 \\
        --epochs 40 --out models\\model_unilan

ВНИМАНИЕ: это НЕ слияние EN- и RU-моделей. У WordNet и RuWordNet разные id узлов, поэтому
`merge` двух таких моделей смысла не имеет (получились бы несвязанные поддеревья). Здесь
русские леммы привязываются к EN-синсетам через межъязыковые соответствия (OMW).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.berkovich_encoder import BerkovichEncoder                    # noqa: E402
from src.berkovich_model import BerkovichModel                        # noqa: E402
from src.omw import attach_from_tab, attach_multilingual              # noqa: E402
from src.ontology_io import Ontology, load_wordnet, single_parent     # noqa: E402
from src.padic_object import build_padic_tree                         # noqa: E402
from src.parallel import train_part                                   # noqa: E402


def _bfs(child_of_parent, root, limit: int):
    """Обход в ширину до ``limit`` узлов (как в CLI ``split --build``)."""
    order, seen, i = [root], {root}, 0
    while i < len(order) and len(order) < limit:
        node = order[i]
        i += 1
        for child in child_of_parent.get(node, ()):
            if child not in seen:
                seen.add(child)
                order.append(child)
                if len(order) >= limit:
                    break
    return order


def _build_tree(data_dir: str, root: str, limit: int):
    """Построить p-адическое дерево EN-подграфа; вернуть ``(tree, root_id, onto)``."""
    onto = load_wordnet(data_dir)
    sp = single_parent(onto.parents)
    child: dict = {}
    for node, parent in sp.items():
        if parent is not None:
            child.setdefault(parent, []).append(node)
    roots = [n for n in onto.node_ids if sp.get(n) is None]
    want = (root or "").strip()
    if want in sp:
        root_id = want
    else:
        cands = sorted(n for n in onto.node_ids
                       if any(want.lower() in w for w in onto.labels.get(n, ())))
        root_id = cands[0] if cands else (roots[0] if roots else onto.node_ids[0])
    nodes = _bfs(child, root_id, limit)
    index = {nid: i for i, nid in enumerate(nodes)}
    sub = Ontology(name="unilan", node_ids=tuple(nodes),
                   labels={nid: onto.labels.get(nid, ()) for nid in nodes},
                   parents={nid: tuple(p for p in [sp.get(nid)] if p in index) for nid in nodes})
    return build_padic_tree(sub, synthetic_root=False), root_id, onto



def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                       # noqa: BLE001
        pass
    ap = argparse.ArgumentParser(description="Многоязычная модель: EN-дерево + леммы OMW/RU-OMW")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "wordnet"))
    ap.add_argument("--omw", default=os.path.join(ROOT, "data", "omw-1.4.zip"))
    ap.add_argument("--ru-tab", default=os.path.join(ROOT, "data", "omw-ru.tab"))
    ap.add_argument("--langs", default="ita,fra,nld,pol", help="коды языков OMW через запятую")
    ap.add_argument("--root", default="animal")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--sample", type=int, default=20000)
    ap.add_argument("--route-weight", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "model_unilan"))
    ap.add_argument("--check-words", default="cat,кошка,кот,gatto,chat,dog")
    args = ap.parse_args()

    tree, root_id, onto = _build_tree(args.data_dir, args.root, args.limit)
    langs = [s.strip() for s in args.langs.split(",") if s.strip()]

    touched_omw = attach_multilingual(tree.labels, args.omw, langs) \
        if os.path.exists(args.omw) else 0
    touched_ru = attach_from_tab(tree.labels, args.ru_tab, "rus", pos="n") \
        if os.path.exists(args.ru_tab) else 0

    enc = BerkovichEncoder(tree.n_nodes, dim=max(2, tree.max_depth), q=tree.q, seed=args.seed)
    model = BerkovichModel(tree, enc, lang="multi", root=root_id, glosses=onto.glosses)
    info = train_part(model, epochs=args.epochs, route_weight=args.route_weight,
                      seed=args.seed, sample=args.sample, val_frac=args.val_frac,
                      patience=args.patience, checkpoint=True)
    sha = model.save(args.out)

    checks = {}
    for word in [w.strip() for w in args.check_words.split(",") if w.strip()]:
        try:
            res = model.classify(word, level=None)
        except Exception as exc:                            # noqa: BLE001
            checks[word] = {"error": str(exc)}
            continue
        checks[word] = {"n_synsets": len(res),
                        "top": res[0]["node"] if res else None,
                        "top_lemmas": res[0]["lemmas"][:3] if res else None}

    print(json.dumps({
        "saved": args.out, "sha256": sha, "info": model.info(),
        "root": root_id, "langs": langs,
        "nodes_with_omw_lemmas": int(touched_omw),
        "nodes_with_ru_lemmas": int(touched_ru),
        "train": {"epochs": info["epochs_done"], "stopped_early": info["stopped_early"],
                  "best_val": None if info["best_val"] != info["best_val"]
                  else round(info["best_val"], 4),
                  "loss": [None if v != v else round(v, 4) for v in info["loss"]]},
        "checks": checks,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
