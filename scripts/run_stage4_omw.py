# ==============================================================================
# ФАЙЛ: run_stage4_omw.py
# НАЗНАЧЕНИЕ: Многоязычная привязка OMW + RU-OMW (слово другого языка → тот же узел).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — многоязычная привязка через OMW-1.4: слово другого языка -> тот же узел EN-дерева.

Привязываем леммы языков OMW к узлам EN-подграфа (по offset синсета) ⇒ языконезависимость через
онтологию: «gatto»/«chat»/«cat» указывают на один узел. Русского в пакете omw-1.4 (nltk) нет.

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\run_stage4_omw.py --root animal --limit 1000
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.omw import attach_from_tab, attach_multilingual                # noqa: E402
from src.ontology_io import Ontology, load_wordnet, single_parent       # noqa: E402
from src.padic_object import build_padic_tree                           # noqa: E402


def bfs(child_of_parent, root, limit):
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
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                   # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "wordnet"))
    ap.add_argument("--omw", default=os.path.join(ROOT, "data", "omw-1.4.zip"))
    ap.add_argument("--ru-tab", default=os.path.join(ROOT, "data", "omw-ru.tab"))
    ap.add_argument("--root", default="animal")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--langs", default="ita,fra,nld,pol")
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
    nodes = bfs(child_of_parent, root_id, args.limit)
    index = {nid: i for i, nid in enumerate(nodes)}
    sub = Ontology(name="sub", node_ids=tuple(nodes),
                   labels={nid: onto.labels.get(nid, ()) for nid in nodes},
                   parents={nid: tuple(p for p in [sp.get(nid)] if p in index) for nid in nodes})
    t = build_padic_tree(sub, synthetic_root=False)

    langs = [s for s in args.langs.split(",") if s]
    touched = 0
    if os.path.exists(args.omw):
        touched = attach_multilingual(t.labels, args.omw, langs)
    ru_touched = attach_from_tab(t.labels, args.ru_tab, "rus", pos="n") \
        if os.path.exists(args.ru_tab) else 0

    def find(w):
        w = str(w).lower()
        for i, nid in enumerate(t.ids):
            if any(w == str(l).lower() for l in t.labels.get(nid, ())):
                return nid, t.labels.get(nid, ())
        return None, ()

    probes = ["gatto", "cane", "chat", "animal",            # it/fr
              "кошка", "кот", "собака", "лев", "волк", "животное",  # ru (wikt-OMW)
              "птица", "рыба", "медведь", "лиса", "лошадь", "корова", "паук", "змея"]
    demo = []
    for w in probes:
        nid, _ = find(w)
        demo.append(f"{w}->{nid}" if nid else f"{w}->?")

    lines = [f"root={root_id} nodes={t.n_nodes} langs={langs}(+rus) "
             f"touched it/fr/nl/pl={touched} ru={ru_touched}",
             f"[multiling] {len(probes)} проб; найдено {sum(1 for d in demo if not d.endswith('?'))}",
             f"[probe] " + ", ".join(demo),
             "[note] RU-OMW подключён из omwn/omw-data (wns/wikt/wn-wikt-rus.tab, 23.5k сущ.-лемм);",
             "       русские слова указывают на тот же узел EN-онтологии (co-location)."]
    out_dir = os.path.join(ROOT, "results", "stage4")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "omw_report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"report -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
