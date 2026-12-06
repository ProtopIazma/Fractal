# ==============================================================================
# ФАЙЛ: run_vector_scale.py
# НАЗНАЧЕНИЕ: Масштабный прогон векторного слоя на полном WordNet (агрегаты d_p, recall).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §7, docs/SPEC_VECTORS.md.
# ==============================================================================
"""Масштабный прогон векторного слоя на реальном WordNet.

Собирает подвыборку синсетов (+ их родителей), признаки = гибрид (глоссы+леммы, наследование
DAG) + тип, и печатает агрегаты: распределение ``d_p`` гиперонимов, кросс-типовые расстояния,
``recall@1`` памяти, долю указателей ``G``.

Пример:  .\\.venv\\Scripts\\python.exe scripts\\run_vector_scale.py --limit 2000
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.fractal_features import ConceptFeatures, concept_feature_sets   # noqa: E402
from src.fractal_memory import FractalMemory                             # noqa: E402
from src.multipos import load_ruwordnet_multipos, load_wordnet_multipos, node_type  # noqa: E402
from src.phrase_vector import PhraseLayout                               # noqa: E402
from src.semantic_vectors import tokens                                  # noqa: E402
from src.vector_eval import grammar_proxies                              # noqa: E402
from src.vector_scale import cross_type_stats, hypernym_stats, memory_stats  # noqa: E402

WNDIR = os.path.join(ROOT, "data", "wordnet")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en", choices=["en", "ru"])
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "vector"))
    args = ap.parse_args()
    if args.lang == "ru":
        db = os.path.join(ROOT, "data", "ruwordnet", "ruwordnet.db")
        if not os.path.exists(db):
            print(json.dumps({"skipped": "нет RuWordNet"}, ensure_ascii=False))
            return 0
        onto = load_ruwordnet_multipos(db)
    else:
        if not os.path.exists(os.path.join(WNDIR, "data.verb")):
            print(json.dumps({"skipped": "нет multi-POS WordNet в data/wordnet"}, ensure_ascii=False))
            return 0
        onto = load_wordnet_multipos(WNDIR)
    alln = [n for n in onto.node_ids if not n.startswith("__")]
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(alln), size=min(args.limit, len(alln)), replace=False)
    ids = set()
    for i in pick:
        n = alln[int(i)]
        ids.add(n)
        for p in onto.parents.get(n, ()):
            if not p.startswith("__"):
                ids.add(p)
    ids = sorted(ids)

    lex = set()                                     # словарь = лексика подвыборки (bag-of-gloss)
    for i in ids:
        lex |= set(tokens(" ".join(onto.labels.get(i, ())) + " " + onto.glosses.get(i, "")))
    fs = dict(concept_feature_sets(onto, ids, lex))
    fs = {i: set(fs.get(i, ())) | {f"type:{node_type(onto, i)}"} for i in ids}
    cf = ConceptFeatures(fs)

    res = {
        "lang": args.lang,
        "n_synsets": len(ids),
        "lexicon": len(lex),
        "hypernym": hypernym_stats(cf, onto, ids),
        "cross_type": cross_type_stats(cf, onto, ids, lambda n: node_type(onto, n),
                                       n=2000, seed=args.seed),
    }

    nouns = [i for i in ids if node_type(onto, i) == "entity"]
    verbs = [i for i in ids if node_type(onto, i) == "action"]
    layout = PhraseLayout(cf)
    mem = FractalMemory(layout)
    queries = []
    if nouns and verbs:
        k = min(300, len(nouns) - 1, len(verbs))
        for j in range(max(0, k)):
            slots = {"pred": verbs[j % len(verbs)],
                     "agent": nouns[j % len(nouns)],
                     "patient": nouns[(j + 1) % len(nouns)]}
            if slots["agent"] == slots["patient"]:
                continue
            mem.remember(slots, f"s{j}")
            queries.append((slots, f"s{j}"))
    res["memory"] = memory_stats(mem, queries)
    keys = set(cf.feature_sets)
    noisy = []
    for slots, label in queries:                       # шумный запрос: агент -> его гипероним
        ps = [x for x in onto.parents.get(slots["agent"], ())
              if not x.startswith("__") and x in keys]
        if ps:
            ns = dict(slots)
            ns["agent"] = ps[0]
            noisy.append((ns, label))
    res["memory_noise"] = memory_stats(mem, noisy)     # толерантность к семантическому дрейфу
    res["memory_at5"] = memory_stats(mem, queries, k=5)
    res["grammar"] = grammar_proxies(mem.gv, layout, [s for s, _ in queries]) if queries else {}

    print(json.dumps(res, ensure_ascii=False, indent=2))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "vector_scale_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
