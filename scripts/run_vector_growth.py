# ==============================================================================
# ФАЙЛ: run_vector_growth.py
# НАЗНАЧЕНИЕ: Рост G/памяти под нагрузкой: recall@1, коллизии векторов, ref_share от объёма.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §7, docs/SPEC_VECTORS.md.
# ==============================================================================
"""Рост памяти/G под нагрузкой (кривая «объём → качество»).

Генерирует фразы ``{pred,agent,patient}`` из реальных концептов и на чекпойнтах измеряет:
``distinct``/``collisions`` векторов, ``recall@1`` (по сэмплу запросов) и долю указателей ``G``.

Пример:  .\\.venv\\Scripts\\python.exe scripts\\run_vector_growth.py --n 3000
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
from src.vector_scale import memory_stats, vector_collisions             # noqa: E402

WNDIR = os.path.join(ROOT, "data", "wordnet")


def _ontology(lang: str):
    if lang == "ru":
        return load_ruwordnet_multipos(os.path.join(ROOT, "data", "ruwordnet", "ruwordnet.db"))
    return load_wordnet_multipos(WNDIR)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en", choices=["en", "ru"])
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--sample", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "vector"))
    args = ap.parse_args()

    onto = _ontology(args.lang)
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
    lex = set()
    for i in ids:
        lex |= set(tokens(" ".join(onto.labels.get(i, ())) + " " + onto.glosses.get(i, "")))
    fs = dict(concept_feature_sets(onto, ids, lex))
    fs = {i: set(fs.get(i, ())) | {f"type:{node_type(onto, i)}"} for i in ids}
    cf = ConceptFeatures(fs)

    nouns = [i for i in ids if node_type(onto, i) == "entity"]
    verbs = [i for i in ids if node_type(onto, i) == "action"]
    layout = PhraseLayout(cf)
    mem = FractalMemory(layout)

    phrases = []
    while len(phrases) < args.n and len(nouns) >= 2 and verbs:
        pred = verbs[int(rng.integers(len(verbs)))]
        a = nouns[int(rng.integers(len(nouns)))]
        b = nouns[int(rng.integers(len(nouns)))]
        if a != b:
            phrases.append({"pred": pred, "agent": a, "patient": b})
    n_total = len(phrases)
    steps = sorted(set([max(1, n_total // 5), 2 * n_total // 5, 3 * n_total // 5,
                        4 * n_total // 5, n_total]))

    curve = []
    stored = 0
    for cp in steps:
        while stored < cp:
            mem.remember(phrases[stored], f"p{stored}")
            stored += 1
        coll = vector_collisions(mem.vectors())
        idx = rng.choice(len(mem), size=min(args.sample, len(mem)), replace=False)
        slots = mem.slots_list()
        queries = [(slots[int(i)], f"p{int(i)}") for i in idx]
        rec = memory_stats(mem, queries)
        gr = grammar_proxies(mem.gv, layout, [slots[int(i)] for i in idx])
        curve.append({"n": stored, "distinct": coll["distinct"], "collisions": coll["collisions"],
                      "recall@1": rec["at1"], "ref_share": gr["ref_share"]})

    res = {"lang": args.lang, "n_phrases": n_total, "nouns": len(nouns), "verbs": len(verbs),
           "curve": curve}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "vector_growth_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
