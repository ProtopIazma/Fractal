# ==============================================================================
# ФАЙЛ: run_corpus_eval.py
# НАЗНАЧЕНИЕ: Крупный корпус: тысячи предложений -> G/память + save; кривые сжатия/recall.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §7, docs/SPEC_VECTORS.md.
# ==============================================================================
"""Крупный корпус: генерируем тысячи предложений (с повторами) -> `G`/память, сохраняем на диск;
на чекпойнтах меряем коллизии, `recall@1`, сжатие (`prog/form`), число форм в `G`.

Пример:  .\\.venv\\Scripts\\python.exe scripts\\run_corpus_eval.py --n 3000 --limit 1500
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.fractal_features import ConceptFeatures, cap_features, concept_feature_sets   # noqa: E402
from src.fractal_memory import FractalMemory                             # noqa: E402
from src.multipos import load_wordnet_multipos, node_type                # noqa: E402
from src.phrase_vector import PhraseLayout                               # noqa: E402
from src.semantic_vectors import tokens                                  # noqa: E402
from src.vector_scale import memory_stats, vector_collisions             # noqa: E402

WNDIR = os.path.join(ROOT, "data", "wordnet")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--sample", type=int, default=120)
    ap.add_argument("--features", type=int, default=0)     # top-K признаков (0 = без ограничения)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "vector"))
    args = ap.parse_args()
    if not os.path.exists(os.path.join(WNDIR, "data.verb")):
        print(json.dumps({"skipped": "нет multi-POS WordNet"}, ensure_ascii=False))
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
    lex = set()
    for i in ids:
        lex |= set(tokens(" ".join(onto.labels.get(i, ())) + " " + onto.glosses.get(i, "")))
    fs = dict(concept_feature_sets(onto, ids, lex))
    fs = {i: set(fs.get(i, ())) | {f"type:{node_type(onto, i)}"} for i in ids}
    dim_uncapped = len({f for s in fs.values() for f in s})
    if args.features:
        fs, _ = cap_features(fs, args.features)
    cf = ConceptFeatures(fs)
    nouns = [i for i in ids if node_type(onto, i) == "entity"]
    verbs = [i for i in ids if node_type(onto, i) == "action"]
    L = PhraseLayout(cf)
    mem = FractalMemory(L)

    corpus = []
    while len(corpus) < args.n and len(nouns) >= 2 and verbs:
        if corpus and rng.random() < 0.5:                      # половина — повторы
            corpus.append(corpus[int(rng.integers(0, len(corpus)))])
            continue
        pred = verbs[int(rng.integers(len(verbs)))]
        a = nouns[int(rng.integers(len(nouns)))]
        b = nouns[int(rng.integers(len(nouns)))]
        if a != b:
            corpus.append({"pred": pred, "agent": a, "patient": b})

    steps = sorted(set([max(1, args.n // 5), 2 * args.n // 5, 3 * args.n // 5,
                        4 * args.n // 5, args.n]))
    curve, stored = [], 0
    for cp in steps:
        while stored < cp:
            mem.remember(corpus[stored], f"p{stored}")
            stored += 1
        coll = vector_collisions(mem.vectors())
        idx = rng.choice(len(mem), size=min(args.sample, len(mem)), replace=False)
        slots = mem.slots_list()
        qs = [(slots[int(i)], f"p{int(i)}") for i in idx]
        forms = mem.forms()
        fr = [mem.gv.size(forms[int(i)]) for i in idx]
        pr = [mem.gv.size(mem.gv.encode(forms[int(i)])) for i in idx]
        curve.append({"n": stored, "distinct": coll["distinct"], "collisions": coll["collisions"],
                      "recall@1": memory_stats(mem, qs)["at1"], "forms_in_G": len(mem.gv.defs),
                      "mean_prog_over_form": sum(pr) / max(1, sum(fr))})

    os.makedirs(args.out, exist_ok=True)
    res = {"n": args.n, "nouns": len(nouns), "verbs": len(verbs),
           "features": int(cf.basis.space.dim), "features_uncapped": dim_uncapped, "curve": curve}
    if args.save:
        path = os.path.join(args.out, "corpus_memory.json")
        res["save_sha256"] = mem.save(path)
        res["save_bytes"] = os.path.getsize(path)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
