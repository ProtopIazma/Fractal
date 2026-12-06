# ==============================================================================
# ФАЙЛ: run_feature_curve.py
# НАЗНАЧЕНИЕ: Кривая «размерность признаков (top-K) <-> качество» (свойства + recall@1).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §7, docs/SPEC_VECTORS.md.
# ==============================================================================
"""Кривая ограничения признаков: `K` (top-K) против свойств слоя и `recall@1` памяти.

Показывает колено «сколько признаков достаточно»: при росте `K` свойства сохраняются
(синоним=0, перестановка>0 при мешке=0), а `recall@1` корпуса стабилизируется.

Пример:  .\\.venv\\Scripts\\python.exe scripts\\run_feature_curve.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.fractal_memory import FractalMemory                             # noqa: E402
from src.multipos import load_wordnet_multipos                            # noqa: E402
from src.role_parser import assign_roles                                  # noqa: E402
from src.semantic_vectors import tokens                                   # noqa: E402
from src.vector_eval import _bag                                          # noqa: E402
from src.vector_model import VectorModel                                  # noqa: E402
from src.vector_scale import memory_stats, vector_collisions              # noqa: E402

WNDIR = os.path.join(ROOT, "data", "wordnet")
_NOUNS = ("dog", "cat", "man", "woman", "bird", "food")
_VERBS = ("chase", "see", "eat")
_ADJS = ("big",)
_K = (30, 100, 300, 1000, 0)                       # 0 = без ограничения
_M = 400                                           # предложений в корпусе


def _find(onto, prefix, lemma):
    for nid in onto.node_ids:
        if nid.startswith(prefix + ":") and lemma in [str(l).lower() for l in onto.labels.get(nid, ())]:
            return nid
    return None


def _row(onto, ids, lex, K, seed=0):
    vm = VectorModel(onto, lex, ids=ids, max_features=(K or None))
    L = vm.layout
    base = assign_roles(["dog", "chase", "cat"], vm.wv)
    perm = assign_roles(["cat", "chase", "dog"], vm.wv)
    unrel = assign_roles(["man", "see", "woman"], vm.wv)
    did = vm.wv.senses("dog")[0] if vm.wv.senses("dog") else None
    syn = next((str(x).lower() for x in onto.labels.get(did, ()) if str(x).lower() != "dog"), None) if did else None
    syn_slots = assign_roles([syn, "chase", "cat"], vm.wv) if syn else base
    vb = L.encode(base)
    row = {"K": K or "full", "dc": int(vm.concepts.basis.space.dim), "words": len(vm.wv.words),
           "syn_zero": L.distance(vb, L.encode(syn_slots)) == 0.0,
           "perm_pos": L.distance(vb, L.encode(perm)) > 0.0,
           "bag_zero": _bag(L, base).distance(_bag(L, perm)) == 0.0,
           "unrel_pos": L.distance(vb, L.encode(unrel)) > 0.0}
    # корпус -> память
    nouns = [w for w in vm.wv.words if vm.type(w) == "entity"]
    verbs = [w for w in vm.wv.words if vm.type(w) == "action"]
    rng = np.random.default_rng(seed)
    corpus = []
    while len(corpus) < _M and len(nouns) >= 2 and verbs:
        if corpus and rng.random() < 0.5:
            corpus.append(corpus[int(rng.integers(0, len(corpus)))])
            continue
        a, b = nouns[int(rng.integers(len(nouns)))], nouns[int(rng.integers(len(nouns)))]
        if a != b:
            corpus.append({"pred": verbs[int(rng.integers(len(verbs)))], "agent": a, "patient": b})
    mem = FractalMemory(L)
    for i, s in enumerate(corpus):
        mem.remember(s, f"p{i}")
    coll = vector_collisions(mem.vectors())
    idx = rng.choice(len(mem), size=min(100, len(mem)), replace=False) if len(mem) else []
    qs = [(mem.slots_list()[int(i)], f"p{int(i)}") for i in idx]
    row["recall@1"] = memory_stats(mem, qs)["at1"] if qs else float("nan")
    row["frac_unique"] = coll["frac_unique"]
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "vector"))
    args = ap.parse_args()
    if not os.path.exists(os.path.join(WNDIR, "data.verb")):
        print(json.dumps({"skipped": "нет multi-POS WordNet"}, ensure_ascii=False))
        return 0
    onto = load_wordnet_multipos(WNDIR)
    ids = [_find(onto, p, w) for p, ws in (("n", _NOUNS), ("v", _VERBS), ("a", _ADJS)) for w in ws]
    ids = [i for i in ids if i]
    for i in list(ids):
        for p in onto.parents.get(i, ()):
            if not p.startswith("__"):
                ids.append(p)
    ids = sorted(set(ids))
    lex = set()
    for i in ids:
        lex |= set(tokens(" ".join(onto.labels.get(i, ())) + " " + onto.glosses.get(i, "")))
    rows = [_row(onto, ids, lex, K) for K in _K]
    res = {"M": _M, "rows": rows}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "feature_curve_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
