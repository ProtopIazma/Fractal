# ==============================================================================
# ФАЙЛ: run_generator_eval.py
# НАЗНАЧЕНИЕ: Сравнение генераторов признаков (one-hot vs hashed/плотные) на предложениях/памяти.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §7, docs/SPEC_VECTORS.md.
# ==============================================================================
"""Сравнение носителей генераторов: ``onehot`` (независимые разряды) vs ``hashed`` (плотные).

Оба обязаны сохранять свойства слоя (различие ролей, коллизия мешка, инвариантность к синониму,
``recall@1`` памяти); измеряем также коллизии векторов слов.

Пример:  .\\.venv\\Scripts\\python.exe scripts\\run_generator_eval.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.fractal_features import ConceptFeatures                          # noqa: E402,F401
from src.fractal_memory import FractalMemory                              # noqa: E402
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
_BASE = ["dog", "chase", "cat"]
_PERM = ["cat", "chase", "dog"]
_MOD = ["big", "dog", "chase", "cat"]


def _find(onto, prefix: str, lemma: str):
    for nid in onto.node_ids:
        if nid.startswith(prefix + ":") and lemma in [str(l).lower() for l in onto.labels.get(nid, ())]:
            return nid
    return None


def _one(mode, onto, ids, lex):
    vm = VectorModel(onto, lex, ids=ids, mode=mode)
    L = vm.layout
    words = [w for w in (_NOUNS + _VERBS + _ADJS) if vm.has(w)]
    coll = vector_collisions([vm.word_vector(w) for w in words])
    base = assign_roles(_BASE, vm.wv)
    perm = assign_roles(_PERM, vm.wv)
    mod = assign_roles(_MOD, vm.wv)
    did = vm.wv.senses("dog")[0]
    syn = next((str(x).lower() for x in onto.labels.get(did, ()) if str(x).lower() != "dog"), None)
    sl = assign_roles([syn, "chase", "cat"], vm.wv) if syn else base
    m = FractalMemory(L)
    for i, s in enumerate((base, perm, mod)):
        m.remember(s, f"p{i}")
    qs = [(base, "p0"), (perm, "p1"), (mod, "p2")]
    return {
        "dim": int(vm.concepts.basis.space.dim), "q": int(L.q),
        "word_collisions": coll["collisions"], "words": coll["n"],
        "synonym_dp": L.distance(L.encode(base), L.encode(sl)),
        "perm_dp": L.distance(L.encode(base), L.encode(perm)),
        "perm_bag_dp": _bag(L, base).distance(_bag(L, perm)),
        "modifier_dp": L.distance(L.encode(base), L.encode(mod)),
        "recall@1": memory_stats(m, qs)["at1"],
    }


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

    res = {mode: _one(mode, onto, ids, lex) for mode in ("onehot", "hashed")}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "generator_eval_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
