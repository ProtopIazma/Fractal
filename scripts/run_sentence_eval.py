# ==============================================================================
# ФАЙЛ: run_sentence_eval.py
# НАЗНАЧЕНИЕ: Скоринг предложений: синоним/модификатор/перестановка vs несвязанные (реальные EN).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §7, docs/SPEC_VECTORS.md.
# ==============================================================================
"""Proxy-скоринг предложений на реальных словах (EN WordNet).

Меряем ролевую `d_p` (``PhraseLayout.distance``) от базового «dog chase cat» до вариантов:
синоним (co-location), модификатор (+прил.), перестановка ролей, несвязанное. Ожидание:
syn ≤ mod < perm/unrel; а мешок слов НЕ различает перестановку (``bag_d = 0``).

Пример:  .\\.venv\\Scripts\\python.exe scripts\\run_sentence_eval.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.multipos import load_wordnet_multipos                       # noqa: E402
from src.role_parser import EN_CUES, assign_roles                    # noqa: E402
from src.semantic_vectors import tokens                             # noqa: E402
from src.vector_eval import _bag                                    # noqa: E402
from src.vector_model import VectorModel                            # noqa: E402

WNDIR = os.path.join(ROOT, "data", "wordnet")
_NOUNS = ("dog", "cat", "man", "woman", "bird", "food")
_VERBS = ("chase", "see", "eat")
_ADJS = ("big",)
_BASE = ["dog", "chase", "cat"]


def _find(onto, prefix: str, lemma: str):
    for nid in onto.node_ids:
        if nid.startswith(prefix + ":") and lemma in [str(l).lower() for l in onto.labels.get(nid, ())]:
            return nid
    return None


def _go(onto):                                       # генератор (lemma -> id) под _find
    return onto


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "vector"))
    args = ap.parse_args()
    if not os.path.exists(os.path.join(WNDIR, "data.verb")):
        print(json.dumps({"skipped": "нет multi-POS WordNet"}, ensure_ascii=False))
        return 0

    onto = load_wordnet_multipos(WNDIR)
    ids = []
    for w in _NOUNS:
        ids.append(_find(onto, "n", w))
    for w in _VERBS:
        ids.append(_find(onto, "v", w))
    for w in _ADJS:
        ids.append(_find(onto, "a", w))
    ids = [i for i in ids if i]
    for i in list(ids):
        for p in onto.parents.get(i, ()):
            if not p.startswith("__"):
                ids.append(p)
    ids = sorted(set(ids))
    lex = set()
    for i in ids:
        lex |= set(tokens(" ".join(onto.labels.get(i, ())) + " " + onto.glosses.get(i, "")))
    vm = VectorModel(onto, lex, ids=ids)
    L = vm.layout

    # синоним = другая лемма того же синсета, что и "dog"
    did = vm.wv.senses("dog")[0]
    syn = next((str(x).lower() for x in onto.labels.get(did, ()) if str(x).lower() != "dog"), None)

    variants = {
        "synonym": ([syn, "chase", "cat"], None) if syn else None,
        "modifier": (["big", "dog", "chase", "cat"], None),
        "permutation": (["cat", "chase", "dog"], None),
        "unrelated": (["man", "see", "woman"], None),
        "recipient": (["dog", "chase", "cat", "to", "bird"], EN_CUES),
        "instrument": (["dog", "chase", "cat", "with", "bird"], EN_CUES),
        "location": (["dog", "chase", "cat", "in", "bird"], EN_CUES),
    }
    base_slots = assign_roles(_BASE, vm.wv)
    vb = L.encode(base_slots)
    bag_b = _bag(L, base_slots)

    out: dict = {"base": _BASE, "synonym_lemma": syn, "distances": {}}
    for name, v in variants.items():
        if not v:
            out["distances"][name] = None
            continue
        toks, cues = v
        slots = assign_roles(toks, vm.wv, cues=cues)
        vv = L.encode(slots)
        out["distances"][name] = {"tokens": toks, "roles": slots, "d_p": L.distance(vb, vv),
                                  "bag_d": bag_b.distance(_bag(L, slots))}

    d = out["distances"]
    out["checks"] = {
        "synonym_zero": d["synonym"]["d_p"] == 0.0,
        "modifier_positive": d["modifier"]["d_p"] > 0.0,
        "permutation_positive": d["permutation"]["d_p"] > 0.0,
        "bag_permutation_zero": d["permutation"]["bag_d"] == 0.0,
        "unrelated_positive": d["unrelated"]["d_p"] > 0.0,
    }
    out["ok"] = all(out["checks"].values())
    print(json.dumps(out, ensure_ascii=False, indent=2))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "sentence_eval_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
