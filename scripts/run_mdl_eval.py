# ==============================================================================
# ФАЙЛ: run_mdl_eval.py
# НАЗНАЧЕНИЕ: MDL «указатель vs инлайн»: экономика G (когда ссылка дешевле инлайна).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §7, docs/SPEC_VECTORS.md.
# ==============================================================================
"""Экономика ``G``: критерий MDL «указатель vs инлайн» (описание vs ссылка).

Форма размера ``S`` при ``R`` вхождениях:
  * инлайн: ``R * S``;
  * словарь: ``S`` (записать один раз) + ``R * 1`` (ссылки).
Порог выгоды ``R*(S-1) > S`` ⇒ ``R* = ceil(S/(S-1))`` (для ``S=4`` — уже со 2-го раза).
Плюс кривая стоимости от порога ``min_ref_size``.

Пример:  .\\.venv\\Scripts\\python.exe scripts\\run_mdl_eval.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.global_vector import GlobalVector                             # noqa: E402
from src.multipos import load_wordnet_multipos                         # noqa: E402
from src.role_parser import assign_roles                              # noqa: E402
from src.semantic_vectors import tokens                               # noqa: E402
from src.vector_model import VectorModel                              # noqa: E402

WNDIR = os.path.join(ROOT, "data", "wordnet")
_NOUNS = ("dog", "cat", "man", "woman", "bird", "food")
_VERBS = ("chase", "see", "eat")
_ADJS = ("big",)
_TEMPLATES = (["dog", "chase", "cat"], ["man", "see", "woman"],
              ["bird", "fly"], ["big", "dog", "chase", "cat"])
_REPEATS = 3


def _find(onto, prefix, lemma):
    for nid in onto.node_ids:
        if nid.startswith(prefix + ":") and lemma in [str(l).lower() for l in onto.labels.get(nid, ())]:
            return nid
    return None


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
    vm = VectorModel(onto, lex, ids=ids)
    L = vm.layout

    corpus = list(_TEMPLATES) * _REPEATS
    gv0 = GlobalVector(L.q)
    forms = [gv0.form_of(L, assign_roles(s, vm.wv)) for s in corpus]
    inline_total = sum(gv0.size(f) for f in forms)          # полная стоимость инлайна

    by_m = {}
    for m in (1, 2, 3, 4):
        gv = GlobalVector(L.q, min_ref_size=m)
        for f in forms:
            gv.record(f)
        progs = [gv.encode(f) for f in forms]
        nodes = sum(gv.size(p) for p in progs)
        refs = sum(gv.n_refs(p) for p in progs)
        by_m[str(m)] = {"nodes": nodes, "refs": refs,
                        "ref_share": refs / max(1, nodes)}

    # порог выгоды для формы размера S
    breakeven = {str(S): int(math.ceil(S / (S - 1))) for S in (2, 3, 4, 5)}

    res = {"corpus": {"sentences": len(corpus), "distinct_templates": len(_TEMPLATES)},
           "inline_nodes": inline_total, "by_min_ref_size": by_m, "breakeven_R": breakeven,
           "note": "словарь: S + R*1 против инлайн R*S; выгода при R >= ceil(S/(S-1))"}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "mdl_eval_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
