# ==============================================================================
# ФАЙЛ: run_sentence_reconstruct.py
# НАЗНАЧЕНИЕ: Реконструкция из G: указатель -> форма -> слова (round-trip на реальных словах).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §7, docs/SPEC_VECTORS.md.
# ==============================================================================
"""Реконструкция: из программы указателей ``G`` восстанавливаем записанную фразу и её слова.

Проверяем: ``value(decode(prog)) == value(form)`` (безпотерянность) и **обратное чтение слов** —
блок каждой роли сопоставляется вектору понятия (по разрядам). Плюс чтение из памяти по ролям.

Пример:  .\\.venv\\Scripts\\python.exe scripts\\run_sentence_reconstruct.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.fractal_memory import FractalMemory                            # noqa: E402
from src.global_vector import GlobalVector                             # noqa: E402
from src.multipos import load_wordnet_multipos                         # noqa: E402
from src.role_parser import assign_roles                              # noqa: E402
from src.semantic_vectors import tokens                               # noqa: E402
from src.vector_model import VectorModel                              # noqa: E402

WNDIR = os.path.join(ROOT, "data", "wordnet")
_NOUNS = ("dog", "cat", "man", "woman", "bird", "food")
_VERBS = ("chase", "see", "eat")
_SENT = (["dog", "chase", "cat"], ["man", "see", "woman"], ["bird", "fly"])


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
    ids = [_find(onto, p, w) for p, ws in (("n", _NOUNS), ("v", _VERBS)) for w in ws]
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
    gv = GlobalVector(L.q)

    # индекс: вектор понятия -> слова (для обратного чтения блока)
    index: dict = {}
    for w in vm.wv.words:
        key = tuple(int(x) for x in vm.wv.vector(w).coords)
        index.setdefault(key, []).append(w)

    def recover(role, coords):
        a, b = L._role_slice(role)
        block = tuple(int(x) for x in coords[a:b])
        ws = index.get(block)
        return sorted(ws)[0] if ws else None

    mem = FractalMemory(L, gv)
    out = {"sentences": [], "recall_from_memory": {}}
    for i, sent in enumerate(_SENT):
        slots = assign_roles(sent, vm.wv)
        form = gv.form_of(L, slots)
        gv.record(form)
        mem.remember(slots, f"s{i}")
        prog = gv.encode(form)                                  # программа указателей
        dec = gv.decode(prog)                                   # разворот из G
        rec = {}
        for child in dec[1:]:
            role, coords = child[1], child[2]
            rec[role] = recover(role, coords)
        # совпадение по КОНЦЕПТУ (со-локация): синонимы одного синсета взаимозаменяемы
        colocated = {}
        for role, w_in in slots.items():
            w_in = w_in[-1] if isinstance(w_in, list) else w_in
            r = rec.get(role)
            colocated[role] = bool(r) and bool(set(vm.wv.senses(w_in)) & set(vm.wv.senses(r)))
        out["sentences"].append({
            "tokens": sent, "roles": slots, "prog_nodes": gv.size(prog),
            "lossless": gv.value(dec) == gv.value(form),
            "recovered": rec, "colocated": colocated, "recovered_ok": all(colocated.values()),
        })
    for i, sent in enumerate(_SENT):
        lab = mem.recall(assign_roles(sent, vm.wv), k=1)
        out["recall_from_memory"][f"s{i}"] = lab
    print(json.dumps(out, ensure_ascii=False, indent=2))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "sentence_reconstruct_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
