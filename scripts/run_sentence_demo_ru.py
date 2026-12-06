# ==============================================================================
# ФАЙЛ: run_sentence_demo_ru.py
# НАЗНАЧЕНИЕ: RU end-to-end (RuWordNet): слова -> роли (adj_pos=post) -> вектор -> G -> слова.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §7, docs/SPEC_VECTORS.md.
# ==============================================================================
"""RU end-to-end: русские слова -> роли по частям речи (прил. ПОСЛЕ сущ., ``adj_pos='post'``) ->
вектор -> память/`G` -> реконструкция слов (со-локация).

Пример:  .\\.venv\\Scripts\\python.exe scripts\\run_sentence_demo_ru.py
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
from src.multipos import load_ruwordnet_multipos                       # noqa: E402
from src.role_parser import assign_roles                              # noqa: E402
from src.semantic_vectors import tokens                               # noqa: E402
from src.vector_model import VectorModel                              # noqa: E402

RUDB = os.path.join(ROOT, "data", "ruwordnet", "ruwordnet.db")
_NOUNS = ("собака", "кошка", "человек", "женщина", "птица", "еда")
_VERBS = ("гнать", "видеть", "есть", "лететь", "бежать")
_ADJS = ("большой",)
_SENT = (["собака", "гнать", "кошка"],
         ["человек", "видеть", "женщина"],
         ["птица", "лететь"],
         ["собака", "гнать", "кошка", "большой"])   # RU: прил. ПОСЛЕ сущ. -> к "кошка"


def _find(onto, prefix, lemma):
    lemma = lemma.lower()
    for nid in onto.node_ids:
        if nid.endswith("-" + prefix) and lemma in [str(l).lower() for l in onto.labels.get(nid, ())]:
            return nid
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "vector"))
    args = ap.parse_args()
    if not os.path.exists(RUDB):
        print(json.dumps({"skipped": "нет RuWordNet"}, ensure_ascii=False))
        return 0

    onto = load_ruwordnet_multipos(RUDB)
    ids = [_find(onto, p, w) for p, ws in (("N", _NOUNS), ("V", _VERBS), ("A", _ADJS)) for w in ws]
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
    mem = FractalMemory(L, gv)

    index: dict = {}
    for w in vm.wv.words:
        index.setdefault(tuple(int(x) for x in vm.wv.vector(w).coords), []).append(w)

    def recover(role, coords):
        a, b = L._role_slice(role)
        ws = index.get(tuple(int(x) for x in coords[a:b]))
        return sorted(ws)[0] if ws else None

    out = {"resolved": {}, "sentences": [], "recall": {}}
    for w in _NOUNS + _VERBS + _ADJS:
        if vm.has(w):
            out["resolved"][w] = vm.type(w)

    for j, sent in enumerate(_SENT):
        slots = assign_roles(sent, vm.wv, adj_pos="post")
        form = gv.form_of(L, slots)
        gv.record(form)
        mem.remember(slots, f"s{j}")
        dec = gv.decode(gv.encode(form))
        rec = {c[1]: recover(c[1], c[2]) for c in dec[1:]}
        colocated = {}
        for role, w_in in slots.items():
            w_in = w_in[-1] if isinstance(w_in, list) else w_in
            r = rec.get(role)
            colocated[role] = bool(r) and bool(set(vm.wv.senses(w_in)) & set(vm.wv.senses(r)))
        out["sentences"].append({"tokens": sent, "roles": slots, "recovered": rec,
                                 "lossless": gv.value(dec) == gv.value(form),
                                 "recovered_ok": all(colocated.values())})
    for j, sent in enumerate(_SENT):
        out["recall"][f"s{j}"] = mem.recall(assign_roles(sent, vm.wv, adj_pos="post"), k=1)

    print(json.dumps(out, ensure_ascii=False, indent=2))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "sentence_demo_ru_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
