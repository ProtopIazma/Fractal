# ==============================================================================
# ФАЙЛ: run_sentence_serialize.py
# НАЗНАЧЕНИЕ: Сериализация предложений в G: сжатие фразы в программу указателей (архиватор).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §7, docs/SPEC_VECTORS.md.
# ==============================================================================
"""Сериализация предложений в ``G``: фраза → программа указателей (как в архиваторе).

Записываем предложения в ``G``, затем ``encode`` сжимает каждую форму: общие подформы (слоты)
становятся **указателями** (refs). Меряем длину программы vs полной формы (и vs числа токенов),
проверяем безпотерянность ``value(decode(prog)) == value(form)``.

Пример:  .\\.venv\\Scripts\\python.exe scripts\\run_sentence_serialize.py
"""
from __future__ import annotations

import argparse
import json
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
_SENT = (["dog", "chase", "cat"],
         ["man", "see", "woman"],
         ["bird", "fly"],
         ["big", "dog", "chase", "cat"],
         ["dog", "chase", "cat"])            # повтор -> должен сжаться в 1 указатель
_NEW = ["cat", "chase", "dog"]              # новое предложение после записи (общие слоты -> refs)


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
    gv = GlobalVector(L.q)

    def form(sent):
        return gv.form_of(L, assign_roles(sent, vm.wv))

    forms = [form(s) for s in _SENT]
    inline = [gv.size(gv.encode(f)) for f in forms]      # до записи: инлайн
    for f in forms:
        gv.record(f)                                     # словарь форм
    rows = []
    for t, f, il in zip(_SENT, forms, inline):
        p = gv.encode(f)
        rows.append({"tokens": len(t), "form_nodes": gv.size(f), "inline_nodes": il,
                     "prog_nodes": gv.size(p), "refs": gv.n_refs(p),
                     "lossless": gv.value(gv.decode(p)) == gv.value(f)})
    # новое предложение после записи (общие слоты -> указатели)
    nf = form(_NEW)
    np_ = gv.encode(nf)
    new_row = {"tokens": len(_NEW), "form_nodes": gv.size(nf), "prog_nodes": gv.size(np_),
               "refs": gv.n_refs(np_), "lossless": gv.value(gv.decode(np_)) == gv.value(nf)}

    tot_form = sum(r["form_nodes"] for r in rows)
    tot_prog = sum(r["prog_nodes"] for r in rows)
    res = {"forms_in_G": len(gv.defs), "sentences": rows, "new_sentence": new_row,
           "mean_prog_over_form": tot_prog / max(1, tot_form),
           "all_lossless": all(r["lossless"] for r in rows) and new_row["lossless"]}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "sentence_serialize_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
