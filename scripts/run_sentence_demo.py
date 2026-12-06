# ==============================================================================
# ФАЙЛ: run_sentence_demo.py
# НАЗНАЧЕНИЕ: End-to-end: реальные слова -> роли (по частям речи) -> вектор -> память/поиск.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §7, docs/SPEC_VECTORS.md.
# ==============================================================================
"""Демо: реальные предложения (EN WordNet) -> логическая ролевая форма -> вектор -> память.

Пример:  .\\.venv\\Scripts\\python.exe scripts\\run_sentence_demo.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.multipos import load_wordnet_multipos                       # noqa: E402
from src.role_parser import assign_roles                            # noqa: E402
from src.semantic_vectors import tokens                             # noqa: E402
from src.vector_model import VectorModel                            # noqa: E402

WNDIR = os.path.join(ROOT, "data", "wordnet")
_NOUNS = ("cat", "dog", "man", "woman", "bird", "food", "fish")
_VERBS = ("see", "chase", "eat", "run", "fly")
_ADJS = ("big", "small")
_SENTENCES = (["dog", "chase", "cat"],
              ["man", "see", "woman"],
              ["bird", "fly"],
              ["big", "dog", "chase", "cat"])


def _find(onto, prefix: str, lemma: str):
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

    out = {"resolved": {}, "sentences": [], "recall": {}}
    for w in _NOUNS + _VERBS + _ADJS:
        if vm.has(w):
            out["resolved"][w] = vm.type(w)

    for j, sent in enumerate(_SENTENCES):
        slots = assign_roles(sent, vm.wv)
        vec = vm.sentence_from_tokens(sent)
        vm.remember(slots, f"s{j}")
        out["sentences"].append({"tokens": sent, "roles": slots,
                                 "support": len(vec.support())})

    for j, sent in enumerate(_SENTENCES):
        out["recall"][f"s{j}"] = vm.recall(assign_roles(sent, vm.wv), k=1)

    print(json.dumps(out, ensure_ascii=False, indent=2))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "sentence_demo_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
