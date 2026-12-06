# ==============================================================================
# ФАЙЛ: run_vector_demo.py
# НАЗНАЧЕНИЕ: Демо векторного слоя на реальных словах (слова -> предложения -> память).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §7, docs/SPEC_VECTORS.md.
# ==============================================================================
"""Демо: реальные слова -> векторы -> предложения -> ассоциативная память (EN WordNet).

Пример:  .\\.venv\\Scripts\\python.exe scripts\\run_vector_demo.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.multipos import load_wordnet_multipos                       # noqa: E402
from src.vector_model import VectorModel                             # noqa: E402

WNDIR = os.path.join(ROOT, "data", "wordnet")
_NOUNS = ("man", "woman", "boy", "girl", "person")
_VERBS = ("see", "run", "eat")
_LEX = {"human", "male", "female", "adult", "child", "person", "man", "woman", "boy", "girl",
        "see", "run", "eat", "perceive", "motion", "consume", "food", "act", "body", "organ"}


def _find(onto, prefix: str, lemma: str):
    lemma = lemma.lower()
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
    ids = [i for i in ids if i]
    for i in list(ids):
        for p in onto.parents.get(i, ()):
            if not p.startswith("__"):
                ids.append(p)
    vm = VectorModel(onto, _LEX, ids=sorted(set(ids)))

    out = {"words": {}, "recall": {}}
    for w in _NOUNS + _VERBS:
        if vm.has(w):
            out["words"][w] = {"type": vm.type(w), "support": len(vm.word_vector(w).support())}

    sentences = [{"pred": "see", "agent": "man", "patient": "woman"},
                 {"pred": "see", "agent": "woman", "patient": "man"},
                 {"pred": "run", "agent": "boy"}]
    for j, s in enumerate(sentences):
        vm.remember(s, f"s{j}")
    for j, s in enumerate(sentences):
        out["recall"][f"s{j}"] = vm.recall(s, k=1)
    out["info"] = vm.info()

    print(json.dumps(out, ensure_ascii=False, indent=2))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "vector_demo_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
