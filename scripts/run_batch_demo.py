# ==============================================================================
# ФАЙЛ: run_batch_demo.py
# НАЗНАЧЕНИЕ: Сводный отчёт EN+RU: слова -> роли -> вектор -> G -> реконструкция/память.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §7, docs/SPEC_VECTORS.md.
# ==============================================================================
"""Батч-демо двух языков (EN WordNet + RU RuWordNet): роли, модификаторы, `G`, реконструкция.

Пример:  .\\.venv\\Scripts\\python.exe scripts\\run_batch_demo.py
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
from src.multipos import load_ruwordnet_multipos, load_wordnet_multipos  # noqa: E402
from src.role_parser import EN_CUES, RU_CUES, assign_roles             # noqa: E402
from src.semantic_vectors import tokens                               # noqa: E402
from src.vector_model import VectorModel                              # noqa: E402

WNDIR = os.path.join(ROOT, "data", "wordnet")
RUDB = os.path.join(ROOT, "data", "ruwordnet", "ruwordnet.db")

_EN = {"load": lambda: load_wordnet_multipos(WNDIR), "req": os.path.join(WNDIR, "data.verb"),
       "match": "pre", "pos": {"n": "n", "v": "v", "a": "a"}, "adj_pos": "pre", "cues": EN_CUES,
       "nouns": ("dog", "cat", "man", "woman", "bird"), "verbs": ("chase", "see", "eat"),
       "adjs": ("big",),
       "sentences": (["dog", "chase", "cat"], ["man", "see", "woman"], ["big", "dog", "chase", "cat"],
                     ["dog", "chase", "cat", "with", "bird"])}
_RU = {"load": lambda: load_ruwordnet_multipos(RUDB), "req": RUDB,
       "match": "suf", "pos": {"n": "N", "v": "V", "a": "A"}, "adj_pos": "post", "cues": RU_CUES,
       "nouns": ("собака", "кошка", "человек", "женщина", "птица"),
       "verbs": ("гнать", "видеть", "есть"), "adjs": ("большой",),
       "sentences": (["собака", "гнать", "кошка"], ["человек", "видеть", "женщина"],
                     ["собака", "гнать", "кошка", "большой"], ["собака", "гнать", "кошка", "с", "птица"])}


def _find(onto, prefix, lemma, match):
    lemma = lemma.lower()
    for nid in onto.node_ids:
        ok = nid.startswith(prefix + ":") if match == "pre" else nid.endswith("-" + prefix)
        if ok and lemma in [str(l).lower() for l in onto.labels.get(nid, ())]:
            return nid
    return None


def _run(cfg):
    onto = cfg["load"]()
    ids = []
    for kind in ("n", "v", "a"):
        for w in cfg[kind + ("ouns" if kind == "n" else "erbs" if kind == "v" else "djs")]:
            ids.append(_find(onto, cfg["pos"][kind], w, cfg["match"]))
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
        ws = index.get(tuple(int(x) for x in coords))     # coords = блок роли (dc)
        return sorted(ws)[0] if ws else None

    rows = []
    for j, sent in enumerate(cfg["sentences"]):
        slots = assign_roles(sent, vm.wv, adj_pos=cfg["adj_pos"], cues=cfg["cues"])
        form = gv.form_of(L, slots)
        gv.record(form)
        mem.remember(slots, f"s{j}")
        dec = gv.decode(gv.encode(form))
        rec = {c[1]: recover(c[1], c[2]) for c in dec[1:]}
        rows.append({"roles": slots, "recovered": rec,
                     "lossless": gv.value(dec, L) == gv.value(form, L),
                     "recall@1": mem.recall(assign_roles(sent, vm.wv, adj_pos=cfg["adj_pos"],
                                                         cues=cfg["cues"]), 1)[0][0]})
    return {"forms": len(gv.defs), "sentences": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "vector"))
    args = ap.parse_args()
    res = {}
    for name, cfg in (("en", _EN), ("ru", _RU)):
        res[name] = _run(cfg) if os.path.exists(cfg["req"]) else {"skipped": "нет данных"}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "batch_demo_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
