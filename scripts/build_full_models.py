# ==============================================================================
# ФАЙЛ: build_full_models.py
# НАЗНАЧЕНИЕ: Собрать ПОЛНЫЕ языковые модели (EN/RU) из онтологий (без лимита).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §3, docs/SPEC_VECTORS.md.
# ==============================================================================
"""Полные языковые модели: EN (WordNet, все POS) и RU (RuWordNet) — БЕЗ лимита узлов.

Строит p-адическое дерево по ВСЕЙ онтологии (+типовые корни), неизученный энкодер (θ=ℓ=0;
структурная модель — для classify/place и как база `unilan`) и сохраняет ``models/model_<lang>_full``.
Полное обучение энкодера O(n²) на 10⁵ узлов не делается (невыполнимо); это словник-структура.

Пример:  .\\.venv\\Scripts\\python.exe scripts\\build_full_models.py --lang en
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.berkovich_encoder import BerkovichEncoder                       # noqa: E402
from src.berkovich_model import BerkovichModel                          # noqa: E402
from src.multipos import load_ruwordnet_multipos, load_wordnet_multipos  # noqa: E402
from src.padic_object import build_padic_tree                           # noqa: E402

WNDIR = os.path.join(ROOT, "data", "wordnet")
RUDB = os.path.join(ROOT, "data", "ruwordnet", "ruwordnet.db")


def build(lang: str, out: str) -> dict:
    t0 = time.time()
    onto = load_wordnet_multipos(WNDIR) if lang == "en" else load_ruwordnet_multipos(RUDB)
    t_load = time.time() - t0
    t1 = time.time()
    tree = build_padic_tree(onto, synthetic_root=False)        # multipos уже с корнем __root__
    t_tree = time.time() - t1
    enc = BerkovichEncoder(tree.n_nodes, dim=max(2, tree.max_depth), q=tree.q, seed=0)
    model = BerkovichModel(tree, enc, lang=lang, root=tree.ids[0], glosses=onto.glosses)
    t2 = time.time()
    sha = model.save(out)
    t_save = time.time() - t2
    return {"lang": lang, "out": out, "n_nodes": int(tree.n_nodes), "q": int(tree.q),
            "dim": int(enc.dim), "max_depth": int(tree.max_depth),
            "t_load_s": round(t_load, 1), "t_tree_s": round(t_tree, 1), "t_save_s": round(t_save, 1),
            "sha256": sha}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en", choices=["en", "ru"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(ROOT, "models", f"model_{args.lang}_full")
    res = build(args.lang, out)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
