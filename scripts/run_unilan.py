# ==============================================================================
# ФАЙЛ: run_unilan.py
# НАЗНАЧЕНИЕ: Сборка двуязычной модели unilan (EN↔RU) на общем базисе генераторов.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §3, docs/SPEC_VECTORS.md.
# ==============================================================================
"""Сборка `unilan` (EN↔RU): дифференции обоих языков отображаются в ОБЩИЙ базис по ILI-offset.

Эквиваленты (``dog``/``собака``) со-локализуются (один генератор ``ili:<offset>`` ⇒ один вектор);
языколокальные части (``en:*``/``ru:*``) остаются различиями. Модель сохраняется как ``vector.json``
(формат ``VectorModel``) — её можно открывать CLI ``fractal-ai vector-*``.

Пример:  .\\.venv\\Scripts\\python.exe scripts\\run_unilan.py --limit 1500
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.multipos import load_ruwordnet_multipos, load_wordnet_multipos  # noqa: E402
from src.unilan import build_unilan                                     # noqa: E402

WNDIR = os.path.join(ROOT, "data", "wordnet")
RUDB = os.path.join(ROOT, "data", "ruwordnet", "ruwordnet.db")
RUTAB = os.path.join(ROOT, "data", "omw-ru.tab")


def _sample(onto, limit: int, seed: int, pos: str = None):
    """Детерминированная подвыборка синсетов (+родители) — как ``language_frame``, но без признаков."""
    alln = [n for n in onto.node_ids if not n.startswith("__")]
    if pos is not None:
        alln = [n for n in alln if (":" not in n) or n.split(":", 1)[0] == pos]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(alln), size=min(limit, len(alln)), replace=False)
    ids = set()
    for i in pick:
        n = alln[int(i)]
        ids.add(n)
        for p in onto.parents.get(n, ()):
            if not p.startswith("__"):
                ids.add(p)
    return sorted(ids)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "vector_unilan"))
    ap.add_argument("--report", default=os.path.join(ROOT, "results", "vector", "unilan_report.txt"))
    ap.add_argument("--shared-only", action="store_true",
                    help="нормализовать базис: оставить только общие генераторы ili: (без en:/ru:)")
    args = ap.parse_args()

    if not os.path.exists(RUDB) or not os.path.exists(RUTAB):
        print(json.dumps({"skipped": "нет RuWordNet/omw-ru.tab в data/"}, ensure_ascii=False))
        return 0

    en = load_wordnet_multipos(WNDIR)
    ru = load_ruwordnet_multipos(RUDB)
    ids_en = _sample(en, args.limit, args.seed, pos=None)
    ids_ru = _sample(ru, args.limit, args.seed)

    vm, stats = build_unilan(en, ru, RUTAB, ids_en, ids_ru, pos=None,
                             shared_only=bool(args.shared_only))
    os.makedirs(args.out, exist_ok=True)
    sha = vm.save(os.path.join(args.out, "vector.json"))
    res = {"limit": args.limit, "seed": args.seed, "shared_only": bool(args.shared_only),
           "info": vm.info(), "sha256": sha, **stats}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
