# ==============================================================================
# ФАЙЛ: run_diff_report.py
# НАЗНАЧЕНИЕ: Прогон D1-D5 (базис дифференций EN↔RU): разложение, сжатие, якоря, композиция.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §3, docs/SPEC_VECTORS.md.
# ==============================================================================
"""Прогон этапов D1-D5 векторного слоя на реальных онтологиях (WordNet EN + RuWordNet RU).

D1  разложение узлов на дифференции (``exact_frac``, базис Δ, наследование)
D2  сжатие базиса (``cluster_diffs`` — слияние синонимичных дифференций по корреляции рёбер)
D2b сжатие базиса в ГЕНЕРАТОРЫ по корреляции (``compress_basis``) — кривая «сжатие↔различимость»
D3  верификация взаимовычислимости внутри языка (EN и RU идентично)
D4  мост по общей лемме (surface; между EN и RU ожидаемо ≈0)
D4b ILI-провайдер: RU-лемма -> EN-offset (``omw-ru.tab``)
D5  якоря EN↔RU по offset + точная обратимая композиция в общем базисе генераторов

Пример:  .\\.venv\\Scripts\\python.exe scripts\\run_diff_report.py --limit 1500
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.cross_align import align_by_ili, align_diffs, cross_lingual_report  # noqa: E402
from src.diff_basis import (compress_basis, compression_curve, decompose_report,  # noqa: E402
                            language_frame, merged_report, own_features,
                            verify_languages)
from src.multipos import load_ruwordnet_multipos, load_wordnet_multipos      # noqa: E402

WNDIR = os.path.join(ROOT, "data", "wordnet")
RUDB = os.path.join(ROOT, "data", "ruwordnet", "ruwordnet.db")
RUTAB = os.path.join(ROOT, "data", "omw-ru.tab")


def _diffs_of(cf, edges):
    """``{узел: [own-дифференции]}`` из ISA-рёбер (первый родитель узла)."""
    out = {}
    for p, c in edges:
        out.setdefault(c, own_features(cf, p, c))
    return out


def _d4_summary(d):
    """Компактный вид D4 (полные списки слов не пишем в отчёт — только счётчики и примеры)."""
    return {"n_shared": d["n_shared"], "n_en": d["n_en"], "n_ru": d["n_ru"],
            "shared_frac": d["shared_frac"], "shared_sample": d["shared"][:10]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=1.0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "vector"))
    args = ap.parse_args()

    if not os.path.exists(RUDB) or not os.path.exists(RUTAB):
        print(json.dumps({"skipped": "нет RuWordNet/omw-ru.tab в data/"}, ensure_ascii=False))
        return 0

    en = load_wordnet_multipos(WNDIR)
    ru = load_ruwordnet_multipos(RUDB)

    cf_en, edges_en, ids_en = language_frame(en, args.limit, args.seed)
    cf_ru, edges_ru, ids_ru = language_frame(ru, args.limit, args.seed)
    diffs_en = _diffs_of(cf_en, edges_en)
    diffs_ru = _diffs_of(cf_ru, edges_ru)

    res = {
        "limit": args.limit, "seed": args.seed, "threshold": args.threshold,
        "n_en_ids": len(ids_en), "n_ru_ids": len(ids_ru),
        "D1_en": decompose_report(cf_en, edges_en),
        "D1_ru": decompose_report(cf_ru, edges_ru),
        "D2_en": merged_report(cf_en, edges_en, args.threshold),
        "D2_ru": merged_report(cf_ru, edges_ru, args.threshold),
        "D2b_en": compression_curve(cf_en, edges_en),
        "D2b_ru": compression_curve(cf_ru, edges_ru),
        "D3": verify_languages([("en", en, False), ("ru", ru, True)],
                               args.limit, args.seed, args.threshold),
        "D4": _d4_summary(align_diffs(diffs_en, diffs_ru, en, ru)),
        "D4b": align_by_ili(diffs_ru, RUTAB, en, pos="n"),
        "D5": cross_lingual_report(en, ru, RUTAB, args.limit, args.seed, pos="n"),
    }

    print(json.dumps(res, ensure_ascii=False, indent=2))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "diff_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
