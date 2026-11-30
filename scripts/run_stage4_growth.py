# ==============================================================================
# ФАЙЛ: run_stage4_growth.py
# НАЗНАЧЕНИЕ: Рост + Γ_p: восстановление q-арной структуры, MDL-кривая.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — Γ_p-релаксация и рост дерева (жадное разбиение по остатку + MDL).

1) Синтетика — **unit-проверка АЛГОРИТМА**: цель ``D*`` строится из q-арного дерева,
   поэтому ``ρ=1.000`` ожидается по построению (тавтологично) и НЕ является показателем
   качества. Главный результат роста — на реальном остатке: ``run_stage4_growth_real.py``.
2) Реальная модель: Γ_p-релаксация, доля нецелых уровней до/после и **цена** (Δfit).

Остановка роста подтверждается hold-out (``--val-frac``): сплит принимается, только если
улучшает train-остаток и не ухудшает val-остаток (иначе ``λ`` — магическое число).

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\run_stage4_growth.py --val-frac 0.3
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.berkovich_model import BerkovichModel                          # noqa: E402
from src.ontology_io import Ontology                                    # noqa: E402
from src.padic_growth import grow_tree                                # noqa: E402
from src.padic_object import build_padic_tree                           # noqa: E402
from src.stage4_eval import spearman                                    # noqa: E402


def _qary_onto(q, depth):
    n = (q ** (depth + 1) - 1) // (q - 1)
    parents = [-1] + [(i - 1) // q for i in range(1, n)]
    return Ontology(name="bt", node_ids=tuple(str(i) for i in range(n)),
                    labels={str(i): (str(i),) for i in range(n)},
                    parents={str(i): (() if parents[i] == -1 else (str(parents[i]),))
                             for i in range(n)})


def _target(q, depth):
    t = build_padic_tree(_qary_onto(q, depth), synthetic_root=False)
    leaves = [i for i, c in enumerate(t.children) if not c]
    m = len(leaves)
    D = np.array([[t.d_p(leaves[a], leaves[b]) for b in range(m)] for a in range(m)])
    return m, D


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-frac", type=float, default=0.3,
                    help="доля пар в hold-out для остановки роста (0 = как раньше: все в train)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ell", action="store_true",
                    help="подбирать 'мягкий остаток' leaf_ell (лист = точка типа III; иначе жёсткая модель)")
    args = ap.parse_args()

    lines = ["# Γ_p-релаксация + рост дерева (остаток + MDL)", ""]
    lines.append("(Синтетический блок ниже — unit-проверка АЛГОРИТМА: цель D* сама q-арная,")
    lines.append(" поэтому ρ=1.000 ожидается по построению. Главный результат — рост по")
    lines.append(" реальному остатку: scripts/run_stage4_growth_real.py.)")
    lines.append("")
    for q, depth in [(2, 3), (3, 2)]:
        m, Dstar = _target(q, depth)
        iu = np.triu_indices(m, 1)
        lines.append(f"target: q={q} depth={depth} items={m} (unit-check)")
        lines.append(f"  {'lam':>6s} {'nodes':>6s} {'cost_tr':>8s} {'cost_val':>9s} "
                     f"{'ell':>5s} {'rho(dp,D*)':>11s}")
        for lam in (0.0, 0.02, 0.1):
            tree, info = grow_tree(m, Dstar, q=q, lam=lam, max_nodes=4 * m, seed=args.seed,
                                   val_frac=args.val_frac, leaf_ell=None if args.ell else 0.0)
            Dg = np.asarray(info["D_hat"])              # метрика выращенного дерева (с leaf_ell)
            rho = spearman(Dg[iu], Dstar[iu])
            cval = info["cost_history_val"][-1] if info["cost_history_val"] else float("nan")
            lines.append(f"  {lam:6.2f} {info['n_nodes']:6d} {info['cost_history'][-1]:8.4f} "
                         f"{cval:9.4f} {info['leaf_ell']:5.2f} {rho:11.3f}")
        lines.append("")

    mp = None
    for cand in (os.path.join(ROOT, "models", "model_en"), os.path.join(ROOT, "results", "model_en")):
        if os.path.isdir(cand):
            mp = cand
            break
    if mp is not None:
        mod = BerkovichModel.load(mp)
        st = mod.gamma_relax()                       # Γ_p-релаксация + статистика (доли + цена)
        lines.append(f"[gamma] model_en: нецелых уровней до={st['frac_before']:.1%}, "
                     f"после Γ_p-релаксации={st['frac_after']:.1%}")
        lines.append(f"        цена релаксации: fit(d_B vs graph) {st['fit_before']:.4f} -> "
                     f"{st['fit_after']:.4f} (Δ={st['delta_fit']:+.4f})")
        lines.append("        (Γ_p: r=q^-ℓ в группе значений q^ℤ ⇔ узел = точка типа II; "
                     "обучение — в континууме, тип III)")

    out_dir = os.path.join(ROOT, "results", "stage4")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "growth_report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"report -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
