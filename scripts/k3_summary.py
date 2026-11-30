# ==============================================================================
# ФАЙЛ: k3_summary.py
# НАЗНАЧЕНИЕ: Сводка отчётов K3-v2 (results/stage4/k3v2_report*.txt) в одну таблицу.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Собрать все отчёты K3-v2 в сводку: файл → протокол/язык/размер → топ-MRR → вердикты.

Пишет ``results/stage4/k3_summary.txt`` и печатает её. Сам прогонов не делает — только сводит
то, что уже посчитано (чтобы сводка была воспроизводимой, а не копипастой).

Запуск:
    .\\.venv\\Scripts\\python.exe scripts\\k3_summary.py
"""
from __future__ import annotations

import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_HEADER = re.compile(r"protocol=(\S+)\s+lang=(\S+)\s+root=(\S+)\s+nodes=(\d+).*?epochs=(\d+)")
_ROW = re.compile(r"^([A-Za-z0-9_+.\-]+)\s+(\d+\.\d+)±")
_VERDICT = re.compile(r"^\s*(?:\(([A-Z])\)|\[legacy[^\]]*\])\s*(.*?)\s*=>\s*(\w+)")


def parse(path: str) -> dict:
    """Разобрать один отчёт K3-v2 в словарь (протокол/язык/модели/вердикты)."""
    lines = open(path, encoding="utf-8").read().splitlines()
    meta = {"file": os.path.basename(path), "protocol": "?", "lang": "?", "root": "?",
            "nodes": 0, "epochs": 0, "models": {}, "verdicts": []}
    head = _HEADER.search(lines[0]) if lines else None
    if head:
        meta.update(protocol=head.group(1), lang=head.group(2), root=head.group(3),
                    nodes=int(head.group(4)), epochs=int(head.group(5)))
    for ln in lines:
        m = _ROW.match(ln)
        if m:
            meta["models"][m.group(1)] = float(m.group(2))
            continue
        v = _VERDICT.search(ln)
        if v:
            tag = f"({v.group(1)})" if v.group(1) else "[legacy]"
            meta["verdicts"].append(f"{tag} {v.group(2).strip()[:44]} => {v.group(3)}")
    return meta


def main() -> int:
    files = sorted(glob.glob(os.path.join(ROOT, "results", "stage4", "k3v2_report*.txt")))
    lines = [f"# K3-v2 summary: {len(files)} отчёт(ов)", ""]
    if not files:
        lines.append("нет отчётов (запустите scripts/run_stage4_k3v2.py)")
    for path in files:
        m = parse(path)
        top = sorted(m["models"].items(), key=lambda kv: -kv[1])[:3]
        lines.append(f"{m['file']:34s} protocol={m['protocol']:4s} lang={m['lang']:3s} "
                     f"nodes={m['nodes']:5d} epochs={m['epochs']:3d}")
        lines.append("    top MRR: " + ", ".join(f"{k} {v:.4f}" for k, v in top))
        for v in m["verdicts"]:
            lines.append(f"    verdict: {v}")
        lines.append("")
    out_dir = os.path.join(ROOT, "results", "stage4")
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, "k3_summary.txt")
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"summary -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
