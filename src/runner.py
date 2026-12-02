# ==============================================================================
# ФАЙЛ: runner.py
# НАЗНАЧЕНИЕ: Роль ВОРКЕРА без онтологии: train-part / info (только numpy + ядро).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Воркерская часть CLI: обучение одной части и просмотр модели.

Здесь **нет** импорта онтологии (`ontology_io`) и всего, что от неё зависит (WordNet/RuWordNet,
`data/`), — поэтому этот модуль пригоден для публичной воркер-поставки (см. docs/PARALLEL.md):
воркеру достаточно ``numpy`` и каталога части.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List

from src.berkovich_model import BerkovichModel
from src.parallel import MANIFEST_NAME, train_part, update_manifest_entry

__all__ = ["cmd_train_part", "cmd_info", "add_worker_subparsers", "worker_parser", "main"]


def cmd_train_part(args) -> int:
    """ВОРКЕР: обучить ОДНУ часть (достаточно пакета и каталога части)."""
    model = BerkovichModel.load(args.part, strict=args.strict)
    train_part(model, epochs=int(args.epochs), route_weight=float(args.route_weight),
               seed=int(args.seed))
    model.save(args.part)
    part_name = os.path.basename(os.path.abspath(args.part.rstrip("/\\")))
    man_dir = args.manifest_dir or os.path.dirname(os.path.abspath(args.part.rstrip("/\\")))
    updated = None
    if os.path.isfile(os.path.join(man_dir, MANIFEST_NAME)):
        try:
            update_manifest_entry(man_dir, part_name)
            updated = os.path.join(man_dir, MANIFEST_NAME)
        except (FileNotFoundError, ValueError) as exc:      # манифест для воркера не обязателен
            print(f"[warn] манифест не обновлён: {exc}")
    loss = list(getattr(model.encoder, "loss_history_", []) or [])
    print(json.dumps({"part": part_name, "n_nodes": int(model.tree.n_nodes),
                      "loss": [round(loss[0], 4), round(loss[-1], 4)] if loss else [],
                      "manifest": updated}, ensure_ascii=False))
    return 0


def cmd_info(args) -> int:
    print(json.dumps(BerkovichModel.load(args.model, strict=args.strict).info(), ensure_ascii=False))
    return 0


def add_worker_subparsers(sub) -> None:
    """Добавить подкоманды роли воркера (train-part, info) в общий парсер."""
    tp = sub.add_parser("train-part", help="[ВОРКЕР] обучить одну часть")
    tp.add_argument("--part", required=True, help="каталог части (part_g)")
    tp.add_argument("--epochs", type=int, default=20)
    tp.add_argument("--route-weight", type=float, default=0.5)
    tp.add_argument("--seed", type=int, default=0)
    tp.add_argument("--manifest-dir", default=None,
                    help="где обновить sha256 части (по умолчанию — родитель части)")
    tp.add_argument("--strict", action="store_true")
    tp.set_defaults(func=cmd_train_part)

    inf = sub.add_parser("info", help="информация о модели/части")
    inf.add_argument("--model", required=True)
    inf.add_argument("--strict", action="store_true")
    inf.set_defaults(func=cmd_info)


def worker_parser() -> argparse.ArgumentParser:
    """Парсер воркер-CLI (``fractal-worker``): train-part / info."""
    ap = argparse.ArgumentParser(
        prog="fractal-worker",
        description="p-адический ИИ — ВОРКЕР: обучение одной части (нужен только numpy)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_worker_subparsers(sub)
    return ap


def main(argv: List[str] = None) -> int:
    """Точка входа ``fractal-worker`` (см. ``pyproject.toml``)."""
    args = worker_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
