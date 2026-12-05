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
from src.fsutil import sha256_file
from src.parallel import (MANIFEST_NAME, read_manifest, train_part, update_manifest_entry)
from src.train_session import STATE_NAME, clear_state, load_state, train_session

__all__ = ["cmd_train_part", "cmd_train_all", "cmd_info", "add_worker_subparsers",
           "worker_parser", "main"]


def _verify_against_manifest(part_dir: str, manifest_dir: str) -> str:
    """Сверить `sha256` части с записанным в манифесте ДО обучения.

    Возвращает статус: ``"ok"`` (совпало), ``"absent"`` (нет манифеста/записи — не ошибка),
    ``"unknown"`` (нечего сверять), ``"mismatch"`` (файл подменён/обучен ранее) + предупреждения.
    """
    man_path = os.path.join(manifest_dir, MANIFEST_NAME)
    if not os.path.isfile(man_path):
        return "absent"
    try:
        man = read_manifest(manifest_dir)
    except (OSError, ValueError) as exc:                       # битый манифест — сверка пропущена
        print(f"[warn] манифест не прочитан: {exc}")
        return "absent"
    rel = os.path.basename(os.path.abspath(part_dir.rstrip("/\\")))
    npz = os.path.join(part_dir, "model.npz")
    for e in man.get("parts", ()):
        if os.path.basename(e.get("path", "")) == rel:
            if not os.path.isfile(npz):
                print(f"[warn] в {part_dir} нет model.npz — сверка невозможна")
                return "unknown"
            actual = sha256_file(npz)
            if e.get("sha256") and actual != e["sha256"]:
                print(f"[warn] sha256 части {rel} НЕ совпал с манифестом "
                      f"(ожидание {e['sha256'][:12]}…, факт {actual[:12]}…)")
                return "mismatch"
            return "ok"
    print(f"[warn] часть {rel} отсутствует в манифесте — сверка пропущена")
    return "absent"


def _write_report(part_dir: str, info: dict, args) -> str:
    """Записать текстовый отчёт обучения рядом с частью (``train_report.txt``)."""
    from src.train_session import write_report
    return write_report(part_dir, info, val_frac=getattr(args, "val_frac", None),
                        patience=getattr(args, "patience", None),
                        checkpoint=not getattr(args, "no_checkpoint", False))



def cmd_train_part(args) -> int:
    """ВОРКЕР: обучить ОДНУ часть (достаточно пакета и каталога части).

    Порядок: сверка sha256 с манифестом → загрузка → обучение с валидацией/ранней остановкой →
    сохранение → обновление манифеста → отчёт-файл.
    """
    part_dir = os.path.abspath(args.part.rstrip("/\\"))
    man_dir = args.manifest_dir or os.path.dirname(part_dir)
    status = _verify_against_manifest(part_dir, man_dir)
    if status == "mismatch" and not args.allow_tampered:
        previous = load_state(part_dir)
        if previous and previous.get("part") == os.path.basename(part_dir):
            # это наша же часть, обученная ранее (манифест мог не обновиться при обрыве)
            print("[warn] sha256 части отличается от манифеста: это результат прошлого обучения "
                  "— продолжаю по train_state.json")
        else:
            print("[error] часть не совпадает с манифестом; повторите с --allow-tampered, "
                  "если это осознанно", file=sys.stderr)
            return 3

    model = BerkovichModel.load(args.part, strict=args.strict)
    part_name = os.path.basename(part_dir)
    if getattr(args, "reset_progress", False):
        clear_state(part_dir)                      # начать заново (игнорировать паузу)
    try:
        info = train_session(
            model, epochs=int(args.epochs), route_weight=float(args.route_weight),
            seed=int(args.seed), val_frac=float(args.val_frac),
            patience=int(args.patience), checkpoint=not args.no_checkpoint,
            part_dir=part_dir, manifest_dir=man_dir,
            save_every=int(getattr(args, "save_every", 0) or 0),
            resume=not getattr(args, "no_resume", False))
    except KeyboardInterrupt:                      # мягкая пауза: сохранить прогресс
        try:
            model.save(part_dir)
            if os.path.isfile(os.path.join(man_dir, MANIFEST_NAME)):
                update_manifest_entry(man_dir, part_name)
        except Exception as exc:                   # noqa: BLE001
            print(f"[warn] не удалось сохранить прогресс: {exc}", file=sys.stderr)
        print(json.dumps({"part": part_name, "interrupted": True, "paused": True,
                          "hint": "продолжить: train-part без --reset-progress"},
                         ensure_ascii=False))
        return 130
    report = _write_report(part_dir, info, args) if not args.no_report else None
    print(json.dumps({"part": part_name, "n_nodes": int(model.tree.n_nodes),
                      "integrity": status,
                      "loss": [round(v, 4) if v == v else None for v in info["loss"]],
                      "val_loss": [round(v, 4) if v == v else None for v in info["val_loss"]],
                      "best_val": None if info["best_val"] != info["best_val"]
                      else round(info["best_val"], 4),
                      "epochs_done": info["epochs_done"], "stopped_early": info["stopped_early"],
                      "paused": info.get("paused", False),
                      "total_epoch": info.get("total_epoch"),
                      "resumed_from": info.get("resumed_from"),
                      "state": info.get("state"),
                      "report": report, "manifest": info.get("manifest")},
                     ensure_ascii=False))
    return 0


def cmd_train_all(args) -> int:
    """ВОРКЕР: обучить ВСЕ части каталога (``--parts-dir``) за один запуск.

    Порядок — по манифесту (``part_0..part_k``), иначе по именам подкаталогов ``part_*``.
    ``--fail-fast`` останавливает на первой ошибке; по умолчанию обучает всё, что сможет.
    """
    parts_dir = os.path.abspath(args.parts_dir.rstrip("/\\"))
    if not os.path.isdir(parts_dir):
        print(f"[error] нет каталога частей: {parts_dir}", file=sys.stderr)
        return 2
    names = []
    if os.path.isfile(os.path.join(parts_dir, MANIFEST_NAME)):
        try:
            names = [os.path.basename(e["path"]) for e in read_manifest(parts_dir).get("parts", ())]
        except (OSError, ValueError):
            names = []
    if not names:
        names = sorted(d for d in os.listdir(parts_dir)
                       if os.path.isdir(os.path.join(parts_dir, d)) and d.startswith("part_"))
    if not names:
        print(f"[error] в {parts_dir} нет частей", file=sys.stderr)
        return 2

    ok, failed = [], []
    for name in names:
        sub = argparse.Namespace(part=os.path.join(parts_dir, name), epochs=args.epochs,
                                 route_weight=args.route_weight, seed=args.seed,
                                 manifest_dir=args.manifest_dir or parts_dir,
                                 strict=args.strict, val_frac=args.val_frac,
                                 patience=args.patience, no_checkpoint=args.no_checkpoint,
                                 no_report=args.no_report, allow_tampered=args.allow_tampered,
                                 save_every=getattr(args, "save_every", 0),
                                 no_resume=getattr(args, "no_resume", False),
                                 reset_progress=getattr(args, "reset_progress", False))
        print(f"[train-all] === {name} ===")
        rc = cmd_train_part(sub)
        (ok if rc == 0 else failed).append(name)
        if rc != 0 and args.fail_fast:
            break
    print(json.dumps({"parts_dir": parts_dir, "trained": ok, "failed": failed},
                     ensure_ascii=False))
    return 0 if not failed else 1


def cmd_info(args) -> int:
    print(json.dumps(BerkovichModel.load(args.model, strict=args.strict).info(), ensure_ascii=False))
    return 0


def _add_common_train_flags(p) -> None:
    """Общие флаги обучения (для train-part и train-all)."""
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--route-weight", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-frac", type=float, default=0.15,
                   help="доля пар в валидационной выборке (0 = без валидации/остановки)")
    p.add_argument("--patience", type=int, default=0,
                   help="ранняя остановка: столько эпох без улучшения val_loss (0 = выключено)")
    p.add_argument("--no-checkpoint", action="store_true",
                   help="не сохранять лучший по val_loss чекпойнт (оставить последний)")
    p.add_argument("--no-report", action="store_true", help="не писать train_report.txt рядом с частью")
    p.add_argument("--allow-tampered", action="store_true",
                   help="продолжить, даже если sha256 части не совпал с манифестом")
    p.add_argument("--save-every", type=int, default=0,
                   help="автосохранение каждые N эпох (0 = только в конце) — прогресс не теряется")
    p.add_argument("--no-resume", action="store_true",
                   help="не продолжать с train_state.json (игнорировать сохранённый прогресс)")
    p.add_argument("--reset-progress", action="store_true",
                   help="удалить train_state.json/train_best.npz и начать обучение заново")
    p.add_argument("--manifest-dir", default=None,
                   help="где манифест (по умолчанию — родитель части)")
    p.add_argument("--strict", action="store_true")


def add_worker_subparsers(sub) -> None:
    """Добавить подкоманды роли воркера (train-part, train-all, info) в общий парсер."""
    tp = sub.add_parser("train-part", help="[ВОРКЕР] обучить одну часть")
    tp.add_argument("--part", required=True, help="каталог части (part_g)")
    _add_common_train_flags(tp)
    tp.set_defaults(func=cmd_train_part)

    ta = sub.add_parser("train-all", help="[ВОРКЕР] обучить ВСЕ части из каталога")
    ta.add_argument("--parts-dir", required=True, help="каталог с частями (part_0, part_1, ...)")
    ta.add_argument("--fail-fast", action="store_true", help="остановиться на первой ошибке")
    _add_common_train_flags(ta)
    ta.set_defaults(func=cmd_train_all)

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
