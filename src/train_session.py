# ==============================================================================
# ФАЙЛ: train_session.py
# НАЗНАЧЕНИЕ: Обучение части с паузой/продолжением: прогресс, автосохранение, состояние.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Обучающая сессия части: пауза, продолжение, автосохранение и прогресс.

Почему отдельный модуль: ``src/parallel.py`` входит в ``code_version`` (ядро), а пауза —
инфраструктурная возможность. Поэтому алгоритм здесь **повторяет** ``parallel.train_part``
шаг-в-шаг (те же пары по тому же seed, тот же ``encoder.fit(epochs=1)`` на эпоху, те же
``val_frac``/``patience``/``checkpoint``) и добавляет:

  * остановку по флагу ``should_stop`` **между эпохами** — уже обученные эпохи сохраняются;
  * автосохранение модели каждые ``save_every`` эпох (+ обновление манифеста);
  * файл состояния ``train_state.json`` рядом с частью: сколько эпох сделано всего,
    ``best_val``/``best_epoch``, счётчик ``patience`` — по нему сессия **продолжается**;
  * ``train_best.npz`` — веса лучшей эпохи, чтобы «лучший чекпойнт» переживал паузу
    (файл необязательный: ``load``/``merge`` используют только ``model.npz``/``model.json``);
  * ``best_val`` инициализируется качеством **загруженной** модели, поэтому чекпойнт не может
    сделать часть хуже, чем она была до запуска.

``code_version`` не меняется: энкодер, линия, дерево и ``parallel.py`` не тронуты.
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List

import numpy as np

from src.berkovich_encoder import build_routes, tree_targets
from src.parallel import MANIFEST_NAME, _val_loss, update_manifest_entry

__all__ = ["STATE_NAME", "BEST_NAME", "prepare_data", "load_state", "save_state",
           "clear_state", "train_session"]

STATE_NAME = "train_state.json"
BEST_NAME = "train_best.npz"
_NAN = float("nan")


def prepare_data(model, seed: int = 0, sample: int = 20000, val_frac: float = 0.15,
                 route_weight: float = 0.5) -> Dict:
    """Собрать пары/цели/валидацию/маршруты **ровно как** ``parallel.train_part``.

    Детерминированно по ``seed``: одинаковый seed ⇒ одинаковые train/val пары, поэтому
    продолжение сессии обучает ту же задачу.
    """
    t = model.tree
    n = t.n_nodes
    rng = np.random.default_rng(seed)
    edges = t.edges()
    ra = rng.integers(0, n, size=int(sample))
    rb = rng.integers(0, n, size=int(sample))
    keep = ra != rb
    ra, rb = ra[keep], rb[keep]
    ea = np.asarray([e[0] for e in edges], dtype=int)
    eb = np.asarray([e[1] for e in edges], dtype=int)
    pairs = np.stack([np.concatenate([ra, ea]), np.concatenate([rb, eb])], axis=1)
    targets = tree_targets(t, pairs)

    val_pairs = val_targets = None
    if val_frac and float(val_frac) > 0.0:
        perm = rng.permutation(pairs.shape[0])
        n_val = int(round(float(val_frac) * pairs.shape[0]))
        if 0 < n_val < pairs.shape[0]:
            val_pairs, val_targets = pairs[perm[:n_val]], targets[perm[:n_val]]
            tr = perm[n_val:]
            pairs, targets = pairs[tr], targets[tr]

    routes = build_routes(t, max_candidates=32, seed=seed) if route_weight > 0 else None
    return {"pairs": pairs, "targets": targets, "val_pairs": val_pairs,
            "val_targets": val_targets, "routes": routes}


def load_state(part_dir: str) -> Dict:
    """Прочитать ``train_state.json`` (пустой словарь, если его нет/битый)."""
    path = os.path.join(part_dir, STATE_NAME)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_state(part_dir: str, state: Dict) -> str:
    """Записать ``train_state.json`` (атомарно, с повторами на случай блокировки файла)."""
    os.makedirs(part_dir, exist_ok=True)
    path = os.path.join(part_dir, STATE_NAME)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, ensure_ascii=False, indent=1)
    _replace_retry(tmp, path)
    return path


def clear_state(part_dir: str) -> None:
    """Удалить файлы сессии (состояние + лучшие веса)."""
    for name in (STATE_NAME, BEST_NAME):
        path = os.path.join(part_dir, name)
        if os.path.isfile(path):
            try:
                os.remove(path)
            except OSError:
                pass


def write_report(part_dir: str, info: Dict, val_frac: float = None,
                 patience: int = None, checkpoint: bool = None) -> str:
    """Записать ``train_report.txt`` рядом с частью (одинаково для GUI и CLI)."""
    path = os.path.join(part_dir, "train_report.txt")
    best = info.get("best_val")
    best_txt = ("%.6f" % best) if isinstance(best, float) and best == best else "nan"
    notes = ""
    if val_frac is not None or patience is not None:
        notes = " (val_frac=%s, patience=%s)" % ("-" if val_frac is None else val_frac,
                                                 "-" if patience is None else patience)
    lines = [
        "part        : %s" % os.path.basename(os.path.abspath(part_dir.rstrip("/\\"))),
        "epochs      : requested=%s done=%s stopped_early=%s paused=%s" % (
            info.get("epochs_requested"), info.get("epochs_done"),
            info.get("stopped_early"), info.get("paused", False)),
        "total       : epoch=%s (продолжено с %s)" % (info.get("total_epoch"),
                                                      info.get("resumed_from")),
        "pairs       : train=%s val=%s%s" % (info.get("train_pairs"), info.get("val_pairs"), notes),
        "best        : val=%s at epoch %s (checkpoint=%s)" % (
            best_txt, info.get("best_epoch"),
            "-" if checkpoint is None else bool(checkpoint)),
        "train_loss  : %s" % (info.get("loss"),),
        "val_loss    : [%s]" % ", ".join("%.4f" % v for v in info.get("val_loss", []) or []),
    ]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path

def _replace_retry(src: str, dst: str, attempts: int = 6, delay: float = 0.15) -> None:
    """``os.replace`` с повторами: Windows/Dropbox/антивирус могут временно держать файл.

    При исчерпании попыток файл копируется в обход ``replace`` (данные не теряются).
    """
    last = None
    for _ in range(max(1, int(attempts))):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:              # WinError 5/32 — файл занят, подождём
            last = exc
            time.sleep(delay)
    try:
        with open(src, "rb") as fh:
            data = fh.read()
        with open(dst, "wb") as fh:
            fh.write(data)
        os.remove(src)
    except OSError:
        if last is not None:
            raise last


def _save_best(part_dir: str, theta, level) -> str:
    """Сохранить веса лучшей эпохи (``train_best.npz``, атомарно с повторами)."""
    path = os.path.join(part_dir, BEST_NAME)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:              # файловый объект: savez НЕ добавляет «.npz»
        np.savez(fh, theta=np.asarray(theta, dtype=np.float64),
                 level=np.asarray(level, dtype=np.float64))
    _replace_retry(tmp, path)
    return path


def _load_best(part_dir: str):
    """Загрузить веса лучшей эпохи; ``(None, None)`` если файла нет/он битый."""
    path = os.path.join(part_dir, BEST_NAME)
    if not os.path.isfile(path):
        return None, None
    try:
        data = np.load(path, allow_pickle=False)
        return np.asarray(data["theta"], dtype=float), np.asarray(data["level"], dtype=float)
    except (OSError, ValueError, KeyError):
        return None, None


def train_session(model, epochs: int = 20, route_weight: float = 0.5, seed: int = 0,
                  sample: int = 20000, val_frac: float = 0.15, patience: int = 0,
                  checkpoint: bool = True, lr: float = 0.05, batch: int = 2048,
                  part_dir: str = None, manifest_dir: str = None, save_every: int = 0,
                  resume: bool = True, should_stop=None, on_epoch=None) -> dict:
    """Обучить часть сессией: можно поставить на паузу и продолжить позже.

    Параметры обучения те же, что у ``parallel.train_part`` (поведение шаг-в-шаг совпадает).
    Дополнительно:

    * ``part_dir`` — каталог части; если задан, модель **сохраняется** (в конце и каждые
      ``save_every`` эпох), обновляется манифест и пишется ``train_state.json``;
    * ``save_every`` — автосохранение каждые N эпох (0 — только в конце);
    * ``resume`` — продолжать с ``train_state.json`` (по умолчанию да);
    * ``should_stop()`` — вызывается между эпохами; ``True`` ⇒ мягкая остановка (пауза)
      с сохранением прогресса;
    * ``on_epoch(dict)`` — колбэк прогресса (эпоха, лоссы, ``best_val``).

    Возвращает ``info`` как у ``train_part`` плюс ``paused``, ``total_epoch``, ``resumed_from``,
    ``state`` (путь к состоянию) и ``manifest``.
    """
    data = prepare_data(model, seed=seed, sample=sample, val_frac=val_frac,
                        route_weight=route_weight)
    pairs, targets = data["pairs"], data["targets"]
    val_pairs, val_targets = data["val_pairs"], data["val_targets"]
    routes = data["routes"]

    part_name = os.path.basename(os.path.abspath(part_dir.rstrip("/\\"))) if part_dir else ""
    state = load_state(part_dir) if (part_dir and resume) else {}
    if state and int(state.get("n_nodes", -1)) not in (-1, int(model.tree.n_nodes)):
        state = {}                                     # состояние от другой части — игнорируем
    done_before = int(state.get("epoch", 0) or 0)
    best_val = float(state.get("best_val", _NAN))
    best_epoch = int(state.get("best_epoch", done_before) or done_before)
    no_improve = int(state.get("no_improve", 0) or 0)

    info = {"epochs_requested": int(epochs), "epochs_done": 0, "total_epoch": done_before,
            "resumed_from": done_before, "train_loss": [], "val_loss": [],
            "best_val": best_val, "best_epoch": best_epoch,
            "stopped_early": False, "paused": False,
            "val_pairs": 0 if val_pairs is None else int(val_pairs.shape[0]),
            "train_pairs": int(pairs.shape[0]), "state": None, "manifest": None}


    best_theta = best_level = None
    if checkpoint and val_pairs is not None:
        if part_dir and resume:
            best_theta, best_level = _load_best(part_dir)
        if best_theta is None:
            # базовая точка — качество ЗАГРУЖЕННОЙ модели: чекпойнт не может её ухудшить
            base = _val_loss(model, val_pairs, val_targets)
            if base == base and (best_val != best_val or base < best_val):
                best_val, best_epoch = base, done_before
            best_theta = model.encoder.theta.copy()
            best_level = model.encoder.level.copy()
            if part_dir:
                _save_best(part_dir, best_theta, best_level)

    def _persist(use_best: bool) -> dict:
        """Сохранить часть, манифест и состояние (в конце или каждые N эпох)."""
        if not part_dir:
            return {}
        if use_best and checkpoint and best_theta is not None:
            model.encoder.theta = np.array(best_theta, dtype=float, copy=True)
            model.encoder.level = np.array(best_level, dtype=float, copy=True)
        model.save(part_dir)
        man_dir = manifest_dir or os.path.dirname(os.path.abspath(part_dir.rstrip("/\\")))
        updated = None
        if os.path.isfile(os.path.join(man_dir, MANIFEST_NAME)):
            try:
                update_manifest_entry(man_dir, part_name)
                updated = os.path.join(man_dir, MANIFEST_NAME)
            except (FileNotFoundError, ValueError):
                updated = None
        path = save_state(part_dir, {
            "part": part_name, "n_nodes": int(model.tree.n_nodes),
            "epoch": int(info["total_epoch"]), "best_val": best_val, "best_epoch": best_epoch,
            "no_improve": int(no_improve), "seed": int(seed), "epochs_requested": int(epochs),
            "requested_total": done_before + int(epochs), "checkpoint": bool(checkpoint),
            "val_frac": float(val_frac), "saved": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        return {"state": path, "manifest": updated}

    total = done_before
    for ep in range(1, int(epochs) + 1):
        if should_stop is not None and should_stop():
            info["paused"] = True
            break
        model.encoder.fit(pairs, targets, epochs=1, lr=lr, batch=batch,
                          seed=seed + done_before + ep - 1, routes=routes,
                          route_weight=route_weight)
        hist = list(getattr(model.encoder, "loss_history_", []) or [])
        info["train_loss"].append(float(hist[-1]) if hist else _NAN)
        total += 1
        info["epochs_done"] = ep
        info["total_epoch"] = total
        if val_pairs is not None:
            vl = _val_loss(model, val_pairs, val_targets)
            info["val_loss"].append(vl)
            if vl == vl and (best_val != best_val or vl < best_val - 1e-12):
                best_val, best_epoch, no_improve = vl, total, 0
                if checkpoint:
                    best_theta = model.encoder.theta.copy()
                    best_level = model.encoder.level.copy()
                    if part_dir:
                        _save_best(part_dir, best_theta, best_level)
            else:
                no_improve += 1
        if on_epoch is not None:
            try:
                on_epoch({"epoch": total, "epochs_requested": done_before + int(epochs),
                          "train_loss": info["train_loss"][-1],
                          "val_loss": info["val_loss"][-1] if info["val_loss"] else _NAN,
                          "best_val": best_val, "no_improve": no_improve})
            except Exception:                          # noqa: BLE001 — прогресс не ломает обучение
                pass
        if part_dir and int(save_every or 0) > 0 and ep % int(save_every) == 0:
            _persist(use_best=False)                   # сохраняем ТЕКУЩИЕ веса (прогресс)
        if patience and no_improve >= int(patience):
            info["stopped_early"] = True
            break

    if checkpoint and best_theta is not None and val_pairs is not None:
        model.encoder.theta = np.array(best_theta, dtype=float, copy=True)
        model.encoder.level = np.array(best_level, dtype=float, copy=True)
    info["best_val"] = best_val
    info["best_epoch"] = best_epoch
    info["loss"] = [info["train_loss"][0] if info["train_loss"] else _NAN,
                    info["train_loss"][-1] if info["train_loss"] else _NAN]
    info.update(_persist(use_best=False))
    model.train_info = info
    return info

