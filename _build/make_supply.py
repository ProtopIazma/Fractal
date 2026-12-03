# ==============================================================================
# ФАЙЛ: make_supply.py
# НАЗНАЧЕНИЕ: Собрать поставки Master/ и Worker/ (описание, инструкция, ядро, wheel, лаунчеры).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Генератор поставок `Master/` и `Worker/` из ОДНОГО источника кода.

Публикуется только `Worker/` (способ C — выгрузка папки в отдельный публичный репозиторий).

Что делает:
  1. собирает wheel (`uv build` или `python -m pip wheel`);
  2. копирует исходники в `src/` обеих поставок (для инспекции/пересборки; «только для чтения»);
  3. генерирует README/INSTALL/лаунчеры/requirements под каждую роль;
  4. **проверяет, что `code_version` обеих поставок совпал** (иначе слияние частей откажет).

Запуск:
    .\\.venv\\Scripts\\python.exe _build\\make_supply.py            # собрать Master/ и Worker/
    .\\.venv\\Scripts\\python.exe _build\\make_supply.py --no-wheel # без сборки wheel (быстро)
    .\\.venv\\Scripts\\python.exe _build\\make_supply.py --zip      # ещё и zip-архивы

Публикация воркера в отдельный публичный репозиторий (способ C — выгружается только Worker/):
    .\\.venv\\Scripts\\python.exe _build\\make_supply.py --publish https://github.com/<user>/fractal-worker.git
    # + --branch <ветка>  + --message <сообщение коммита>
    # (нужны настроенные git-права: HTTPS-токен или SSH; репозиторий должен существовать)
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Ядровые исходники, входящие в `code_version`. Список и порядок ОБЯЗАНЫ совпадать с
# `_CODE_FILES` в `src/berkovich_model.py` — иначе напечатанный в ROLE.txt/README/INSTALL
# `code_version` разойдётся с тем, что пишется в манифест частей и проверяется при `merge`.
# (Регрессионный тест: tests/test_make_supply.py::test_supply_code_version_matches_runtime.)
_CORE = ("berkovich_encoder.py", "berkovich_line.py", "padic_object.py", "padic_base.py",
         "berkovich_model.py", "parallel.py")
# Полный набор модулей пакета (копируется в обе поставки — читаемо/пересобираемо на месте).
_PKG = ("__init__.py", "berkovich_encoder.py", "berkovich_line.py", "berkovich_model.py",
        "padic_base.py", "padic_object.py", "parallel.py", "runner.py", "cli.py",
        "gui.py", "cli_worker.py", "cli_master.py", "fsutil.py", "tree_ops.py", "ontology_io.py",
        "inductive_encoder.py", "omw.py", "wsd.py", "semantic_vectors.py", "embeddings.py",
        "concept_tree.py", "ultrametric.py", "padic_combine.py", "padic_encoder.py",
        "padic_growth.py", "padic_opt.py", "padic_recursive.py", "baselines.py", "meru.py",
        "stage4_eval.py")


def _code_version(here: str) -> str:
    """sha256 ядровых файлов ровно так, как их считает ``src.berkovich_model.code_version``."""
    h = hashlib.sha256()
    for name in _CORE:
        with open(os.path.join(here, name), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


def _wheel(no_wheel: bool):
    """Собрать wheel; вернуть (путь_к_wheel|None, имя_файла_или_заметка).

    Сборка идёт в КОПИИ проекта во временном каталоге (вне Dropbox): Dropbox блокирует файлы
    ``build/`` прямо во время сборки (``WinError 32``), из-за чего сборка «на месте» падает.
    Готовый wheel копируется в ``dist/``; несколько повторов — на случай временных блокировок.
    """
    if no_wheel:
        return None, "(wheel не собирался: --no-wheel)"
    tmp = tempfile.mkdtemp(prefix="fractal_src_")
    try:
        shutil.copy2(os.path.join(ROOT, "pyproject.toml"), os.path.join(tmp, "pyproject.toml"))
        shutil.copytree(os.path.join(ROOT, "src"), os.path.join(tmp, "src"),
                        ignore=shutil.ignore_patterns("__pycache__"))
    except Exception as exc:                                  # noqa: BLE001
        return None, f"(wheel не собран: копия исходников не удалась: {exc})"
    out = os.path.join(tmp, "dist")
    cmd = (["uv", "build", "--wheel", "-o", out] if shutil.which("uv")
           else [sys.executable, "-m", "pip", "wheel", ".", "-w", out, "--no-deps"])
    last = ""
    for attempt in range(1, 4):
        proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True)
        if proc.returncode == 0:
            whls = sorted(f for f in os.listdir(out) if f.endswith(".whl"))
            if whls:
                name = whls[-1]
                dist = os.path.join(ROOT, "dist")
                os.makedirs(dist, exist_ok=True)
                shutil.copy2(os.path.join(out, name), os.path.join(dist, name))
                return os.path.join(dist, name), name
            last = "(wheel не найден)"
        else:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()
            last = f"(попытка {attempt}/3) " + " / ".join(tail[-3:])
        time.sleep(1.5)
    return None, f"(wheel не собран: {last})"


def _write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _launchers(supply: str, role: str) -> None:
    """Кросс-платформенные лаунчеры роли."""
    if role == "worker":
        _write(os.path.join(supply, "run_worker.bat"),
               "@echo off\r\n"
               "rem Обучить одну часть:  run_worker.bat <каталог части> [эпохи]\r\n"
               "setlocal\r\n"
               "set PART=%1\r\nset EPOCHS=%2\r\nif \"%EPOCHS%\"==\"\" set EPOCHS=20\r\n"
               "fractal-worker train-part --part \"%PART%\" --epochs %EPOCHS%\r\n")
        _write(os.path.join(supply, "run_worker.sh"),
               "#!/usr/bin/env bash\n"
               "# Обучить одну часть:  ./run_worker.sh <каталог части> [эпохи]\n"
               "PART=\"$1\"; EPOCHS=\"${2:-20}\"\n"
               "fractal-worker train-part --part \"$PART\" --epochs \"$EPOCHS\"\n")
        _write(os.path.join(supply, "run_worker_gui.bat"),
               "@echo off\r\n"
               "rem Графический интерфейс воркера:  run_worker_gui.bat\r\n"
               "fractal-gui-worker\r\n")
        _write(os.path.join(supply, "run_worker_gui.sh"),
               "#!/usr/bin/env bash\n# Графический интерфейс воркера\nfractal-gui-worker\n")
    else:
        _write(os.path.join(supply, "run_master.bat"),
               "@echo off\r\n"
               "rem Проброс команд мастеру:  run_master.bat split <модель> <k> <out>\r\n"
               "fractal-master %*\r\n")
        _write(os.path.join(supply, "run_master.sh"),
               "#!/usr/bin/env bash\n"
               "# Проброс команд мастеру:  ./run_master.sh split <модель> <k> <out>\n"
               "fractal-master \"$@\"\n")
        _write(os.path.join(supply, "run_master_gui.bat"),
               "@echo off\r\n"
               "rem Графический интерфейс мастера:  run_master_gui.bat\r\n"
               "fractal-gui-master\r\n")
        _write(os.path.join(supply, "run_master_gui.sh"),
               "#!/usr/bin/env bash\n# Графический интерфейс мастера\nfractal-gui-master\n")


def _requirement(role: str) -> str:
    if role == "worker":
        return "numpy>=1.24\n"
    return ("numpy>=1.24\nscipy>=1.10\nscikit-learn>=1.3\nmatplotlib>=3.7\n"
            "tqdm>=4.66\npandas>=2.0\n")


def _install_md(role: str, cv: str, whl: str) -> str:
    if role == "worker":
        return f"""# Установка и запуск (роль ВОРКЕР)

## Что нужно
| Требование | Значение |
|---|---|
| Python | **3.10+** (проверено на 3.12) |
| Зависимости | **только `numpy`** (подтянется из wheel автоматически) |
| Данные/онтология | **не нужны** |
| Интернет | не нужен после установки |
| GPU | не требуется (чистый numpy, обучение на CPU) |

## Вариант 1 — из wheel (рекомендуется)
```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# Linux/macOS:
# source .venv/bin/activate

pip install "dist/{whl}"
fractal-worker train-part --part <путь к каталогу части> --epochs 20
```

## Вариант 2 — из исходников (в этой папке)
```bash
pip install .
fractal-worker train-part --part <путь к каталогу части> --epochs 20
```

## Графический интерфейс (без команд)
```bash
fractal-gui-worker          # окно: путь к каталогу части -> «Обучить часть»
```

## Как обучать (то же через CLI)
```bash
# демо-часть из комплекта (быстрая проверка, что всё установилось)
fractal-worker train-part --part example/part_0 --epochs 20

# одну часть от мастера (типовой запуск на одной машине)
fractal-worker train-part --part path/to/part_0 --epochs 20

# все части каталога за один запуск
fractal-worker train-all --parts-dir path/to/work --epochs 20

# посмотреть состояние модели/части
fractal-worker info --model path/to/part_0
```

## Полезные флаги обучения
| Флаг | Смысл |
|---|---|
| `--val-frac 0.15` | доля пар в валидацию (0 = отключить валидацию) |
| `--patience 0` | ранняя остановка: эпох без улучшения `val_loss` (0 = выключено) |
| `--no-checkpoint` | не сохранять лучший по `val_loss` чекпойнт |
| `--no-report` | не писать `train_report.txt` рядом с частью |
| `--manifest-dir` | где манифест (по умолчанию — родитель части) |
| `--strict` | строгая проверка версии кода при загрузке |
| `--allow-tampered` | продолжить, даже если sha256 части не совпал с манифестом |

После обучения рядом с частью появляется `train_report.txt` (эпохи, train/val loss,
лучший чекпойнт). Верните обученный каталог части мастеру.

## Что видно в выводе
JSON: `part`, `n_nodes`, `integrity` (`ok`/`absent`/`mismatch`), `loss` (train начало→конец),
`val_loss` (по эпохам), `best_val`, `epochs_done`, `stopped_early`, `report`, `manifest`.

## Возможные проблемы
| Симптом | Причина / решение |
|---|---|
| `[error] ... code_version ... не совпал` | у воркера и мастера **разные версии пакета** — поставьте тот же wheel, что у мастера |
| `[error] ... нет каталога частей` | неверный путь к каталогу части/`--parts-dir` |
| `integrity=mismatch` и код возврата 3 | файл части подменили/изменили — возьмите исходную часть у мастера (или `--allow-tampered`, если осознанно) |
| `sha256 не совпал` при загрузке части | часть повреждена — перекачайте её у мастера |
| `Requires-Python >=3.10` | слишком старый Python — обновите интерпретатор |

`code_version` этой поставки: **{cv}** — она обязана совпадать с версией мастера
(иначе мастер откажется сливать обученную часть).
"""
    return f"""# Установка (роль МАСТЕР)

Мастеру нужен полный стек и **данные** (`data/`) — только если модель собирается «с нуля» (`--build`).

## Из wheel
```bash
pip install "dist/{whl}"
```

## Из исходников (полный стек)
```bash
pip install -e ".[full]"
```

Графический интерфейс (без команд):
```bash
fractal-gui-master                     # окно: «Нарезать» / «Слить» / слово
```

Цикл (CLI):
```bash
fractal-master split  --source models/model_en --k 3 --out work     # нарезать + манифест
fractal-master merge  --parts-dir work --out work/merged            # проверить манифест + слить
fractal-master classify --model work/merged --word cat --level 2
```

`code_version` этой поставки: **{cv}** (должна совпадать с версией воркера).
"""


def _readme_md(role: str, cv: str, whl: str = "*.whl") -> str:
    common = f"""# p-адический ИИ — поставка роли «{'ВОРКЕР' if role == 'worker' else 'МАСТЕР'}»

Слова на p-адическом дереве понятий, вложенном в **линию Берковича**. Обучение распараллеливается:
дерево режется на части, части обучаются **независимо на разных машинах**, затем сливаются обратно
(цикл повторяем). Поставка сгенерирована из единого источника (`_build/make_supply.py`);
`code_version` = **{cv}**.

"""
    if role == "worker":
        return common + f"""## Простыми словами

Воркер — ПК, который **учит одну готовую «часть» дерева**. Ему выдают каталог части (папку
`part_N` с `model.npz` + `model.json`) — и он возвращает её же обученной. Больше ничего не нужно:
ни онтологии, ни интернета, ни прочих файлов проекта.

## Быстрый старт
```bash
pip install "dist/{whl}"                     # или из исходников:  pip install .
fractal-gui-worker                           # ГРАФИЧЕСКИЙ ИНТЕРФЕЙС (проще всего, без команд)
fractal-worker train-part --part example/part_0 --epochs 20   # CLI-вариант (есть демо-часть)
```
В **реальном цикле** каталоги частей (`part_0`, `part_1`, …) присылает мастер — обучите свою
часть (кнопкой в GUI или командой) и верните её мастеру.

## Содержимое папки
| Путь | Что это |
|---|---|
| `README.md` | описание проекта и роли |
| `INSTALL.md` | инструкция по установке и запуску |
| `dist/*.whl` | «скомпилированный» пакет для установки одной командой |
| `src/` | исходный код (**только для чтения**; источник — в репозитории) |
| `requirements.txt` | зависимости роли (только `numpy`) |
| `run_worker.bat` / `run_worker.sh` | лаунчер «одной командой» |
| `run_worker_gui.bat` / `.sh` | **графический интерфейс** воркера (tkinter, без команд) |
| `example/part_0/` | **демо-часть** — проверить `train-part` сразу после установки |
| `LICENSE`, `DATA_SOURCES.txt` | лицензии и источники данных (воркеру данные не нужны) |

## Что воркер НЕ делает
- не режет дерево и не сливает части — это роль мастера;
- не обучает «кросс-пары» (пары узлов из разных частей) — такова декомпозиция;
- не требует онтологии/`data/`.

Полная документация (протокол, манифест, гарантии, ограничения) — `docs/PARALLEL.md` в репозитории.
"""
    return common + """## Простыми словами

Мастер — главный ПК: держит онтологию, **режет** дерево на части, раздаёт их воркерам, затем
**проверяет манифест** и **сливает** обученные части. Собранную модель можно применять и снова
нарезать на новый цикл.

## Быстрый старт
```bash
pip install -e ".[full]"                     # или: pip install dist/fractal_ai-*.whl
fractal-gui-master                           # ГРАФИЧЕСКИЙ ИНТЕРФЕЙС (проще всего, без команд)
fractal-master split  --source models/model_en --k 3 --out work
#  -> раздать work/part_* воркерам, дождаться обученных каталогов
fractal-master merge  --parts-dir work --out work/merged
fractal-master classify --model work/merged --word cat --level 2
```

## Содержимое папки
| Путь | Что это |
|---|---|
| `README.md` | описание проекта и роли |
| `INSTALL.md` | инструкция по установке и запуску |
| `dist/*.whl` | «скомпилированный» пакет |
| `src/` | исходный код (**только для чтения**; источник — в репозитории) |
| `requirements.txt` | полный стек зависимостей |
| `run_master.bat` / `run_master.sh` | лаунчеры |
| `run_master_gui.bat` / `.sh` | **графический интерфейс** мастера (tkinter, без команд) |
| `LICENSE`, `DATA_SOURCES.txt` | лицензии и источники данных |

## Гарантии и ограничения (кратко)
- слияние **точно** сохраняет расстояния **внутри** части (проверяется автоматически, ~1e−16);
- **между** частями расстояние задаётся формулой из обученных «уровней» ⇒ кросс-пары не обучаются;
- манифест защищает от подмены файлов и смешивания версий (`sha256`, `schema_version`, `code_version`).

Полная документация — `docs/PARALLEL.md`, `docs/K3_V2_CRITERION.md`, `docs/EVALUATION.md`.
"""


def _copy_src(supply: str) -> str:
    """Скопировать исходники в `src/` поставки (только для чтения) и вернуть `code_version`.

    Устойчиво к временным блокировкам файлов (Dropbox/индексатор): при неудачном ``rmtree``
    копирование всё равно выполняется (файлы перезаписываются поверх).
    """
    dst = os.path.join(supply, "src")
    if os.path.isdir(dst):
        try:
            shutil.rmtree(dst)
        except OSError:
            pass                                        # что-то держит папку — перезапишем поверх
    os.makedirs(dst, exist_ok=True)
    for name in _PKG:
        src = os.path.join(ROOT, "src", name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(dst, name))
    return _code_version(dst)


def _write_example_part(supply: str) -> str:
    """Положить в поставку воркера демо-часть ``example/part_0`` — чтобы ``train-part`` работал сразу.

    Берётся из demo-модели ``models/model_en`` (если есть): модель режется на 2 части, первая
    кладётся в ``example/part_0`` + ``example/manifest.json``. Это «песочница» для проверки установки;
    в реальном цикле части воркеру присылает мастер. Онтология для этого не нужна.
    """
    src_model = os.path.join(ROOT, "models", "model_en")
    if not os.path.isdir(src_model):
        return ""
    try:
        if ROOT not in sys.path:
            sys.path.insert(0, ROOT)
        from src.berkovich_model import BerkovichModel
        from src.parallel import write_manifest

        dst = os.path.join(supply, "example")
        part = BerkovichModel.load(src_model).split_into_models(2, seed=0)[0]
        part.save(os.path.join(dst, "part_0"))
        write_manifest(dst, [part], kind="split", parent="models/model_en")
        return dst
    except Exception as exc:                                  # noqa: BLE001
        print(f"[warn] демо-часть не создана: {exc}", file=sys.stderr)
        return ""


def build_supply(role: str, wheel_path, whl_name: str) -> str:
    """Собрать одну поставку; вернуть её `code_version`."""
    supply = os.path.join(ROOT, "Worker" if role == "worker" else "Master")
    tag = "ВОРКЕР" if role == "worker" else "МАСТЕР"
    whl = str(whl_name) if str(whl_name).endswith(".whl") else "*.whl"
    cv = _copy_src(supply)
    _write(os.path.join(supply, "requirements.txt"), _requirement(role))
    _write(os.path.join(supply, "README.md"), _readme_md(role, cv, whl))
    _write(os.path.join(supply, "INSTALL.md"), _install_md(role, cv, whl_name))
    _write(os.path.join(supply, "ROLE.txt"), f"{tag}\ncode_version: {cv}\n")
    _launchers(supply, role)
    for extra in ("LICENSE", "DATA_SOURCES.txt"):
        src = os.path.join(ROOT, extra)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(supply, extra))
    dist = os.path.join(supply, "dist")
    os.makedirs(dist, exist_ok=True)
    if wheel_path and os.path.isfile(wheel_path):
        shutil.copy2(wheel_path, os.path.join(dist, os.path.basename(wheel_path)))
    if role == "worker":
        example = _write_example_part(supply)
        if example:
            print(f"[Worker] demo part -> {os.path.relpath(example, ROOT)}")
    return cv


def _git(*args: str, cwd: str):
    """Запустить git-команду; вернуть (код, stdout+stderr)."""
    exe = shutil.which("git")
    if not exe:
        return 127, "git не найден в PATH"
    proc = subprocess.run([exe, *args], cwd=cwd, capture_output=True, text=True)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def _ensure_git_identity(supply: str) -> None:
    """Гарантировать, что есть user.name/user.email (иначе коммит не пройдёт).

    Если значения не заданы глобально — ставим локальные для этого репозитория.
    """
    for key, value in (("user.name", "fractal-worker bot"),
                       ("user.email", "fractal-worker@localhost")):
        code, _ = _git("config", "--get", key, cwd=supply)
        if code != 0:                                          # не задано локально/глобально
            _git("config", key, value, cwd=supply)


def publish_worker(url: str, branch: str = "main", message: str = None, supply: str = None) -> int:
    """Опубликовать содержимое `Worker/` в публичный репозиторий ``url``.

    Способ C: выгружаем **только содержимое** `Worker/` в отдельный публичный репозиторий
    (мастер, `data/`, `tests/`, `scripts/` наружу не уходят).

    Логика безопасная и идемпотентная:
      * если в `Worker/` уже есть `.git` и remote ``origin``, обновляем и делаем
        ``git add -A``/commit/push (историю воркера сохраняем);
      * иначе — ``git init`` + первый commit + ``git remote add origin url`` + push;
      * при несовпадении существующего ``origin`` с ``url`` — не трогаем, предупреждаем.

    ``supply`` — путь к папке поставки (по умолчанию ``ROOT/Worker``); задаётся для тестов.
    """
    supply = supply or os.path.join(ROOT, "Worker")
    if not os.path.isdir(supply):
        print("[publish] нет папки Worker/ — сначала соберите поставки (без --publish).",
              file=sys.stderr)
        return 1
    if not url or ("://" not in url and not url.endswith(".git")):
        print(f"[publish] похоже, это не URL репозитория: {url!r} "
              "(пример: https://github.com/<user>/fractal-worker.git)", file=sys.stderr)
        return 1

    # валидность репозитория проверяем через git (битый/частичный .git тоже считаем «нет»)
    code, _ = _git("rev-parse", "--is-inside-work-tree", cwd=supply)
    has_git = (code == 0)
    if not has_git:
        code, out = _git("init", "-b", branch, cwd=supply)
        if code != 0:
            print(f"[publish] git init не удался: {out}", file=sys.stderr)
            return code
        _git("config", "core.autocrlf", "false", cwd=supply)

    # remote origin
    code, out = _git("remote", "get-url", "origin", cwd=supply)
    if code == 0:
        cur = out.strip()
        if cur != url:
            print(f"[publish] у Worker/ уже есть origin={cur} != {url}; "
                  "оставляю как есть (при необходимости смените вручную: "
                  "git -C Worker remote set-url origin <url>).", file=sys.stderr)
            url = cur
    else:
        code, out = _git("remote", "add", "origin", url, cwd=supply)
        if code != 0:
            print(f"[publish] не удалось добавить origin: {out}", file=sys.stderr)
            return code

    _ensure_git_identity(supply)
    _git("add", "-A", cwd=supply)
    cv = open(os.path.join(supply, "ROLE.txt"), encoding="utf-8").read().strip().replace("\n", " ") \
        if os.path.isfile(os.path.join(supply, "ROLE.txt")) else "worker"
    msg = message or f"worker supply [{cv}]"
    # «нечего коммитить» — не ошибка (пуш всё равно выполняется)
    code, out = _git("commit", "-m", msg, cwd=supply)
    if code != 0 and "nothing to commit" not in out:
        print(f"[publish] commit: {out.strip()}", file=sys.stderr)

    code, out = _git("push", "-u", "origin", branch, cwd=supply)
    if code != 0:
        print(f"[publish] push не удался:\n{out.strip()}", file=sys.stderr)
        print("[publish] подсказки: нужен доступ к репозиторию (git-credentials/SSH) и "
              f"существующий публичный репозиторий {url}.", file=sys.stderr)
        return code
    print(f"[publish] Worker/ выгружен в {url} (ветка {branch}, {cv}).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Собрать поставки Master/ и Worker/")
    ap.add_argument("--no-wheel", action="store_true", help="не собирать wheel (быстро)")
    ap.add_argument("--zip", action="store_true", help="ещё и zip-архивы поставок")
    ap.add_argument("--publish", metavar="GIT_URL", default=None,
                    help="собрать и опубликовать Worker/ в публичный репозиторий (URL)")
    ap.add_argument("--branch", default="main", help="ветка для --publish (по умолчанию main)")
    ap.add_argument("--message", default=None, help="сообщение коммита для --publish")
    args = ap.parse_args()

    wheel_path, whl_name = _wheel(args.no_wheel)
    cv_master = build_supply("master", wheel_path, whl_name)
    cv_worker = build_supply("worker", wheel_path, whl_name)
    print(f"[wheel]  {whl_name}")
    print(f"[Master] code_version = {cv_master}")
    print(f"[Worker] code_version = {cv_worker}")
    if cv_master != cv_worker:
        print("[ERROR] code_version поставок РАСХОДИТСЯ — слияние частей откажет. "
              "Обе поставки должны копировать один и тот же src/.", file=sys.stderr)
        return 1
    print("[OK] code_version совпал => части мастера и воркера совместимы.")
    if args.zip:
        for role in ("master", "worker"):
            supply = os.path.join(ROOT, "Master" if role == "master" else "Worker")
            arc = os.path.join(ROOT, f"{role}.zip")
            with zipfile.ZipFile(arc, "w", zipfile.ZIP_DEFLATED) as zf:
                for base, _dirs, files in os.walk(supply):
                    for f in files:
                        full = os.path.join(base, f)
                        zf.write(full, os.path.relpath(full, supply))
            print(f"[zip]    {arc}")
    if args.publish:
        return publish_worker(args.publish, branch=args.branch, message=args.message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


