# AI_SYNC.md — инструкция для ИИ-агента: синхронизировать проект на другой машине

> Этот файл адресован **агенту** (Cline/ИИ), который откроет проект на другом компьютере.
> Читай сверху вниз, выполняй шаги по порядку, в конце прогони чек-лист приёмки.
> Всё, что помечено ✅, синхронизируется само; всё, что ⚙️, — нужно выполнить.

## 0. Паспорт проекта

| Параметр | Значение |
|---|---|
| Репозиторий | `https://github.com/ProtopIazma/Fractal.git`, ветка `main` |
| Корень проекта | папка, где лежат `src/`, `scripts/`, `tests/`, `pyproject.toml` |
| Python | 3.12 (uv-managed), зависимости — `requirements.txt` |
| Ожидаемые тесты | **313 passed, 1 skipped** (`test_padic_opt` — нет внешнего `padic_ml`) |
| `code_version` моделей | `122954a00230a679` (должна совпадать у всех частей) |
| Окружение | `.venv` — **junction** на `%LOCALAPPDATA%\fractal-ai-venv` (вне Dropbox) |

## 1. Что синхронизируется автоматически, а что нет

| Артефакт | Канал | Действие агента |
|---|---|---|
| код, `tests/`, `docs/`, `.vscode/*`, `.env`, `.python-version` | ✅ GitHub | `git pull` |
| модели `models/model_en`, `model_en_v2`, `model_ru`, `model_unilan` | ✅ GitHub | `git pull` |
| `data/` (WordNet 14.6 МБ, RuWordNet 75 МБ, OMW 25 МБ, `omw-ru.tab`) | ✅ Dropbox | дождаться синка / `scripts\fetch_*.py` |
| `Master/`, `Worker/`, `dist/`, `work*/`, `work_ru/` | ✅ Dropbox | ничего (генерируемые) |
| `.venv` (311 МБ) | ⚙️ **локально** | `scripts\bootstrap.ps1` (venv + junction) |
| PowerShell 7 (профиль терминала VS Code) | ⚙️ локально | поставить или выбрать другой профиль |
| `ExecutionPolicy` | ⚙️ локально | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| История чата Cline | ⚙️ вручную | `%USERPROFILE%\.cline` (архив/копия), см. §7 |

## 2. Главная команда: `scripts\sync.ps1`

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\sync.ps1
```
Что делает (безопасно, без коммитов):
1. показывает ветку и локальные изменения;
2. `git fetch --prune` + `git pull --ff-only` (никогда не мержит и не форсит);
3. проверяет venv/junction/python и обновляет зависимости (`uv pip install -r` + `-e .`);
4. проверяет 4 файла `data/`;
5. проверяет 4 модели;
6. гоняет `pytest -q`;
7. печатает сводку проблем и `git status -sb`, код возврата `0` = всё хорошо.

Полезные варианты:
```powershell
... -File scripts\sync.ps1 -SkipTests                      # быстро, без тестов
... -File scripts\sync.ps1 -PullOnly                       # только git pull
... -File scripts\sync.ps1 -Push -Message "fix: ..."       # закоммитить и запушить
```

## 3. Порядок действий на новой машине

### Шаг 1. Проверить папку и состояние git
```powershell
git rev-parse --abbrev-ref HEAD      # ожидается: main
git status --porcelain               # ожидается: пусто; иначе — см. §6
git log --oneline -1
```

### Шаг 2. Подтянуть код
```powershell
git fetch --prune
git pull --ff-only
```
Если `fatal: Not possible to fast-forward` — у машины свои коммиты: **не** делать `reset --hard`
без подтверждения пользователя; доложить и предложить `git stash` → `pull` → `git stash pop`.

### Шаг 3. Окружение (venv вне Dropbox + junction) — обязательно
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
```
Ожидаемый финал:
```
venv home : C:\Users\<user>\AppData\Local\fractal-ai-venv
python    : Python 3.12.16
  OK      WordNet (EN) / RuWordNet (RU) / OMW-1.4 / RU-OMW (wikt)
313 passed, 1 skipped
```
⚠️ **Нельзя** делать `uv venv .venv` внутри Dropbox — вернётся проблема с гидратацией/блокировками.

### Шаг 4. Если `data/` ещё не докачался
Признак: в отчёте `bootstrap`/`sync` строки `MISSING`. Действия по порядку:
1. проверить, что Dropbox запущен и не на паузе; подождать;
2. если сети/Dropbox нет — скачать:
   ```powershell
   python scripts\fetch_data.py; python scripts\fetch_ruwordnet.py
   python scripts\fetch_omw.py;  python scripts\fetch_ru_omw.py
   ```
3. сверить контрольные суммы с `DATA_SOURCES.txt`.

## 4. Если моделей нет в git (пересоздание)

```powershell
# EN: нарезка -> обучение -> слияние
python -m src.cli split --source models\model_en --k 1 --out work
python -m src.cli train-part --part work\part_0 --epochs 40 --val-frac 0.15 --patience 5 --save-every 1
python -m src.cli merge --parts-dir work --out models\model_en_v2

# RU: RuWordNet, корень = синсет «животное» (144174-N)
python -m src.cli split --build --lang ru --root 144174-N --limit 1000 --k 1 --out work_ru
python -m src.cli train-part --part work_ru\part_0 --epochs 40 --val-frac 0.15 --patience 5 --save-every 1
python -m src.cli merge --parts-dir work_ru --out models\model_ru

# двуязычная (EN-дерево + леммы OMW/RU-OMW)
python scripts\build_unilan.py --root animal --limit 1000 --epochs 40 --out models\model_unilan
```

## 5. Чек-лист приёмки (Definition of Done)

```powershell
git log --oneline -1                                       # e91f23a или новее
git status -sb                                             # ## main...origin/main (без ahead)
.\.venv\Scripts\python.exe -m pytest -q                    # 300 passed, 1 skipped
cmd /c dir /AL . | findstr venv                            # <JUNCTION> .venv [C:\Users\...\fractal-ai-venv]
.\.venv\Scripts\python.exe -m src.cli info --model models\model_en
.\.venv\Scripts\python.exe -m src.cli info --model models\model_ru
.\.venv\Scripts\python.exe -m src.cli info --model models\model_unilan
.\.venv\Scripts\python.exe -m src.cli classify --model models\model_unilan --word кошка
```
Ожидаемо: у всех моделей `code_version = 122954a00230a679`; `кошка`/`cat` дают непустой список узлов.

## 6. Диагностика (симптом → действие)

| Симптом | Причина | Что делать |
|---|---|---|
| `PermissionError: WinError 5/32` при записи | Dropbox/антивирус держат файл | повторить; при необходимости приостановить Dropbox |
| `error: update_ref failed for ref 'refs/remotes/origin/main'` | Dropbox блокирует `.git/refs` | `git fetch origin` (пуш уже прошёл — сверить `git ls-remote origin refs/heads/main`) |
| `git pull` не fast-forward | локальные коммиты | доложить, предложить `stash`/`merge`; **не** форсить |
| `venv missing` в `sync.ps1` | не выполнен bootstrap | `scripts\bootstrap.ps1` |
| `.venv\Scripts` пуст, python не стартует | venv удалён/повреждён | `bootstrap.ps1` (создаст venv + junction); остаток удалить/переименовать |
| `data\... : MISSING` | Dropbox не докачал | ждать / `fetch_*.py` |
| `code_version … не совпал` при `merge` | части обучены другим кодом | переобучить текущим пакетом (или осознанно `--allow-code-mismatch`) |
| `invalid escape sequence` в `.ps1` | UTF-8 файл, а Windows PowerShell 5.1 читает как ANSI | `.ps1` писать **только ASCII** или запускать `pwsh` |
| GUI-тесты пропускаются | нет дисплея/Tk | это не ошибка (skip) |
| Терминал VS Code не открывается | нет pwsh 7 по пути из `.vscode/settings.json` | поставить pwsh 7 или выбрать `Windows PowerShell` / `Git Bash` |

## 7. История чата Cline (не в git и не в Dropbox)

Хранится в `%USERPROFILE%\.cline\data\sessions\<id>\*.json` (+ `data\db\sessions.db`).
Перенос: архив `cline-history.zip` → распаковать в `%USERPROFILE%\.cline` при закрытом VS Code,
предварительно сделав бэкап существующей `.cline`. **Не** включать в архив `secrets.json` (ключи API).

## 8. Жёсткие правила для агента

1. **Не коммитить**: `data/`, `.venv*`, `work*`, `parts/`, `Master/`, `Worker/`, `build/`, `dist/`, `*.log`.
2. **Не синхронизировать `.venv` через Dropbox** и не создавать venv внутри папки Dropbox.
3. **Не работать** на двух машинах одновременно в одной Dropbox-папке (конфликты `.git` и файлов).
4. **Не делать** `git reset --hard`, `push --force`, удаление `data/` и `models/` без явного согласия.
5. Перед `git push` — прогнать `pytest -q` (или `scripts\sync.ps1`), чтобы не пушить сломанное.
6. Все `.ps1`, которые запускает Windows PowerShell 5.1, писать **ASCII-only**.
7. Любые отклонения фиксировать в отчёте: что не сошлось с ожидаемым и почему.

## 9. Шаблон отчёта пользователю

```
Машина: <имя>   Дата: <...>
git: <hash> (совпадает с origin? да/нет)
venv: <путь> python <версия>, junction=<да/нет>
data: 4/4 файлов (или что отсутствует)
models: 4/4 (code_version ...)
tests: 300 passed, 1 skipped
проблемы: <список или «нет»>
дальше: <что предложено>
```

