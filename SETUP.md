# Синхронизация проекта между компьютерами (Dropbox + Git, без архивов)

Две «шины» синхронизации, каждая отвечает за своё:

| Шина | Что синхронизирует | Как |
|---|---|---|
| **Dropbox** | `data/` (онтологии, 126 МБ), `models/`, `work*/`, `Master/`, `Worker/`, `dist/` | обычная папка Dropbox — файлы появляются сами |
| **Git** (GitHub `ProtopIazma/Fractal`) | код, `tests/`, `docs/`, `.vscode/*`, `.env`, `.python-version`, модели в `models/*` | `git pull` / `git push` |
| **Локально, НЕ синхронизируется** | `.venv/` | создаётся на новой машине одной командой |

Почему `.venv` не синхронизируется: внутри абсолютные пути (`pyvenv.cfg`, скрипты активации, `*.exe`-обёртки).
При переносе на другую машину/в другой каталог он ломается. Пересоздание занимает ~1–2 минуты.

---

## Первый запуск на новом компьютере

Предпосылки: установлены **VS Code**, **Dropbox** (с доступом к папке проекта), **git**, **uv**
(https://docs.astral.sh/uv/), желательно **PowerShell 7** (для профиля терминала из `.vscode/settings.json`).

1. **Дать Dropbox докачать папку проекта** (проверить: `data\wordnet\data.noun` ≈ 14.6 МБ,
   `data\ruwordnet\ruwordnet.db` ≈ 75 МБ существуют локально).
2. **Подтянуть код из git** (в папке проекта):
   ```powershell
   git status          # локальных правок быть не должно
   git pull
   ```
3. **Создать окружение и проверить** — одна команда:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
   ```
   Скрипт: создаст `.venv`, поставит зависимости (`requirements.txt` + `pip install -e .`),
   покажет состояние git, проверит наличие файлов `data/`, прогонит `pytest`.
   Ожидаемо в конце: `217 passed, 1 skipped`.
4. VS Code: `File → Open Folder` → выбрать папку проекта. Он подхватит `.vscode/settings.json`
   (интерпретатор `.venv`, pytest, shell integration) и предложит недостающие расширения из
   `.vscode/extensions.json`.

Если `data/` ещё не докачался, `bootstrap.ps1` подскажет команды `scripts\fetch_*.py`
(но при работающем Dropbox это не нужно).

---

## Ежедневный цикл (обе машины)

```powershell
git pull                     # взять код
git add -A; git commit -m "..."  # зафиксировать правки
git push                     # отправить
```
Всё остальное (`data/`, `models/`, `work*/`) едет через Dropbox само — **архивы не нужны**.

---

## Что важно НЕ делать

* **Не коммитить** `.venv/`, `data/`, `work*/` — они в `.gitignore` (данные 126 МБ в git не место).
* **Не синхронизировать `.venv` через Dropbox**: тысячи мелких файлов + блокировки (Python падает
  с `PermissionError` при записи), плюс venv непереносим. Если он случайно попал в Dropbox —
  поставьте игнор (папка останется локально, с сервера удалится):
  ```powershell
  Set-Content -Path "$env:USERPROFILE\Dropbox\Fractal AI\.venv" -Stream com.dropbox.ignored -Value 1
  ```
* **Не работать одновременно** на двух машинах в одной папке Dropbox: правки `.git` и файлов
  конфликтуют (Dropbox создаст «conflicted copy», git-репозиторий может побиться).
  При переключении: `git push` на первой → дождаться синка → работать на второй.
* **Не открывать проект в VS Code на двух машинах одновременно** с работающим Cline
  (история чата в `%USERPROFILE%\.cline` может конфликтовать).

---

## История чата Cline

Cline 4.x хранит историю в `%USERPROFILE%\.cline\data\sessions\` — это **не** в Dropbox и **не** в git.
Переносится архивом `cline-history.zip` (или копированием папки): установить Cline, закрыть VS Code,
распаковать в `%USERPROFILE%\.cline`, открыть `History`. Перед распаковкой на машине, где история уже есть,
сделайте бэкап её `.cline`.

---

## Проверка «всё ли на месте»

```powershell
git log --oneline -1                     # e91f23a или новее
git status -sb                           # ## main...origin/main (без "ahead")
.\.venv\Scripts\python.exe -m pytest -q  # 217 passed, 1 skipped
python -m src.cli info --model models\model_en            # модель читается
python -m src.cli info --model models\model_ru
python -m src.cli info --model models\model_unilan
python -m src.cli classify --model models\model_unilan --word кошка
```
