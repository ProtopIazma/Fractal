# Поставки ролей: Master/ и Worker/, публикация воркера (GitHub)

В проекте — **один источник кода** (`src/`). Из него генерируются две **поставки**:

| Папка | Роль | Кому нужна | Публикуется? |
|---|---|---|---|
| `Master/` | мастер (`split`/`merge`/`classify`/`place`) | тот, кто держит онтологию и рулит циклом | **нет** (приватно) |
| `Worker/` | воркер (`train-part`), только `numpy` | участники, обучающие части на своих ПК | **да** (публичный репозиторий) |

## 1. Почему одну папку нельзя «открыть» внутри общего репозитория

Git публикует **весь репозиторий целиком**. Спрятать одну папку (или показать только её) в рамках
одного репозитория нельзя. Поэтому «открыть только воркер» = выложить содержимое `Worker/`
**в отдельный публичный репозиторий**. Мастер, `data/`, скрипты и тесты остаются в приватном.

## 2. Ограничение, которое нельзя обойти

`code_version` (sha256 ядровых файлов) обязан **совпадать** у мастера и воркера — иначе `merge`
откажет. Значит:
* ядро (состав `code_version`: `berkovich_encoder`, `berkovich_line`, `padic_object`, `padic_base`,
  `berkovich_model`, `parallel`) **нельзя урезать** у воркера — оно открыто (`tree_ops`/`fsutil`
  тоже нужны, но в `code_version` не входят);
* скрыть получится только то, что воркеру не нужно: онтологию/`data/`, `scripts/`, `tests/`,
  мастер-CLI, отчёты оценки.

## 3. Как собрать поставки

```powershell
# из корня репозитория (окружение мастера)
.\.venv\Scripts\python.exe _build\make_supply.py            # Master/ + Worker/ (+ wheel)
.\.venv\Scripts\python.exe _build\make_supply.py --zip      # плюс master.zip/worker.zip
```
Скрипт:
1. собирает wheel (`uv build`), кладёт его в `Master/dist/` и `Worker/dist/`;
2. копирует `src/` в обе поставки («только для чтения»; править надо в корне!);
3. генерирует `README.md`, `INSTALL.md`, `GUI.md`, `requirements.txt`, `ROLE.txt`, лаунчеры
   (`GUI.md` — инструкция к окну роли; у мастера описана и подвкладка **«4. Адресация»**);
4. **проверяет, что `code_version` совпал** — иначе завершается ошибкой (защита от рассинхрона).

> `Master/` и `Worker/` — **генерируемые** (в `.gitignore`). Не редактируйте их `src/` вручную:
> источник истины — корневой `src/`. Пересборка — той же командой.

## 4. Публикация Worker/ в отдельный публичный репозиторий (способ C)

Выгружаем **только содержимое** `Worker/` в публичный репозиторий, история не смешивается.

### Способ C0 — встроенной командой `--publish` (проще всего)
```powershell
# репозиторий-назначение должен УЖЕ существовать (создайте его пустым на GitHub)
.\.venv\Scripts\python.exe _build\make_supply.py --publish https://github.com/<user>/fractal-worker.git
# опции:  --branch <ветка>   --message "<сообщение коммита>"
```
Скрипт сам: собирает поставки, проверяет `code_version`, инициализирует git в `Worker/`
(или использует существующий), добавляет `origin`, коммитит и делает `push -u origin <branch>`.
Повторный запуск — идемпотентен (обновит имеющийся репозиторий воркера).
Нужны настроенные git-права (HTTPS-токен или SSH).

### Вариант C1 — вручную через `git` (самый простой, история «одним коммитом»)
```powershell
cd Worker
git init -b main
git add .
git commit -m "worker supply: code_version <cv>"
git remote add origin https://github.com/<user>/fractal-worker.git
git push -u origin main
```

### Вариант C2 — через `git subtree push` (история воркера поддерживается)
```powershell
# из корня приватного репозитория; Worker/ уже закоммичен в приватный репо
git subtree push --prefix Worker https://github.com/<user>/fractal-worker.git main
```

### Обновление воркера после правок кода
```powershell
.\.venv\Scripts\python.exe _build\make_supply.py --publish https://github.com/<user>/fractal-worker.git
#  (или вручную: пересобрать, затем commit+push в Worker/.git | subtree push)
```

## 5. Что видит пользователь воркера (на чистой машине)

```bash
git clone https://github.com/<user>/fractal-worker.git
cd fractal-worker
pip install dist/fractal_worker-*.whl          # или: pip install .
fractal-worker train-part --part part_0 --epochs 20
```
Ни онтологии, ни `data/`, ни исходников проекта не требуется — только `numpy` (ставится как
зависимость wheel) и каталог части. Проверено: профиль `src.runner` **не импортирует** онтологию
(тест `tests/test_cli_roles.py::test_worker_cli_does_not_import_ontology`).

## 6. Честные замечания

* **Ядро воркера открыто** (иначе `code_version` не сойдётся с мастером). Если это неприемлемо —
  увы, протокол слияния требует одинакового кода; альтернатива — вообще не делить на роли.
* **Два репозитория надо синхронизировать**: любая правка ядра поднимает `code_version`, значит
  нужно пересобрать и заново выложить `Worker/` и обновить мастер. Забыли — `merge` откажет
  (это безопасно: ошибка заметная, а не тихая).
* **Dropbox**: папки `Master/`, `Worker/`, `build/`, `dist/` и `*.zip` внесены в `.gitignore`.
  Сами артефакты в Dropbox лучше не синхронизировать (замедляет и может блокировать файлы).
