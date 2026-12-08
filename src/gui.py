# ==============================================================================
# ФАЙЛ: gui.py
# НАЗНАЧЕНИЕ: Графический интерфейс (tkinter) для ролей МАСТЕР и ВОРКЕР — без текстовых команд.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Графический интерфейс (tkinter) — обойтись без текстовых команд.

Запуск (после ``pip install``):

    fractal-gui-master   # окно мастера: split / merge / classify / place
    fractal-gui-worker   # окно воркера: train-part / train-all / info
    fractal-gui          # обе роли во вкладках (``python -m src.gui``)

Внешних зависимостей нет: стандартный ``tkinter`` + ``numpy`` для обучения. Команды идут в фоне
(окно не «зависает»), вывод печатается в лог-панель. Логика та же, что у CLI: вызываются
``src.cli.cmd_*`` (мастер) и ``src.runner.cmd_*`` (воркер).

Ввод защищён от ошибок:
  * пути к моделям/каталогам/файлам выбираются проводником («Обзор…»), а не набираются руками;
  * там, где допустимы только фиксированные значения (язык ``en``/``ru``) — выпадающий список;
  * числовые поля принимают только цифры (дробные — цифры и один разделитель);
  * связанные поля включаются/выключаются (при ``--build`` не нужна модель-источник, без него —
    не нужны поля онтологии), язык подставляется из ``model.json`` выбранной модели;
  * перед запуском значения проверяются: при ошибке команда не выполняется, проблемы показываются
    в логе и в диалоге;
  * из панели «Результат / лог» можно копировать выделенный фрагмент (Ctrl+C, правая кнопка мыши
    или кнопка «Копировать выделенное»).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import queue
import re
import sys
import threading

__all__ = ["available", "create_app", "run_command", "main", "main_master", "main_worker",
           "only_int", "only_float", "parse_int", "parse_float", "model_info", "describe_model",
           "is_model_dir", "tree_stats", "split_limits_text", "build_preview_text",
           "resolve_ontology_root"]

# Языки онтологии: единственные допустимые значения (совпадают с choices в CLI).
LANG_CHOICES = ("en", "ru")
# Валидатор «только цифры»: пустая строка допустима (значение по умолчанию подставится позже).
_INT_RE = re.compile(r"^\d*$")
# Дробное число: цифры и максимум один разделитель (точка или запятая), пусто — допустимо.
_FLOAT_RE = re.compile(r"^\d*(?:[.,]\d*)?$")


def only_int(text: str) -> bool:
    """Допустим ли ввод в целочисленное поле (только цифры; пусто — можно)."""
    return bool(_INT_RE.match(text or ""))


def only_float(text: str) -> bool:
    """Допустим ли ввод в дробное поле (цифры + один разделитель ``.``/``,``; пусто — можно)."""
    return bool(_FLOAT_RE.match(text or ""))


def parse_int(text: str, default=None):
    """Целое из текста поля: ``default`` при пустом/некорректном значении."""
    text = (text or "").strip()
    if not text or not only_int(text):
        return default
    return int(text)


def parse_float(text: str, default=None):
    """Дробное из текста поля (запятая приводится к точке); ``default`` при ошибке."""
    text = (text or "").strip().replace(",", ".")
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def model_info(path: str) -> dict:
    """Прочитать ``model.json`` модели/части; пустой словарь, если файла нет.

    Нужно для проверки связанных данных: язык, ``q``, ``dim``, число узлов берутся из модели,
    а не вводятся руками.
    """
    if not path:
        return {}
    manifest = os.path.join(str(path).strip(), "model.json")
    if not os.path.isfile(manifest):
        return {}
    try:
        with open(manifest, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def describe_model(path: str) -> str:
    """Короткая подпись выбранной модели/части (язык, q, dim, узлы) или пустая строка."""
    path = (path or "").strip()
    if not path:
        return ""
    info = model_info(path)
    if not info:
        return "" if os.path.isdir(path) else "файл/каталог не найден"
    bits = []
    if "lang" in info:
        bits.append(f"язык={info['lang']}")
    if "q" in info:
        bits.append(f"q={info['q']}")
    if "dim" in info:
        bits.append(f"dim={info['dim']}")
    if "n_nodes" in info:
        bits.append(f"узлов={info['n_nodes']}")
    return ", ".join(bits)


def is_model_dir(path: str) -> bool:
    """Похож ли каталог на сохранённую модель/часть (есть ``model.json``)."""
    path = (path or "").strip()
    return bool(path) and os.path.isfile(os.path.join(path, "model.json"))


def tree_stats(path: str) -> dict:
    """Ограничения разбиения для сохранённой модели: ветвление корня и предел ``k``.

    Возвращает ``{}``, если модель не читается. Загрузка модели ~70 мс, поэтому вызывать
    только по действию пользователя (выбор модели), а не на каждый введённый символ.
    """
    path = (path or "").strip()
    if not is_model_dir(path):
        return {}
    try:
        from src.berkovich_model import BerkovichModel
        from src.parallel import _max_parts          # ровно тот предел, что использует split
        model = BerkovichModel.load(path)
        tree = model.tree
        if not int(tree.n_nodes):
            return {}
        return {"n_nodes": int(tree.n_nodes),
                "arity": int(len(tree.children[0])),
                "max_parts": int(_max_parts(tree, 0)),
                "q": int(tree.q),
                "max_depth": int(tree.max_depth)}
    except Exception:                                          # noqa: BLE001
        return {}


def split_limits_text(stats: dict) -> str:
    """Подсказка про ограничения ``k``: до скольких частей режется плоско и где предел."""
    if not stats:
        return ""
    return ("ветвление корня=%d → плоский разрез до %d частей, предел k=%d"
            % (stats["arity"], stats["arity"], stats["max_parts"]))


def build_preview_text(lang: str, root: str, limit, data_dir: str, db: str) -> str:
    """Что именно соберётся из онтологии (дешёвые проверки, без разбора словаря).

    Фактический корень и число узлов уточняет ``resolve_ontology_root`` в фоне.
    """
    lang = (lang or "en").strip().lower()
    if lang == "ru":
        path = (db or "").strip()
        ok = bool(path) and os.path.isfile(path)
        where = "RuWordNet " + (path or "—")
    else:
        path = (data_dir or "").strip()
        ok = bool(path) and os.path.isfile(os.path.join(path, "data.noun"))
        where = "WordNet " + (path or "—")
    size = parse_int(str(limit), 0) or 0
    return "сборка: %s %s · корень: %s · лимит %d узлов (≈)" % (
        where, "√" if ok else "× не найден", (root or "").strip() or "—", size)


def resolve_ontology_root(lang: str, root: str, data_dir: str, db: str,
                          limit: int = 1000, pos: str = "N") -> str:
    """Каким узлом реально станет ``--root`` и сколько узлов попадёт в модель.

    Повторяет логику ``src.cli._model_from_ontology``: загрузка онтологии → свёртка DAG в
    дерево → поиск корня по id/лемме → BFS до ``limit``. Тяжело (разбор словаря), поэтому
    вызывается из фонового потока.
    """
    try:
        from src.cli import _bfs                              # та же логика выбора корня
        from src.ontology_io import load_ruwordnet, load_wordnet
        from src.tree_ops import single_parent
    except Exception as exc:                                   # noqa: BLE001
        return "корень: проверка недоступна (%s)" % exc
    lang = (lang or "en").strip().lower()
    want = (root or "").strip()
    try:
        onto = (load_ruwordnet(db, pos_marker=(pos or None)) if lang == "ru"
                else load_wordnet(data_dir))
        sp = single_parent(onto.parents)
        child: dict = {}
        for node, parent in sp.items():
            if parent is not None:
                child.setdefault(parent, []).append(node)
        roots = [n for n in onto.node_ids if sp.get(n) is None]
        if want in sp:
            root_id, how = want, "по id"
        else:
            cands = sorted(n for n in onto.node_ids
                           if any(want.lower() in w for w in onto.labels.get(n, ())))
            if cands:
                root_id, how = cands[0], "по лемме"
            else:
                root_id = roots[0] if roots else onto.node_ids[0]
                how = "корень онтологии (совпадений нет)"
        nodes = _bfs(child, root_id, max(1, int(limit)))
        label = "/".join(list(onto.labels.get(root_id, ()))[:2]) or root_id
        return "корень: %s → %s «%s» (%s) · фактически %d узлов" % (
            want or "—", root_id, label, how, len(nodes))
    except Exception as exc:                                   # noqa: BLE001
        return "корень: ошибка проверки (%s: %s)" % (type(exc).__name__, exc)


def available() -> bool:
    """Доступен ли ``tkinter`` (GUI)."""
    try:
        import tkinter  # noqa: F401
        return True
    except Exception:                                         # noqa: BLE001
        return False


def run_command(func, **kwargs):
    """Выполнить ``cmd_*``-функцию как в CLI: собрать ``Namespace`` и перехватить stdout/stderr.

    Возвращает ``(rc, text)``. Исключения не пробрасываются наружу, а попадают в текст лога.
    """
    args = argparse.Namespace(**kwargs)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = int(func(args))
    except Exception as exc:                                  # noqa: BLE001
        buf.write(f"[ошибка] {type(exc).__name__}: {exc}\n")
        rc = 1
    return rc, buf.getvalue()


def _master_commands():
    """Команды мастера (cli). Импорт ленивый: воркер-профиль эту ветку не выполняет."""
    from src.cli import (cmd_classify, cmd_geom_address, cmd_merge, cmd_place,
                         cmd_split, cmd_vector_address)
    return cmd_split, cmd_merge, cmd_classify, cmd_place, cmd_geom_address, cmd_vector_address


def _worker_commands():
    """Команды воркера (runner). Никакой онтологии."""
    from src.runner import cmd_info, cmd_train_all, cmd_train_part
    return cmd_train_part, cmd_train_all, cmd_info
def create_app(role: str = "both"):
    """Создать (но не запускать) окно GUI для роли ``master``/``worker``/``both``.

    Возвращает экземпляр ``tkinter.Tk``: вызовите ``app.mainloop()`` для показа окна
    (в тестах достаточно ``app.update()`` + ``app.destroy()``).
    """
    import tkinter as tk
    from tkinter import scrolledtext, ttk

    class App(tk.Tk):
        def __init__(self):
            super().__init__()
            self.title({"master": "Fractal AI — МАСТЕР",
                        "worker": "Fractal AI — ВОРКЕР"}.get(role, "Fractal AI — мастер / воркер"))
            self.geometry("980x700")
            self.minsize(760, 520)
            self._busy = False
            self._buttons = []
            self._inputs = []
            self._browse_of = {}           # поле -> кнопка «Обзор…» (включаем/выключаем вместе)
            self._sync_hooks = []          # пересчёт доступности полей (связанные данные)
            self._results_q = queue.Queue()   # результаты фоновых задач (Tk трогаем только из main)
            self._pending = 0
            self._ui_q = queue.Queue()        # прогресс/сообщения из фоновых задач
            self._train_stop = None           # Event для мягкой паузы обучения
            self._btn_pause = None
            self._closing = False             # окно закрывается: новые фоновые задачи не стартуем
            self._log_widget = None
            self._log_menu = None
            # валидаторы ввода регистрируем у окна (Tcl-команды для validatecommand)
            self._vk_int = self.register(only_int)
            self._vk_float = self.register(only_float)
            nb = ttk.Notebook(self)
            nb.pack(fill="both", expand=True, padx=6, pady=6)
            if role in ("master", "both"):
                self._build_master(nb)
            if role in ("worker", "both"):
                self._build_worker(nb)
            self._build_log()

        # ---------------- общие элементы ----------------
        def _field(self, parent, row, label, var, *, kind="text", values=None,
                   browse=None, width=54):
            """Строка формы: подпись + поле + (необязательно) кнопка «Обзор…».

            * ``values`` — список допустимых значений: вместо свободного ввода выпадающий список;
            * ``kind`` = ``int``/``float`` — при вводе разрешены только цифры (и один разделитель);
            * ``browse`` — функция проводника, вызываемая кнопкой «Обзор…».
            """
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=3)
            if values is not None:
                w = ttk.Combobox(parent, textvariable=var, values=list(values),
                                 state="readonly", width=width)
            else:
                w = ttk.Entry(parent, textvariable=var, width=width)
                if kind == "int":
                    w.configure(validate="key", validatecommand=(self._vk_int, "%P"))
                elif kind == "float":
                    w.configure(validate="key", validatecommand=(self._vk_float, "%P"))
            w.grid(row=row, column=1, sticky="we", padx=4, pady=3)
            self._inputs.append(w)
            if browse is not None:
                btn = ttk.Button(parent, text="Обзор…", width=10, command=browse)
                btn.grid(row=row, column=2, sticky="w", padx=(0, 4), pady=3)
                self._browse_of[w] = btn
            return w

        def _enable(self, widget, enabled):
            """Включить/выключить поле вместе с его кнопкой «Обзор…»."""
            self._set_state(widget, enabled)
            btn = self._browse_of.get(widget)
            if btn is not None:
                btn.configure(state="normal" if enabled else "disabled")

        def _button(self, parent, row, col, text, command, span=1):
            b = ttk.Button(parent, text=text, command=command)
            b.grid(row=row, column=col, columnspan=span, sticky="we", padx=4, pady=6)
            self._buttons.append(b)
            return b

        # ---- проводники (выбор файлов/каталогов вместо ручного набора пути) ----
        def _pick_dir(self, var, title):
            """Выбрать каталог (может ещё не существовать — например, каталог результата)."""
            from tkinter import filedialog
            cur = var.get().strip()
            initial = cur if os.path.isdir(cur) else os.getcwd()
            path = filedialog.askdirectory(parent=self, title=title, initialdir=initial)
            if path:
                var.set(os.path.normpath(path))

        def _pick_model(self, var, title, on_pick=None):
            """Выбрать модель/часть: проводник открывается на файле ``model.json`` (или ``.npz``).

            В поле попадает **каталог** выбранного файла — именно его ожидают команды проекта.
            """
            from tkinter import filedialog
            cur = var.get().strip()
            initial = cur if os.path.isdir(cur) else os.getcwd()
            path = filedialog.askopenfilename(
                parent=self, title=title, initialdir=initial,
                filetypes=[("Модель (model.json)", "model.json"),
                           ("Файл модели (model.npz)", "model.npz"),
                           ("Все файлы", "*.*")])
            if path:
                var.set(os.path.normpath(os.path.dirname(path)))
                if on_pick is not None:
                    on_pick()

        def _pick_file(self, var, title, filetypes):
            """Выбрать конкретный файл (например, базу RuWordNet ``.db``)."""
            from tkinter import filedialog
            cur = var.get().strip()
            initial = os.path.dirname(cur) if cur else os.getcwd()
            path = filedialog.askopenfilename(parent=self, title=title, initialdir=initial,
                                              filetypes=filetypes)
            if path:
                var.set(os.path.normpath(path))

        def _log(self, text):
            if self._log_widget is None:
                return
            self._log_widget.configure(state="normal")
            self._log_widget.insert("end", text if text.endswith("\n") else text + "\n")
            self._log_widget.see("end")
            self._log_widget.configure(state="disabled")

        def _build_log(self):
            frame = ttk.LabelFrame(self, text="Результат / лог  (выделить мышью → Ctrl+C)")
            frame.pack(fill="both", expand=True, padx=6, pady=(0, 6))
            self._log_widget = scrolledtext.ScrolledText(frame, height=12, wrap="word")
            self._log_widget.pack(fill="both", expand=True, padx=4, pady=4)
            self._log_widget.configure(state="disabled")
            # Копирование из «только для чтения» виджета: своё меню + горячие клавиши.
            self._log_menu = tk.Menu(self, tearoff=0)
            self._log_menu.add_command(label="Копировать", command=self._copy_log_selection,
                                       accelerator="Ctrl+C")
            self._log_menu.add_command(label="Выделить всё", command=self._select_all_log)
            self._log_menu.add_separator()
            self._log_menu.add_command(label="Очистить лог", command=self._clear_log)
            self._log_widget.bind("<Button-3>", self._show_log_menu)
            for seq in ("<Control-c>", "<Control-C>", "<Control-Insert>"):
                self._log_widget.bind(seq, self._copy_event)
            bar = ttk.Frame(frame)
            bar.pack(fill="x")
            ttk.Button(bar, text="Копировать выделенное",
                       command=self._copy_log_selection).pack(side="right", padx=4, pady=2)
            ttk.Button(bar, text="Очистить лог",
                       command=self._clear_log).pack(side="right", padx=4, pady=2)

        def _show_log_menu(self, event):
            try:
                self._log_menu.tk_popup(event.x_root, event.y_root)
            finally:
                self._log_menu.grab_release()
            return "break"

        def _copy_event(self, _event=None):
            self._copy_log_selection()
            return "break"

        def _copy_log_selection(self):
            """Скопировать выделенный фрагмент лога в буфер обмена."""
            try:
                text = self._log_widget.get("sel.first", "sel.last")
            except tk.TclError:
                return
            if not text:
                return
            self.clipboard_clear()
            self.clipboard_append(text)

        def _select_all_log(self):
            self._log_widget.tag_add("sel", "1.0", "end-1c")

        def _clear_log(self):
            self._log_widget.configure(state="normal")
            self._log_widget.delete("1.0", "end")
            self._log_widget.configure(state="disabled")

        def _set_state(self, widget, enabled):
            """Включить/выключить поле (для выпадающего списка — readonly вместо normal)."""
            try:
                if isinstance(widget, ttk.Combobox):
                    widget.configure(state="readonly" if enabled else "disabled")
                else:
                    widget.configure(state="normal" if enabled else "disabled")
            except tk.TclError:
                pass

        def _set_busy(self, busy):
            self._busy = busy
            for b in self._buttons:
                b.configure(state="disabled" if busy else "normal")
            for w in self._inputs:
                self._set_state(w, not busy)
            if not busy:                       # вернуть «логические» состояния полей
                for hook in self._sync_hooks:
                    hook()

        # ---- фоновые задачи: Tk трогаем только из главного потока ----
        def destroy(self):
            """Закрыть окно: остановить паузу-обучение и запретить новые фоновые задачи."""
            self._closing = True
            if self._train_stop is not None:
                self._train_stop.set()
            super().destroy()

        def _start_worker(self, task):
            """Выполнить ``task()`` в потоке; её результат-функция вызовется в главном потоке.

            Так избегаем вызовов Tk из потока (``after``/``StringVar.set`` вне main-loop
            небезопасны и падают с «main thread is not in main loop»).
            """
            self._pending += 1

            def work():
                try:
                    self._results_q.put((task(), None))
                except Exception as exc:                   # noqa: BLE001
                    self._results_q.put((None, exc))

            threading.Thread(target=work, daemon=True).start()
            self.after(100, self._poll_results)

        def _post(self, fn):
            """Выполнить ``fn`` в главном потоке (вызывается из фоновой задачи)."""
            self._ui_q.put(fn)

        def _pause_training(self):
            """Мягкая пауза: обучение остановится после текущей эпохи, прогресс сохранится."""
            if self._train_stop is None or self._train_stop.is_set():
                self._log("[пауза] обучение не запущено (или пауза уже запрошена)")
                return
            self._train_stop.set()
            self._btn_pause.configure(state="disabled")
            self._log("[пауза] останавливаю после текущей эпохи — прогресс сохранится")

        def _poll_results(self):
            """Забрать готовые результаты из очередей и применить их в главном потоке."""
            while True:
                try:
                    apply, error = self._results_q.get_nowait()
                except queue.Empty:
                    break
                self._pending -= 1
                if error is not None:
                    self._log("[ошибка фоновой задачи] %r" % (error,))
                elif apply is not None:
                    try:
                        apply()
                    except tk.TclError:            # окно закрыли
                        return
            while True:
                try:
                    fn = self._ui_q.get_nowait()
                except queue.Empty:
                    break
                try:
                    fn()
                except tk.TclError:                # окно закрыли
                    return
            try:
                if (self._pending > 0 or self._busy) and self.winfo_exists():
                    self.after(100, self._poll_results)
            except tk.TclError:
                pass

        def _run_async(self, title, func, check=None, **kwargs):
            """Запустить команду в фоне (окно не «зависает») и вывести результат в лог.

            ``check`` — функция, возвращающая список проблем ввода; при непустом списке команда
            **не** запускается, ошибки показываются в логе и в диалоге.
            """
            if self._busy:
                self._log("[занято] дождитесь завершения текущей операции")
                return
            errors = list(check() if check else [])
            if errors:
                self._log(f"\n=== {title}: запуск отменён (проверьте поля) ===")
                for err in errors:
                    self._log("[ошибка ввода] " + err)
                from tkinter import messagebox
                messagebox.showerror("Проверьте поля", "\n".join(errors), parent=self)
                return
            self._busy = True
            self._set_busy(True)
            self._log(f"\n=== {title} ===")

            def task():
                rc, out = run_command(func, **kwargs)
                return lambda: self._done(rc, out.rstrip())

            self._start_worker(task)

        def _done(self, rc, text):
            self._log(text or "(пустой вывод)")
            self._log(f"[{'OK' if rc == 0 else 'код ' + str(rc)}]")
            self._busy = False
            self._set_busy(False)
        # ---------------- вкладка МАСТЕР ----------------
        def _build_master(self, nb):
            cmd_split, cmd_merge, cmd_classify, cmd_place, cmd_geom_address, cmd_vector_address = _master_commands()
            tab = ttk.Frame(nb)
            nb.add(tab, text="МАСТЕР")
            sub = ttk.Notebook(tab)
            sub.pack(fill="both", expand=True, padx=2, pady=2)

            # 1) split
            sp = ttk.Frame(sub)
            sp.columnconfigure(1, weight=1)
            sub.add(sp, text="1. Нарезать (split)")
            v_src = tk.StringVar(value=os.path.join("models", "model_en"))
            v_out = tk.StringVar(value="work")
            v_k = tk.StringVar(value="3")
            v_lang = tk.StringVar(value="en")
            v_root = tk.StringVar(value="animal")
            v_limit = tk.StringVar(value="1000")
            v_data = tk.StringVar(value=os.path.join("data", "wordnet"))
            v_db = tk.StringVar(value=os.path.join("data", "ruwordnet", "ruwordnet.db"))
            v_build = tk.BooleanVar(value=False)
            v_hier = tk.BooleanVar(value=False)
            v_src_info = tk.StringVar(value="")
            v_build_info = tk.StringVar(value="")
            v_root_info = tk.StringVar(value="")
            v_hier_hint = tk.StringVar(value="")
            limits: dict = {}                  # ветвление корня / предел k выбранной модели

            e_src = self._field(sp, 0, "Модель-источник (--source)", v_src, browse=lambda:
                                self._pick_model(v_src, "Выберите модель (model.json)", update_src))
            self._field(sp, 1, "Куда сохранить части (--out)", v_out, browse=lambda:
                        self._pick_dir(v_out, "Каталог для частей"))
            self._field(sp, 2, "Число частей k", v_k, kind="int")
            e_build = ttk.Checkbutton(sp, text="Собрать из онтологии (--build)", variable=v_build)
            e_build.grid(row=3, column=0, sticky="w", padx=4, pady=2)
            e_hier = ttk.Checkbutton(sp, text="Иерархически (--hierarchical)", variable=v_hier)
            e_hier.grid(row=3, column=1, sticky="w", padx=4, pady=2)
            e_lang = self._field(sp, 4, "Язык онтологии", v_lang, values=LANG_CHOICES, width=10)
            e_root = self._field(sp, 5, "Корень онтологии (--root)", v_root)
            e_limit = self._field(sp, 6, "Лимит узлов (--limit)", v_limit, kind="int")
            e_data = self._field(sp, 7, "data-dir (WordNet)", v_data, browse=lambda:
                                 self._pick_dir(v_data, "Каталог WordNet"))
            e_db = self._field(sp, 8, "db (RuWordNet)", v_db, browse=lambda:
                               self._pick_file(v_db, "База RuWordNet",
                                               [("RuWordNet (.db)", "*.db"), ("Все файлы", "*.*")]))
            for row, var in ((9, v_src_info), (10, v_build_info),
                             (11, v_root_info), (12, v_hier_hint)):
                ttk.Label(sp, textvariable=var, foreground="#555").grid(
                    row=row, column=0, columnspan=3, sticky="w", padx=4, pady=(2, 0))

            root_busy = {"on": False}

            def update_src():
                """Показать параметры модели и её пределы разбиения (связанные данные)."""
                path = v_src.get().strip()
                limits.clear()
                if not v_build.get():
                    limits.update(tree_stats(path))
                if is_model_dir(path):
                    text = "модель: " + describe_model(path)
                else:
                    text = ("модель не найдена: " + path) if path else "модель не выбрана"
                lim = split_limits_text(limits)
                v_src_info.set(text + ((" · " + lim) if lim else ""))
                lang = model_info(path).get("lang")
                if lang in LANG_CHOICES:
                    v_lang.set(lang)
                update_build_info()
                update_hier_hint()

            def update_build_info():
                """Что соберётся из онтологии + (в фоне) каким узлом станет корень."""
                if not v_build.get():
                    v_build_info.set("")
                    v_root_info.set("")
                    return
                v_build_info.set(build_preview_text(v_lang.get(), v_root.get(), v_limit.get(),
                                                    v_data.get(), v_db.get()))
                check_root_async()

            def check_root_async():
                """Проверка корня онтологии в фоне: разбор словаря идёт ~1–3 с, окно не замирает."""
                if self._closing or root_busy["on"]:
                    return
                root_busy["on"] = True
                v_root_info.set("корень: проверяю…")
                params = dict(lang=v_lang.get(), root=v_root.get().strip(),
                              data_dir=v_data.get().strip(), db=v_db.get().strip(),
                              limit=parse_int(v_limit.get(), 1000) or 1000, pos="N")

                def task():
                    try:
                        text = resolve_ontology_root(**params)
                    except Exception as exc:               # noqa: BLE001
                        text = "корень: ошибка проверки (%s)" % exc

                    def apply():
                        root_busy["on"] = False
                        v_root_info.set(text)

                    return apply

                self._start_worker(task)

            def update_hier_hint():
                """Подсказка про иерархичность: при ``k > ветвления`` она включается сама."""
                if self._busy:
                    return
                arity = int(limits.get("arity") or 0)
                maxp = int(limits.get("max_parts") or 0)
                k = parse_int(v_k.get(), 0) or 0
                if arity and k > arity:
                    if not v_hier.get():
                        v_hier.set(True)
                    self._enable(e_hier, False)
                    hint = "включено автоматически: k=%d > ветвления корня (%d)" % (k, arity)
                else:
                    self._enable(e_hier, True)
                    hint = ("не обязательно: k ≤ %d — плоский разрез" % arity) if arity else ""
                if arity and maxp and k > maxp:
                    hint += " · предел k=%d" % maxp
                v_hier_hint.set(hint)

            def sync_split():
                """Связанные поля: при --build модель не нужна, а поля онтологии — наоборот."""
                build = bool(v_build.get())
                self._enable(e_src, not build and not self._busy)
                for widget in (e_lang, e_root, e_limit, e_data, e_db):
                    self._enable(widget, build and not self._busy)
                update_hier_hint()

            def check_split():
                errs = []
                if v_build.get():
                    if v_lang.get() not in LANG_CHOICES:
                        errs.append("Язык онтологии: допустимы только en или ru.")
                    if (parse_int(v_limit.get(), 0) or 0) < 1:
                        errs.append("Лимит узлов: нужно целое число ≥ 1.")
                    if v_lang.get() == "en":
                        if not os.path.isfile(os.path.join(v_data.get().strip(), "data.noun")):
                            errs.append("data-dir (WordNet): не найден файл data.noun.")
                    elif not os.path.isfile(v_db.get().strip()):
                        errs.append("db (RuWordNet): файл базы не найден.")
                else:
                    if not v_src.get().strip():
                        errs.append("Модель-источник: укажите каталог модели (кнопка «Обзор…»).")
                    elif not is_model_dir(v_src.get()):
                        errs.append("Модель-источник: в каталоге нет model.json — это не модель.")
                if not v_out.get().strip():
                    errs.append("Куда сохранить части: путь не может быть пустым.")
                k = parse_int(v_k.get(), 0) or 0
                if k < 1:
                    errs.append("Число частей k: нужно целое число ≥ 1.")
                elif limits.get("max_parts") and k > int(limits["max_parts"]):
                    errs.append("Число частей k: больше предела этой модели (%d): предок-узел "
                                "не может стать частью." % int(limits["max_parts"]))
                return errs

            def run_split():
                build = bool(v_build.get())
                self._run_async(
                    "split", cmd_split, check=check_split, build=build,
                    source=(None if build else (v_src.get().strip() or None)),
                    data_dir=v_data.get().strip(), db=v_db.get().strip(), ru_pos="N",
                    lang=v_lang.get(), root=v_root.get().strip(),
                    limit=parse_int(v_limit.get(), 1000), k=parse_int(v_k.get(), 3),
                    hierarchical=bool(v_hier.get()), out=v_out.get().strip(), seed=0, strict=False)

            e_src.bind("<FocusOut>", lambda _e: update_src())
            e_src.bind("<Return>", lambda _e: update_src())
            for widget in (e_root, e_limit, e_data, e_db):
                widget.bind("<FocusOut>", lambda _e: update_build_info())
            e_root.bind("<Return>", lambda _e: update_build_info())
            e_limit.bind("<Return>", lambda _e: update_build_info())
            e_lang.bind("<<ComboboxSelected>>", lambda _e: update_build_info())
            v_build.trace_add("write", lambda *_: (sync_split(), update_build_info()))
            v_k.trace_add("write", lambda *_: update_hier_hint())
            self._sync_hooks.append(sync_split)
            self._button(sp, 13, 1, "Нарезать данные", run_split)
            update_src()
            sync_split()

            # 2) merge
            mg = ttk.Frame(sub)
            mg.columnconfigure(1, weight=1)
            sub.add(mg, text="2. Слить (merge)")
            m_parts = tk.StringVar(value="work")
            m_out = tk.StringVar(value=os.path.join("work", "merged"))
            m_allow = tk.BooleanVar(value=False)
            self._field(mg, 0, "Каталог частей (--parts-dir)", m_parts, browse=lambda:
                        self._pick_dir(m_parts, "Каталог с частями (part_*)"))
            self._field(mg, 1, "Результат (--out)", m_out, browse=lambda:
                        self._pick_dir(m_out, "Куда сохранить слитую модель"))
            ttk.Checkbutton(mg, text="Разрешить несовпадение версий кода",
                            variable=m_allow).grid(row=2, column=0, sticky="w", padx=4, pady=2)

            def check_merge():
                errs = []
                parts = m_parts.get().strip()
                if not parts or not os.path.isdir(parts):
                    errs.append("Каталог частей: каталог не найден.")
                elif not os.path.isfile(os.path.join(parts, "manifest.json")):
                    errs.append("Каталог частей: нет manifest.json (сначала «Нарезать данные»).")
                if not m_out.get().strip():
                    errs.append("Результат: путь не может быть пустым.")
                return errs

            def run_merge():
                self._run_async("merge", cmd_merge, check=check_merge,
                                parts_dir=m_parts.get().strip(), out=m_out.get().strip(),
                                allow_code_mismatch=bool(m_allow.get()), strict=False)

            self._button(mg, 3, 1, "Слить части", run_merge)

            # 3) слово
            wd = ttk.Frame(sub)
            wd.columnconfigure(1, weight=1)
            sub.add(wd, text="3. Слово (classify / place)")
            w_model = tk.StringVar(value=os.path.join("work", "merged"))
            w_word = tk.StringVar(value="cat")
            w_level = tk.StringVar(value="2")
            w_ctx = tk.StringVar(value="")
            w_k = tk.StringVar(value="1")
            w_wsd = tk.BooleanVar(value=False)
            w_noind = tk.BooleanVar(value=False)
            w_info = tk.StringVar(value="")

            e_model = self._field(wd, 0, "Модель (--model)", w_model, browse=lambda:
                                  self._pick_model(w_model, "Выберите модель (model.json)",
                                                   update_word_model))
            self._field(wd, 1, "Слово", w_word)
            self._field(wd, 2, "Уровень (--level, пусто = все)", w_level, kind="int")
            self._field(wd, 3, "Контекст (для WSD)", w_ctx)
            self._field(wd, 4, "k ближайших (для place)", w_k, kind="int")
            ttk.Checkbutton(wd, text="WSD (Lesk)",
                            variable=w_wsd).grid(row=5, column=0, sticky="w", padx=4, pady=2)
            ttk.Checkbutton(wd, text="Без индукции (place)",
                            variable=w_noind).grid(row=5, column=1, sticky="w", padx=4, pady=2)
            ttk.Label(wd, textvariable=w_info, foreground="#555").grid(
                row=6, column=0, columnspan=3, sticky="w", padx=4, pady=(2, 0))

            def update_word_model():
                """Подпись к выбранной модели (язык/размер) — чтобы видеть, что открыто."""
                path = w_model.get().strip()
                if is_model_dir(path):
                    w_info.set("модель: " + describe_model(path))
                else:
                    w_info.set("модель не найдена: " + path if path else "модель не выбрана")

            def check_word(for_place):
                errs = []
                model = w_model.get().strip()
                if not model or not is_model_dir(model):
                    errs.append("Модель: выберите каталог модели (в нём нет model.json).")
                if not w_word.get().strip():
                    errs.append("Слово: поле не может быть пустым.")
                lvl = w_level.get().strip()
                if lvl and parse_int(lvl, None) is None:
                    errs.append("Уровень: только целое число (или пусто = все уровни).")
                if for_place and (parse_int(w_k.get(), 0) or 0) < 1:
                    errs.append("k ближайших: нужно целое число ≥ 1.")
                return errs

            bar = ttk.Frame(wd)
            bar.grid(row=7, column=0, columnspan=3, sticky="we")
            b1 = ttk.Button(bar, text="Классифицировать", command=lambda: self._run_async(
                "classify", cmd_classify, check=lambda: check_word(False),
                model=w_model.get().strip(), word=w_word.get().strip(),
                level=parse_int(w_level.get(), None),
                context=(w_ctx.get().strip() or None), wsd=bool(w_wsd.get()), strict=False))
            b2 = ttk.Button(bar, text="Разместить (place)", command=lambda: self._run_async(
                "place", cmd_place, check=lambda: check_word(True),
                model=w_model.get().strip(), word=w_word.get().strip(),
                level=parse_int(w_level.get(), None), k=parse_int(w_k.get(), 1),
                no_inductive=bool(w_noind.get()), context=(w_ctx.get().strip() or None),
                wsd=bool(w_wsd.get()), strict=False))
            b1.pack(side="left", padx=4)
            b2.pack(side="left", padx=4)
            self._buttons += [b1, b2]
            e_model.bind("<FocusOut>", lambda _e: update_word_model())
            update_word_model()

            # 4) адресация (синонимы/омонимы): под-адрес формы + номер смысла
            ad = ttk.Frame(sub)
            ad.columnconfigure(1, weight=1)
            sub.add(ad, text="4. Адресация (синонимы/омонимы)")
            a_gmodel = tk.StringVar(value=os.path.join("models", "model_en"))
            a_vmodel = tk.StringVar(value=os.path.join("models", "vector_en"))
            a_word = tk.StringVar(value="dog")
            self._field(ad, 0, "Модель геометрии (model.json)", a_gmodel, browse=lambda:
                        self._pick_model(a_gmodel, "Выберите модель (model.json)"))
            self._field(ad, 1, "Модель векторов (vector.json)", a_vmodel, browse=lambda:
                        self._pick_dir(a_vmodel, "Каталог векторной модели"))
            self._field(ad, 2, "Слово", a_word)
            ttk.Label(ad, foreground="#555", text=("синонимы: общий адрес значения + под-адрес формы; "
                                                   "омоним: чтения «слово#k»")).grid(
                row=3, column=0, columnspan=3, sticky="w", padx=4, pady=(2, 0))

            def check_addr(model_var):
                errs = []
                if not model_var.get().strip():
                    errs.append("Модель: путь не может быть пустым.")
                if not a_word.get().strip():
                    errs.append("Слово: поле не может быть пустым.")
                return errs

            abar = ttk.Frame(ad)
            abar.grid(row=4, column=0, columnspan=3, sticky="we")
            a_bg = ttk.Button(abar, text="Адрес: геометрия", command=lambda: self._run_async(
                "geom-address", cmd_geom_address, check=lambda: check_addr(a_gmodel),
                model=a_gmodel.get().strip(), word=a_word.get().strip(), strict=False))
            a_bv = ttk.Button(abar, text="Адрес: вектор", command=lambda: self._run_async(
                "vector-address", cmd_vector_address, check=lambda: check_addr(a_vmodel),
                model=a_vmodel.get().strip(), word=a_word.get().strip()))
            a_bg.pack(side="left", padx=4)
            a_bv.pack(side="left", padx=4)
            self._buttons += [a_bg, a_bv]
        # ---------------- вкладка ВОРКЕР ----------------
        def _build_worker(self, nb):
            cmd_train_part, cmd_train_all, cmd_info = _worker_commands()
            tab = ttk.Frame(nb)
            nb.add(tab, text="ВОРКЕР")
            sub = ttk.Notebook(tab)
            sub.pack(fill="both", expand=True, padx=2, pady=2)

            # обучение
            tr = ttk.Frame(sub)
            tr.columnconfigure(1, weight=1)
            sub.add(tr, text="Обучение (train-part / train-all)")
            w_part = tk.StringVar(value=os.path.join("example", "part_0"))
            w_parts = tk.StringVar(value="work")
            w_ep = tk.StringVar(value="20")
            w_rw = tk.StringVar(value="0.5")
            w_val = tk.StringVar(value="0.15")
            w_pat = tk.StringVar(value="0")
            w_seed = tk.StringVar(value="0")
            w_man = tk.StringVar(value="")
            w_nock = tk.BooleanVar(value=False)
            w_norep = tk.BooleanVar(value=False)
            w_fast = tk.BooleanVar(value=False)
            w_part_info = tk.StringVar(value="")
            e_part = self._field(tr, 0, "Каталог части (--part)", w_part, browse=lambda:
                                 self._pick_model(w_part, "Выберите часть (model.json)", update_part))
            self._field(tr, 1, "Каталог частей (--parts-dir, для train-all)", w_parts, browse=lambda:
                        self._pick_dir(w_parts, "Каталог с частями (part_*)"))
            self._field(tr, 2, "Эпохи (--epochs)", w_ep, kind="int")
            self._field(tr, 3, "route-weight", w_rw, kind="float")
            self._field(tr, 4, "Валидация (--val-frac, 0 = выкл)", w_val, kind="float")
            self._field(tr, 5, "Ранняя остановка (--patience, 0 = выкл)", w_pat, kind="int")
            self._field(tr, 6, "Seed", w_seed, kind="int")
            self._field(tr, 7, "Манифест (--manifest-dir, пусто = рядом с частью)",
                        w_man, browse=lambda: self._pick_dir(w_man, "Каталог манифеста"))
            ttk.Checkbutton(tr, text="Без чекпойнта",
                            variable=w_nock).grid(row=8, column=0, sticky="w", padx=4, pady=2)
            ttk.Checkbutton(tr, text="Без отчёта (train_report.txt)",
                            variable=w_norep).grid(row=8, column=1, sticky="w", padx=4, pady=2)
            ttk.Checkbutton(tr, text="fail-fast (train-all)",
                            variable=w_fast).grid(row=9, column=0, sticky="w", padx=4, pady=2)
            ttk.Label(tr, textvariable=w_part_info, foreground="#555").grid(
                row=10, column=0, columnspan=3, sticky="w", padx=4, pady=(2, 0))

            def update_part():
                """Подпись к выбранной части (язык/размер) — контроль, что открыт нужный каталог."""
                path = w_part.get().strip()
                if is_model_dir(path):
                    w_part_info.set("часть: " + describe_model(path))
                else:
                    w_part_info.set("часть не найдена: " + path if path else "часть не выбрана")

            def train_kwargs():
                return dict(epochs=parse_int(w_ep.get(), 20),
                            route_weight=parse_float(w_rw.get(), 0.5),
                            seed=parse_int(w_seed.get(), 0),
                            val_frac=parse_float(w_val.get(), 0.0),
                            patience=parse_int(w_pat.get(), 0),
                            no_checkpoint=bool(w_nock.get()), no_report=bool(w_norep.get()),
                            strict=False, manifest_dir=(w_man.get().strip() or None),
                            allow_tampered=False)

            def check_train(one_part):
                errs = []
                if one_part:
                    part = w_part.get().strip()
                    if not part or not is_model_dir(part):
                        errs.append("Каталог части: выберите каталог с model.json.")
                else:
                    parts_dir = w_parts.get().strip()
                    if not parts_dir or not os.path.isdir(parts_dir):
                        errs.append("Каталог частей: каталог не найден.")
                    elif not part_dirs():
                        errs.append("Каталог частей: внутри нет ни одной части (part_*).")
                if (parse_int(w_ep.get(), 0) or 0) < 1:
                    errs.append("Эпохи: нужно целое число ≥ 1.")
                rw = parse_float(w_rw.get(), None)
                if rw is None or rw < 0:
                    errs.append("route-weight: нужно число ≥ 0 (например 0.5).")
                vf = parse_float(w_val.get(), None)
                if vf is None or not (0.0 <= vf <= 0.9):
                    errs.append("Валидация --val-frac: число от 0 до 0.9 (0 = выключить).")
                man = w_man.get().strip()
                if man and not os.path.isdir(man):
                    errs.append("Манифест: каталог не найден (или оставьте поле пустым).")
                return errs

            w_progress = tk.StringVar(value="")

            def part_dirs():
                """Каталоги частей: по манифесту (если он есть), иначе все подкаталоги.

                Манифест — источник истины: иначе в «Обучить все части» попадут устаревшие
                каталоги от прежних разбиений (part_1, part_2, merged из старых прогонов).
                """
                parts_dir = w_parts.get().strip()
                names = []
                try:
                    from src.parallel import MANIFEST_NAME, read_manifest
                    if os.path.isfile(os.path.join(parts_dir, MANIFEST_NAME)):
                        names = [os.path.basename(e["path"])
                                 for e in read_manifest(parts_dir).get("parts", ())]
                except Exception:                              # noqa: BLE001
                    names = []
                if not names:
                    names = sorted(name for name in os.listdir(parts_dir)
                                   if os.path.isdir(os.path.join(parts_dir, name)))
                return [os.path.join(parts_dir, name) for name in names]

            def start_training(one_part):
                """Запустить обучение с паузой; повторный запуск продолжает с сохранённого места."""
                if self._busy:
                    self._log("[занято] дождитесь завершения текущей операции")
                    return
                errors = check_train(one_part)
                if errors:
                    self._log("\n=== train: запуск отменён (проверьте поля) ===")
                    for err in errors:
                        self._log("[ошибка ввода] " + err)
                    from tkinter import messagebox
                    messagebox.showerror("Проверьте поля", "\n".join(errors), parent=self)
                    return
                if one_part:
                    targets = [w_part.get().strip()]
                else:
                    targets = part_dirs()
                self._train_stop = threading.Event()
                self._busy = True
                self._set_busy(True)
                self._btn_pause.configure(state="normal")
                self._log("\n=== %s (%d) ===" % ("train-part" if one_part else "train-all",
                                                len(targets)))

                def progress(step):
                    vl = step.get("val_loss")
                    w_progress.set("эпоха %d/%d · train=%.4f%s" % (
                        step["epoch"], step["epochs_requested"], step["train_loss"],
                        "" if vl != vl else " · val=%.4f" % vl))

                def task():
                    from src.berkovich_model import BerkovichModel
                    from src.train_session import train_session, write_report
                    done, failed = [], []
                    for part_dir in targets:
                        if self._train_stop.is_set():
                            break
                        self._post(lambda path=part_dir: w_progress.set(
                            "обучение: " + os.path.basename(path)))
                        try:
                            model = BerkovichModel.load(part_dir, strict=False)
                            kwargs = dict(epochs=parse_int(w_ep.get(), 20),
                                          route_weight=parse_float(w_rw.get(), 0.5),
                                          seed=parse_int(w_seed.get(), 0),
                                          val_frac=parse_float(w_val.get(), 0.0),
                                          patience=parse_int(w_pat.get(), 0),
                                          checkpoint=not bool(w_nock.get()),
                                          manifest_dir=(w_man.get().strip() or None),
                                          save_every=1)          # сохраняем каждую эпоху
                            info = train_session(model, part_dir=part_dir,
                                                 should_stop=self._train_stop.is_set,
                                                 on_epoch=progress, **kwargs)
                            done.append(os.path.basename(part_dir))
                            if not bool(w_norep.get()):
                                write_report(part_dir, info,
                                             val_frac=parse_float(w_val.get(), 0.0),
                                             patience=parse_int(w_pat.get(), 0),
                                             checkpoint=not bool(w_nock.get()))
                            payload = json.dumps({
                                "part": os.path.basename(part_dir),
                                "epochs_done": info["epochs_done"],
                                "total_epoch": info["total_epoch"],
                                "paused": info["paused"],
                                "best_val": (None if info["best_val"] != info["best_val"]
                                             else round(info["best_val"], 4)),
                                "val_loss": [round(v, 4) if v == v else None
                                             for v in info["val_loss"]],
                                "state": info.get("state"),
                            }, ensure_ascii=False)
                            self._post(lambda text=payload: self._log(text))
                        except Exception as exc:                       # noqa: BLE001
                            failed.append(os.path.basename(part_dir))
                            self._post(lambda err=exc: self._log("[ошибка] %r" % (err,)))
                    paused = self._train_stop.is_set()

                    def finish():
                        self._btn_pause.configure(state="disabled")
                        self._train_stop = None
                        w_progress.set("приостановлено" if paused else "готово")
                        summary = "обучено: %s" % (", ".join(done) or "—")
                        if failed:
                            summary += " · сбой: " + ", ".join(failed)
                        if paused:
                            summary += " · ПАУЗА (продолжить — «Обучить…»)"
                        self._done(0 if not failed else 1, summary)

                    return finish

                self._start_worker(task)


            tb = ttk.Frame(tr)
            tb.grid(row=11, column=0, columnspan=3, sticky="we")
            t1 = ttk.Button(tb, text="Обучить часть", command=lambda: start_training(True))
            t2 = ttk.Button(tb, text="Обучить все части", command=lambda: start_training(False))
            t1.pack(side="left", padx=4)
            t2.pack(side="left", padx=4)
            self._buttons += [t1, t2]
            self._btn_pause = ttk.Button(tb, text="Пауза", width=10, state="disabled",
                                         command=self._pause_training)
            self._btn_pause.pack(side="left", padx=4)
            ttk.Label(tr, textvariable=w_progress, foreground="#555").grid(
                row=12, column=0, columnspan=3, sticky="w", padx=4, pady=(2, 0))
            e_part.bind("<FocusOut>", lambda _e: update_part())
            update_part()

            # инфо
            inf = ttk.Frame(sub)
            inf.columnconfigure(1, weight=1)
            sub.add(inf, text="Информация")
            i_model = tk.StringVar(value=os.path.join("example", "part_0"))
            self._field(inf, 0, "Модель/часть (--model)", i_model, browse=lambda:
                        self._pick_model(i_model, "Выберите модель/часть (model.json)"))

            def check_info():
                path = i_model.get().strip()
                if not path or not is_model_dir(path):
                    return ["Модель/часть: выберите каталог с model.json."]
                return []

            self._button(inf, 1, 1, "Показать info", lambda: self._run_async(
                "info", cmd_info, check=check_info, model=i_model.get().strip(), strict=False))
    return App()


def _launch(role: str) -> int:
    """Открыть окно GUI для роли. Возвращает код выхода."""
    if not available():
        print("tkinter недоступен — поставьте Python с поддержкой Tk, либо используйте CLI "
              "(fractal-master / fractal-worker).", file=sys.stderr)
        return 2
    app = create_app(role)
    app.mainloop()
    return 0


def main(argv=None) -> int:
    """Точка входа ``fractal-gui``: ``--role master|worker|both`` (по умолчанию ``both``)."""
    ap = argparse.ArgumentParser(prog="fractal-gui",
                                 description="GUI для ролей мастер/воркер (tkinter)")
    ap.add_argument("--role", choices=["master", "worker", "both"], default="both")
    args = ap.parse_args(argv)
    return _launch(args.role)


def main_master(argv=None) -> int:
    """Точка входа ``fractal-gui-master`` (окно мастера)."""
    return _launch("master")


def main_worker(argv=None) -> int:
    """Точка входа ``fractal-gui-worker`` (окно воркера)."""
    return _launch("worker")


if __name__ == "__main__":
    raise SystemExit(main())

