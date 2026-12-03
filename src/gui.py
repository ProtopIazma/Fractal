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
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import threading

__all__ = ["available", "create_app", "run_command", "main", "main_master", "main_worker"]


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
    from src.cli import cmd_classify, cmd_merge, cmd_place, cmd_split
    return cmd_split, cmd_merge, cmd_classify, cmd_place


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
            self._log_widget = None
            nb = ttk.Notebook(self)
            nb.pack(fill="both", expand=True, padx=6, pady=6)
            if role in ("master", "both"):
                self._build_master(nb)
            if role in ("worker", "both"):
                self._build_worker(nb)
            self._build_log()

        # ---------------- общие элементы ----------------
        def _entry(self, parent, row, label, var, width=54):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=3)
            e = ttk.Entry(parent, textvariable=var, width=width)
            e.grid(row=row, column=1, sticky="we", padx=4, pady=3)
            return e

        def _button(self, parent, row, col, text, command, span=1):
            b = ttk.Button(parent, text=text, command=command)
            b.grid(row=row, column=col, columnspan=span, sticky="we", padx=4, pady=6)
            self._buttons.append(b)
            return b

        def _log(self, text):
            if self._log_widget is None:
                return
            self._log_widget.configure(state="normal")
            self._log_widget.insert("end", text if text.endswith("\n") else text + "\n")
            self._log_widget.see("end")
            self._log_widget.configure(state="disabled")

        def _build_log(self):
            frame = ttk.LabelFrame(self, text="Результат / лог")
            frame.pack(fill="both", expand=True, padx=6, pady=(0, 6))
            self._log_widget = scrolledtext.ScrolledText(frame, height=12, wrap="word")
            self._log_widget.pack(fill="both", expand=True, padx=4, pady=4)
            self._log_widget.configure(state="disabled")
            bar = ttk.Frame(frame)
            bar.pack(fill="x")
            ttk.Button(bar, text="Очистить лог",
                       command=self._clear_log).pack(side="right", padx=4, pady=2)

        def _clear_log(self):
            self._log_widget.configure(state="normal")
            self._log_widget.delete("1.0", "end")
            self._log_widget.configure(state="disabled")

        def _set_busy(self, busy):
            state = "disabled" if busy else "normal"
            for b in self._buttons:
                b.configure(state=state)

        def _run_async(self, title, func, **kwargs):
            """Запустить команду в фоне (окно не «зависает») и вывести результат в лог."""
            if self._busy:
                self._log("[занято] дождитесь завершения текущей операции")
                return
            self._busy = True
            self._set_busy(True)
            self._log(f"\n=== {title} ===")

            def work():
                rc, out = run_command(func, **kwargs)
                self.after(0, lambda: self._done(rc, out.rstrip()))

            threading.Thread(target=work, daemon=True).start()

        def _done(self, rc, text):
            self._log(text or "(пустой вывод)")
            self._log(f"[{'OK' if rc == 0 else 'код ' + str(rc)}]")
            self._busy = False
            self._set_busy(False)
        # ---------------- вкладка МАСТЕР ----------------
        def _build_master(self, nb):
            cmd_split, cmd_merge, cmd_classify, cmd_place = _master_commands()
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
            self._entry(sp, 0, "Модель-источник (--source)", v_src)
            self._entry(sp, 1, "Куда сохранить части (--out)", v_out)
            self._entry(sp, 2, "Число частей k", v_k)
            ttk.Checkbutton(sp, text="Собрать из онтологии (--build)",
                            variable=v_build).grid(row=3, column=0, sticky="w", padx=4, pady=2)
            ttk.Checkbutton(sp, text="Иерархически (--hierarchical)",
                            variable=v_hier).grid(row=3, column=1, sticky="w", padx=4, pady=2)
            self._entry(sp, 4, "Язык онтологии (en/ru)", v_lang)
            self._entry(sp, 5, "Корень (--root)", v_root)
            self._entry(sp, 6, "Лимит узлов (--limit)", v_limit)
            self._entry(sp, 7, "data-dir (WordNet)", v_data)
            self._entry(sp, 8, "db (RuWordNet)", v_db)
            self._button(sp, 9, 1, "Нарезать данные", lambda: self._run_async(
                "split", cmd_split, build=bool(v_build.get()),
                source=(v_src.get().strip() or None), data_dir=v_data.get(), db=v_db.get(),
                ru_pos="N", lang=v_lang.get(), root=v_root.get(),
                limit=int(v_limit.get() or 1000), k=int(v_k.get() or 1),
                hierarchical=bool(v_hier.get()), out=v_out.get(), seed=0, strict=False))

            # 2) merge
            mg = ttk.Frame(sub)
            mg.columnconfigure(1, weight=1)
            sub.add(mg, text="2. Слить (merge)")
            m_parts = tk.StringVar(value="work")
            m_out = tk.StringVar(value=os.path.join("work", "merged"))
            m_allow = tk.BooleanVar(value=False)
            self._entry(mg, 0, "Каталог частей (--parts-dir)", m_parts)
            self._entry(mg, 1, "Результат (--out)", m_out)
            ttk.Checkbutton(mg, text="Разрешить несовпадение версий кода",
                            variable=m_allow).grid(row=2, column=0, sticky="w", padx=4, pady=2)
            self._button(mg, 3, 1, "Слить части", lambda: self._run_async(
                "merge", cmd_merge, parts_dir=m_parts.get(), out=m_out.get(),
                allow_code_mismatch=bool(m_allow.get()), strict=False))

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
            self._entry(wd, 0, "Модель (--model)", w_model)
            self._entry(wd, 1, "Слово", w_word)
            self._entry(wd, 2, "Уровень (--level, пусто = все)", w_level)
            self._entry(wd, 3, "Контекст (для WSD)", w_ctx)
            self._entry(wd, 4, "k ближайших (для place)", w_k)
            ttk.Checkbutton(wd, text="WSD (Lesk)",
                            variable=w_wsd).grid(row=5, column=0, sticky="w", padx=4, pady=2)
            ttk.Checkbutton(wd, text="Без индукции (place)",
                            variable=w_noind).grid(row=5, column=1, sticky="w", padx=4, pady=2)

            def _level():
                s = w_level.get().strip()
                return int(s) if s else None

            bar = ttk.Frame(wd)
            bar.grid(row=6, column=0, columnspan=2, sticky="we")
            b1 = ttk.Button(bar, text="Классифицировать", command=lambda: self._run_async(
                "classify", cmd_classify, model=w_model.get(), word=w_word.get(),
                level=_level(), context=(w_ctx.get().strip() or None),
                wsd=bool(w_wsd.get()), strict=False))
            b2 = ttk.Button(bar, text="Разместить (place)", command=lambda: self._run_async(
                "place", cmd_place, model=w_model.get(), word=w_word.get(), level=_level(),
                k=int(w_k.get() or 1), no_inductive=bool(w_noind.get()),
                context=(w_ctx.get().strip() or None), wsd=bool(w_wsd.get()), strict=False))
            b1.pack(side="left", padx=4)
            b2.pack(side="left", padx=4)
            self._buttons += [b1, b2]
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
            self._entry(tr, 0, "Каталог части (--part)", w_part)
            self._entry(tr, 1, "Каталог частей (--parts-dir, для train-all)", w_parts)
            self._entry(tr, 2, "Эпохи (--epochs)", w_ep)
            self._entry(tr, 3, "route-weight", w_rw)
            self._entry(tr, 4, "Валидация (--val-frac, 0 = выкл)", w_val)
            self._entry(tr, 5, "Ранняя остановка (--patience, 0 = выкл)", w_pat)
            self._entry(tr, 6, "Seed", w_seed)
            self._entry(tr, 7, "Манифест (--manifest-dir, пусто = рядом с частью)", w_man)
            ttk.Checkbutton(tr, text="Без чекпойнта",
                            variable=w_nock).grid(row=8, column=0, sticky="w", padx=4, pady=2)
            ttk.Checkbutton(tr, text="Без отчёта (train_report.txt)",
                            variable=w_norep).grid(row=8, column=1, sticky="w", padx=4, pady=2)
            ttk.Checkbutton(tr, text="fail-fast (train-all)",
                            variable=w_fast).grid(row=9, column=0, sticky="w", padx=4, pady=2)

            def _train_kw():
                return dict(epochs=int(w_ep.get() or 20), route_weight=float(w_rw.get() or 0.5),
                            seed=int(w_seed.get() or 0), val_frac=float(w_val.get() or 0.0),
                            patience=int(w_pat.get() or 0), no_checkpoint=bool(w_nock.get()),
                            no_report=bool(w_norep.get()), strict=False,
                            manifest_dir=(w_man.get().strip() or None), allow_tampered=False)

            tb = ttk.Frame(tr)
            tb.grid(row=10, column=0, columnspan=2, sticky="we")
            t1 = ttk.Button(tb, text="Обучить часть", command=lambda: self._run_async(
                "train-part", cmd_train_part, part=w_part.get(), **_train_kw()))
            t2 = ttk.Button(tb, text="Обучить все части", command=lambda: self._run_async(
                "train-all", cmd_train_all, parts_dir=w_parts.get(),
                fail_fast=bool(w_fast.get()), **_train_kw()))
            t1.pack(side="left", padx=4)
            t2.pack(side="left", padx=4)
            self._buttons += [t1, t2]

            # инфо
            inf = ttk.Frame(sub)
            inf.columnconfigure(1, weight=1)
            sub.add(inf, text="Информация")
            i_model = tk.StringVar(value=os.path.join("example", "part_0"))
            self._entry(inf, 0, "Модель/часть (--model)", i_model)
            self._button(inf, 1, 1, "Показать info", lambda: self._run_async(
                "info", cmd_info, model=i_model.get(), strict=False))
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

