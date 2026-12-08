# ==============================================================================
# ФАЙЛ: test_gui.py
# НАЗНАЧЕНИЕ: Тесты GUI (tkinter): сборка окна, перехват вывода, изоляция воркер-роли.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""GUI: окно строится для всех ролей; ``run_command`` перехватывает вывод и ошибки;
воркер-роль не импортирует онтологию."""

import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_run_command_captures_output_and_errors():
    """``run_command`` возвращает (rc, текст), ловит исключения вместо падения."""
    from src.gui import run_command

    def ok(args):
        print("hello", args.x)
        return 0

    rc, out = run_command(ok, x=5)
    assert rc == 0 and "hello 5" in out

    def boom(args):
        raise ValueError("bad-input")

    rc, out = run_command(boom, x=1)
    assert rc == 1 and "bad-input" in out


def test_gui_builds_all_roles():
    """Окно создаётся для master/worker/both (без запуска mainloop)."""
    pytest.importorskip("tkinter")
    from src import gui
    if not gui.available():
        pytest.skip("tkinter недоступен")
    for role in ("master", "worker", "both"):
        try:
            app = gui.create_app(role)
        except Exception as exc:                              # нет графического окружения
            pytest.skip(f"нет графического окружения: {exc}")
        try:
            app.update()
            assert app.winfo_exists()
        finally:
            app.destroy()


def test_input_validators():
    """Валидаторы ввода: только цифры / только числа; разбор значений с подстановкой по умолчанию."""
    from src.gui import only_float, only_int, parse_float, parse_int

    assert only_int("") and only_int("0") and only_int("1234")
    assert not only_int("12a") and not only_int("-1") and not only_int("3.5")
    assert only_float("") and only_float("0") and only_float("0.15") and only_float("1,5")
    assert not only_float("1..2") and not only_float("x") and not only_float("-1")

    assert parse_int("7") == 7 and parse_int("") is None and parse_int("x", 99) == 99
    assert parse_float("0,25") == pytest.approx(0.25)
    assert parse_float("bad", 0.5) == pytest.approx(0.5)


def test_model_helpers_read_metadata(tmp_path):
    """Связанные данные: язык/размер берутся из model.json выбранной модели."""
    import json as _json

    from src.gui import describe_model, is_model_dir, model_info

    model = tmp_path / "model_x"
    model.mkdir()
    (model / "model.json").write_text(_json.dumps({"lang": "ru", "q": 3, "dim": 4, "n_nodes": 7}),
                                      encoding="utf-8")
    assert is_model_dir(str(model))
    assert model_info(str(model))["lang"] == "ru"
    text = describe_model(str(model))
    assert "язык=ru" in text and "q=3" in text and "узлов=7" in text

    empty = tmp_path / "not_a_model"
    empty.mkdir()
    assert not is_model_dir(str(empty))
    assert model_info(str(empty)) == {}


def _walk(widget):
    """Все потомки виджета (для поиска полей по типам)."""
    yield widget
    for child in widget.winfo_children():
        yield from _walk(child)


def _make_app(role):
    """Создать окно роли или пропустить тест, если нет графического окружения.

    Tk иногда не поднимается с первой попытки (антивирус/синхронизация при массовом
    создании окон), поэтому делаем пару повторов прежде чем пропускать тест.
    """
    pytest.importorskip("tkinter")
    import time as _time

    from src import gui
    if not gui.available():
        pytest.skip("tkinter недоступен")
    last = None
    for _ in range(3):
        try:
            app = gui.create_app(role)
        except Exception as exc:                              # нет дисплея/Tk
            last = exc
            _time.sleep(0.2)
            continue
        app.update()
        return app
    pytest.skip(f"нет графического окружения: {last}")


def test_worker_gui_does_not_import_ontology():
    """Воркер-GUI не должен тянуть онтологию — проверяем в ОТДЕЛЬНОМ процессе (роль worker)."""
    code = (
        "import sys\n"
        "from src import gui\n"
        "try:\n"
        "    app = gui.create_app('worker')\n"
        "except Exception as exc:\n"
        "    print('SKIP', exc); raise SystemExit(0)\n"
        "app.update(); app.destroy()\n"
        "bad = [m for m in ('src.ontology_io', 'src.omw', 'src.wsd', 'src.cli') if m in sys.modules]\n"
        "print('BAD=' + ','.join(bad))\n"
    )
    env = dict(os.environ, PYTHONUTF8="1")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    if "SKIP" in r.stdout:
        pytest.skip("нет графического окружения")
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "BAD=" in r.stdout and r.stdout.split("BAD=")[1].strip() == ""


def test_tree_stats_and_limits_text():
    """Пределы разбиения берутся из модели: ветвление корня и max_parts."""
    from src.gui import split_limits_text, tree_stats

    stats = tree_stats(os.path.join(ROOT, "models", "model_en"))
    if not stats:                                              # нет demo-модели в этой сборке
        pytest.skip("нет models/model_en")
    assert stats["arity"] >= 2
    assert stats["max_parts"] >= stats["arity"]
    assert stats["n_nodes"] > 0
    text = split_limits_text(stats)
    assert "ветвление корня=" in text and "плоский разрез" in text and "предел k=" in text
    assert tree_stats(os.path.join(ROOT, "нет-такой-папки")) == {}


def test_build_preview_flags_missing_data(tmp_path):
    """Превью сборки показывает, найден ли файл данных, и ожидаемый размер."""
    from src.gui import build_preview_text

    wn = tmp_path / "wordnet"
    wn.mkdir()
    missing = build_preview_text("en", "animal", "500", str(wn), "")
    assert "не найден" in missing and "лимит 500" in missing and "animal" in missing

    (wn / "data.noun").write_text("", encoding="utf-8")
    found = build_preview_text("en", "animal", 500, str(wn), "")
    assert "√" in found and "WordNet" in found

    db = tmp_path / "ruwordnet.db"
    db.write_text("", encoding="utf-8")
    ru = build_preview_text("ru", "животное", 700, "", str(db))
    assert "RuWordNet" in ru and "√" in ru and "лимит 700" in ru


def _label_texts(app, widgets):
    """Собрать текущие значения всех строковых переменных окна (для проверки подписей)."""
    out = []
    for widget in widgets:
        try:
            name = str(widget.cget("textvariable"))
        except Exception:                                      # noqa: BLE001
            continue
        if not name:
            continue
        try:
            out.append(str(app.getvar(name)))
        except Exception:                                      # noqa: BLE001
            continue
    return out


def test_gui_split_limits_and_auto_hierarchical():
    """В окне видны пределы k; при k > ветвления галочка включается и блокируется."""
    from tkinter import ttk

    from src.gui import tree_stats

    if not tree_stats(os.path.join(ROOT, "models", "model_en")):
        pytest.skip("нет models/model_en")
    app = _make_app("master")
    try:
        widgets = list(_walk(app))
        texts = _label_texts(app, widgets)
        assert any("предел k=" in t for t in texts), "нет подсказки про предел k"

        entries = [w for w in widgets
                   if isinstance(w, ttk.Entry) and not isinstance(w, ttk.Combobox)]
        k_entry = next(e for e in entries
                       if str(app.getvar(str(e.cget("textvariable")))) == "3")
        k_var = str(k_entry.cget("textvariable"))
        hier = next(c for c in widgets
                    if isinstance(c, ttk.Checkbutton) and "--hierarchical" in str(c.cget("text")))

        app.setvar(k_var, "60")
        app.update()
        assert str(hier.cget("state")) == "disabled", "иерархичность не включилась автоматически"
        assert any("автоматически" in t for t in _label_texts(app, widgets))

        app.setvar(k_var, "3")
        app.update()
        assert str(hier.cget("state")) == "normal", "галочка не вернулась в ручной режим"
        assert any("плоский разрез" in t for t in _label_texts(app, widgets))
    finally:
        app.destroy()


def test_gui_build_preview_and_root_check(monkeypatch):
    """При «--build» показывается превью сборки, корень проверяется в фоне."""
    import time
    from tkinter import ttk

    from src import gui as gui_module

    monkeypatch.setattr(gui_module, "resolve_ontology_root",
                        lambda **kwargs: "корень: animal → 00015388 (stub)")
    app = _make_app("master")
    try:
        widgets = list(_walk(app))
        build = next(c for c in widgets
                     if isinstance(c, ttk.Checkbutton) and "--build" in str(c.cget("text")))
        build.invoke()
        for _ in range(60):                                    # даём фоновому потоку завершиться
            app.update()
            if any("stub" in t for t in _label_texts(app, widgets)):
                break
            time.sleep(0.02)
        texts = _label_texts(app, widgets)
        assert any("сборка:" in t for t in texts), "нет превью сборки"
        assert any("stub" in t for t in texts), "результат проверки корня не показан"
    finally:
        app.destroy()


def test_gui_worker_has_pause_and_progress():
    """В окне воркера есть «Пауза» (вне обучения недоступна), пауза ставит флаг остановки."""
    import threading
    from tkinter import ttk

    app = _make_app("worker")
    try:
        widgets = list(_walk(app))
        buttons = [w for w in widgets if isinstance(w, ttk.Button)]
        pause = next((b for b in buttons if "Пауза" in str(b.cget("text"))), None)
        assert pause is not None, "нет кнопки «Пауза»"
        assert str(pause.cget("state")) == "disabled", "«Пауза» должна быть недоступна вне обучения"

        app._train_stop = threading.Event()
        pause.configure(state="normal")
        app._pause_training()
        assert app._train_stop.is_set(), "пауза не выставила флаг остановки"
        assert str(pause.cget("state")) == "disabled", "после паузы кнопка должна блокироваться"
        text = app._log_widget.get("1.0", "end")
        assert "пауза" in text.lower()
    finally:
        app.destroy()


def test_gui_language_dropdown_and_numeric_validation():
    """Язык выбирается из списка (en/ru), в числовые поля буквы не вводятся."""
    from tkinter import ttk

    app = _make_app("both")
    try:
        widgets = list(_walk(app))
        combos = [w for w in widgets if isinstance(w, ttk.Combobox)]
        assert combos, "нет полей-списков (ожидался список языков)"
        assert any(list(c.cget("values")) == ["en", "ru"] for c in combos), "нет списка en/ru"
        assert all(str(c.cget("state")) in ("readonly", "disabled") for c in combos), \
            "язык должен выбираться только из списка (readonly или disabled)"

        entries = [w for w in widgets
                   if isinstance(w, ttk.Entry) and not isinstance(w, ttk.Combobox)]
        numeric = [e for e in entries if str(e.cget("validate")) == "key"]
        assert len(numeric) >= 8, f"мало полей с проверкой ввода: {len(numeric)}"

        checked = 0
        for entry in numeric:
            if str(entry.cget("state")) == "disabled":
                continue
            entry.delete(0, "end")
            entry.insert(0, "12")
            entry.insert("end", ".")                  # дробное поле примет, целое — нет
            if entry.get() == "12.":
                entry.insert("end", "x")              # буквы запрещены везде
                assert entry.get() == "12.", "дробное поле приняло букву"
            else:
                entry.insert("end", "abc")
                assert entry.get() == "12", "целое поле приняло буквы"
            checked += 1
            entry.delete(0, "end")
        assert checked >= 5, f"проверено мало числовых полей: {checked}"
    finally:
        app.destroy()


def test_gui_build_toggle_enables_ontology_fields(monkeypatch):
    """Связанные данные: без «--build» поля онтологии недоступны, с ним — доступны."""
    from tkinter import ttk

    from src import gui as gui_module

    # онтологию в этом тесте не грузим: подменяем тяжёлую проверку корня
    monkeypatch.setattr(gui_module, "resolve_ontology_root", lambda **kwargs: "корень: stub")
    app = _make_app("master")
    try:
        widgets = list(_walk(app))
        entries = [w for w in widgets
                   if isinstance(w, ttk.Entry) and not isinstance(w, ttk.Combobox)]
        build = next(c for c in widgets
                     if isinstance(c, ttk.Checkbutton) and "--build" in str(c.cget("text")))

        def enabled():
            return sum(1 for e in entries if str(e.cget("state")) != "disabled")

        before = enabled()
        build.invoke()
        app.update()
        with_build = enabled()
        build.invoke()
        app.update()
        after = enabled()
        assert with_build > before, "«--build» не разблокировал поля онтологии"
        assert after == before, "состояние полей не восстановилось после снятия «--build»"
    finally:
        app.destroy()


def test_gui_log_allows_copy():
    """Из панели «Результат/лог» копируется выделенный фрагмент."""
    app = _make_app("master")
    try:
        app._log("alpha beta gamma")
        app.update()
        assert str(app._log_widget.cget("state")) == "disabled"     # поле только для чтения
        app._log_widget.tag_add("sel", "1.0", "1.5")
        app._copy_log_selection()
        app.update()
        try:
            assert app.clipboard_get() == "alpha"
        except Exception:                                          # буфер занят другим процессом
            pytest.skip("буфер обмена недоступен")
        app._select_all_log()
        assert app._log_widget.get("sel.first", "sel.last").startswith("alpha beta")
    finally:
        app.destroy()


def test_gui_stops_on_invalid_input(monkeypatch):
    """Неверный путь не запускает команду: ошибка в логе, диалог показан, поток не создан."""
    from tkinter import messagebox, ttk

    app = _make_app("master")
    try:
        widgets = list(_walk(app))
        entries = [w for w in widgets
                   if isinstance(w, ttk.Entry) and not isinstance(w, ttk.Combobox)]
        src = None
        for entry in entries:
            try:
                value = str(app.getvar(str(entry.cget("textvariable"))))
            except Exception:                                      # noqa: BLE001
                continue
            if "models" in value:
                src = entry
                break
        assert src is not None, "не найдено поле «Модель-источник»"

        app.setvar(str(src.cget("textvariable")), "нет-такой-папки")
        shown = []
        monkeypatch.setattr(messagebox, "showerror", lambda *a, **k: shown.append(a))
        buttons = [w for w in widgets if isinstance(w, ttk.Button)]
        cut = next(b for b in buttons if "Нарезать" in str(b.cget("text")))
        cut.invoke()
        app.update()

        text = app._log_widget.get("1.0", "end")
        assert "ошибка ввода" in text and "Модель-источник" in text
        assert shown, "не показан диалог об ошибке ввода"
        assert app._busy is False, "команда всё-таки запустилась при неверном вводе"
    finally:
        app.destroy()


def test_gui_master_addressing_buttons():
    """В окне мастера есть вкладка адресации: кнопки «Адрес: геометрия» и «Адрес: вектор»."""
    from tkinter import ttk

    app = _make_app("master")
    try:
        texts = [str(b.cget("text")) for b in _walk(app) if isinstance(b, ttk.Button)]
        assert any("геометрия" in t for t in texts), "нет кнопки «Адрес: геометрия»"
        assert any("вектор" in t for t in texts), "нет кнопки «Адрес: вектор»"
    finally:
        app.destroy()


def test_gui_geom_address_runs():
    """Кнопка «Адрес: геометрия» показывает адрес узла (``node_address``) и под-адрес формы."""
    import time
    from tkinter import ttk

    from src.gui import is_model_dir

    if not is_model_dir(os.path.join(ROOT, "models", "model_en")):
        pytest.skip("нет models/model_en")
    app = _make_app("master")
    try:
        buttons = [w for w in _walk(app) if isinstance(w, ttk.Button)]
        geo = next(b for b in buttons if "геометрия" in str(b.cget("text")))
        geo.invoke()
        text = ""
        for _ in range(250):
            app.update()
            text = app._log_widget.get("1.0", "end")
            if "node_address" in text or "ошибка" in text.lower():
                break
            time.sleep(0.02)
        assert "node_address" in text, text[-400:]
    finally:
        app.destroy()
