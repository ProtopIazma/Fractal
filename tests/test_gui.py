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
