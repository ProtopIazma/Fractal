# ==============================================================================
# ФАЙЛ: test_make_supply.py
# НАЗНАЧЕНИЕ: Тесты генератора поставок и публикации Worker/ (--publish) без сети.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Поставки: сборка Master/Worker, совпадение code_version, публикация в локальный git-репозиторий."""

import importlib.util
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _supply_mod():
    path = os.path.join(ROOT, "_build", "make_supply.py")
    spec = importlib.util.spec_from_file_location("make_supply", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git_available() -> bool:
    return shutil.which("git") is not None


def test_build_supply_code_version_matches():
    """Обе поставки содержат один и тот же код => code_version совпадает."""
    mod = _supply_mod()
    cv_master = mod.build_supply("master", None, "(no wheel)")
    cv_worker = mod.build_supply("worker", None, "(no wheel)")
    assert cv_master == cv_worker                    # иначе merge откажет
    # поставки содержат описание/инструкцию/лаунчеры
    for role, launcher in (("Master", "run_master.bat"), ("Worker", "run_worker.bat")):
        d = os.path.join(ROOT, role)
        assert os.path.isfile(os.path.join(d, "README.md"))
        assert os.path.isfile(os.path.join(d, "INSTALL.md"))
        assert os.path.isfile(os.path.join(d, "ROLE.txt"))
        assert os.path.isfile(os.path.join(d, launcher))


def test_align_tables_makes_columns_equal_width():
    """Выравнивание таблиц: позиции всех `|` одинаковы во всех строках блока."""
    mod = _supply_mod()
    src = ("| a | bbbb |\n"
           "|---|---|\n"
           "| cccc | d |\n")
    out = mod._align_tables(src)
    lines = out.splitlines()
    assert len(lines) == 3
    positions = {tuple(i for i, ch in enumerate(line) if ch == "|") for line in lines}
    assert len(positions) == 1, out                      # все разделители друг над другом
    assert lines[1].startswith("| ---")                  # разделитель сохранился

    # ширина ячеек столбца одинаковая (одинаковая длина до второго «|»)
    first = [line.index("|", 1) for line in lines]
    assert len(set(first)) == 1

    # код в ``` не трогаем
    code = "```\n| a | b |\n```\n"
    assert mod._align_tables(code) == code


def test_supply_code_version_matches_runtime():
    """`code_version` поставок совпадает с рантайм-версией (та, что пишется в манифест/проверяет `merge`).

    Ловит рассинхрон списка ядровых файлов в `_build/make_supply.py` и `src/berkovich_model.py`.
    """
    from src.berkovich_model import code_version

    mod = _supply_mod()
    assert mod._code_version(os.path.join(ROOT, "src")) == code_version()


@pytest.mark.skipif(not _git_available(), reason="git недоступен")
def test_publish_worker_to_local_bare_repo(tmp_path):
    """--publish выгружает ТОЛЬКО содержимое Worker/ в указанный репозиторий (без сети)."""
    bare = str(tmp_path / "worker_pub.git")
    subprocess.run(["git", "init", "--bare", "-b", "main", bare], check=True,
                   capture_output=True, text=True)
    # работаем с КОПИЕЙ поставки (без .git), чтобы не трогать боевой Worker/
    supply = str(tmp_path / "Worker")
    shutil.copytree(os.path.join(ROOT, "Worker"), supply,
                    ignore=shutil.ignore_patterns(".git"))
    assert not os.path.isdir(os.path.join(supply, ".git"))    # копия чистая

    mod = _supply_mod()
    rc = mod.publish_worker(bare, branch="main", message="test supply", supply=supply)
    assert rc == 0
    # ветку берём из HEAD (при пустом remote HEAD может отличаться)
    ref = subprocess.run(["git", "--git-dir", bare, "symbolic-ref", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip() or "main"
    tree = subprocess.run(["git", "--git-dir", bare, "ls-tree", "-r", "--name-only", ref],
                          capture_output=True, text=True).stdout.split()
    if not tree:                                   # fallback: посмотрим HEAD
        tree = subprocess.run(["git", "--git-dir", bare, "ls-tree", "-r", "--name-only", "HEAD"],
                              capture_output=True, text=True).stdout.split()
    assert "README.md" in tree and "src/parallel.py" in tree and "ROLE.txt" in tree
    # ничего лишнего (мастер/данные/тесты/скрипты) не утекло
    leaked = [f for f in tree if f.startswith(("data/", "Master/", "tests/", "scripts/"))]
    assert leaked == []
