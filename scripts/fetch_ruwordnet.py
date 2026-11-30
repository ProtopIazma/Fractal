# ==============================================================================
# ФАЙЛ: fetch_ruwordnet.py
# НАЗНАЧЕНИЕ: Скачать RuWordNet SQLite.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Скачать RuWordNet SQLite (avidale/python-ruwordnet) в ``data/ruwordnet/ruwordnet.db``.

Печатает размер и sha256 (для пина). Файл большой (~80 МБ); повторный запуск использует кэш.

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\fetch_ruwordnet.py
"""
from __future__ import annotations

import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.ontology_io import sha256_file  # noqa: E402

URLS = [
    "https://raw.githubusercontent.com/avidale/python-ruwordnet/master/ruwordnet/static/ruwordnet.db",
    "https://github.com/avidale/python-ruwordnet/raw/master/ruwordnet/static/ruwordnet.db",
    "https://raw.githubusercontent.com/avidale/python-ruwordnet/main/ruwordnet/static/ruwordnet.db",
]


def main() -> int:
    dest = os.path.join(ROOT, "data", "ruwordnet", "ruwordnet.db")
    if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
        print(f"cached: {dest}  size={os.path.getsize(dest)}")
        print(f"sha256: {sha256_file(dest)}")
        return 0
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for url in URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "padic-boundary"})
            with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as fh:
                while True:
                    block = resp.read(1 << 20)
                    if not block:
                        break
                    fh.write(block)
            if os.path.getsize(dest) > 1_000_000:
                print(f"downloaded: {url}")
                break
        except Exception as exc:                                   # noqa: BLE001
            print(f"fail: {url} :: {exc}")
    if not os.path.exists(dest):
        print("ERROR: не удалось скачать")
        return 1
    print(f"size  : {os.path.getsize(dest)}")
    print(f"sha256: {sha256_file(dest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
