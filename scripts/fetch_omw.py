# ==============================================================================
# ФАЙЛ: fetch_omw.py
# НАЗНАЧЕНИЕ: Скачать OMW-1.4 и показать структуру.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Скачать OMW-1.4 (nltk_data) → data/omw-1.4.zip и показать структуру (файлы для русского)."""
from __future__ import annotations

import os
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = ("https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/"
       "packages/corpora/omw-1.4.zip")


def main() -> int:
    dest = os.path.join(ROOT, "data", "omw-1.4.zip")
    if not os.path.exists(dest) or os.path.getsize(dest) < 1_000_000:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        req = urllib.request.Request(URL, headers={"User-Agent": "padic-boundary"})
        with urllib.request.urlopen(req, timeout=600) as resp, open(dest, "wb") as fh:
            while True:
                b = resp.read(1 << 20)
                if not b:
                    break
                fh.write(b)
    print("size:", os.path.getsize(dest))
    with zipfile.ZipFile(dest) as zf:
        names = zf.namelist()
        langs = sorted({n.split("/")[1] for n in names if n.count("/") >= 2})
        print("lang codes:", langs)
        print("has russian:", any(l in ("rus", "ru", "russian") for l in langs))
        ita = "omw-1.4/ita/wn-data-ita.tab"
        if ita in names:
            print(f"--- {ita} (первые 6) ---")
            for line in zf.read(ita).decode("utf-8", "replace").splitlines()[:6]:
                print("   ", line)
        # поиск файла с русскими леммами
        cand = [n for n in names if n.lower().endswith((".tab", ".txt", ".tsv"))
                and ("rus" in n.lower() or "ru" in n.lower().split("/")[-1].lower())]
        print("candidates:", cand[:10])
        if cand:
            data = zf.read(cand[0]).decode("utf-8", "replace").splitlines()
            print(f"--- {cand[0]} (первые 5) ---")
            for line in data[:5]:
                print("   ", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
