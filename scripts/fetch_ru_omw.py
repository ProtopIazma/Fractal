# ==============================================================================
# ФАЙЛ: fetch_ru_omw.py
# НАЗНАЧЕНИЕ: Скачать RU-OMW (wn-wikt-rus.tab).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Скачать RU-OMW (Russian Wiktionary OMW) → ``data/omw-ru.tab`` (формат ``<synset>\trus:lemma\t<слово>``)."""
from __future__ import annotations

import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.ontology_io import sha256_file  # noqa: E402

URL = "https://raw.githubusercontent.com/omwn/omw-data/main/wns/wikt/wn-wikt-rus.tab"


def main() -> int:
    dest = os.path.join(ROOT, "data", "omw-ru.tab")
    if not os.path.exists(dest) or os.path.getsize(dest) < 100_000:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        req = urllib.request.Request(URL, headers={"User-Agent": "padic-boundary"})
        with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as fh:
            while True:
                b = resp.read(1 << 20)
                if not b:
                    break
                fh.write(b)
    lines = open(dest, encoding="utf-8", errors="replace").read().splitlines()
    noun = [ln for ln in lines if "\trus:lemma\t" in ln and ln.split("\t")[0].endswith("-n")]
    print("size:", os.path.getsize(dest))
    print("sha256:", sha256_file(dest))
    print("lines:", len(lines), " noun-lemmas:", len(noun))
    for ln in noun[:4]:
        print("   ", ln)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
