# ==============================================================================
# ФАЙЛ: fetch_data.py
# НАЗНАЧЕНИЕ: Скачать WordNet (data.noun) + статистика.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — скачать онтологию и напечатать статистику (для sha256-пинов и выбора q).

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\fetch_data.py --data-dir data

Скачивает WordNet (nltk_data wordnet.zip), извлекает ``data.noun`` и печатает:
число синсетов/рёбер, распределение ветвления, ``max_arity`` (=> база q, контракт Q1),
число корней и глубину после выбора одного родителя (``single_parent``), а также sha256
архива и файла.
"""
from __future__ import annotations

import argparse
import collections
import os
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.ontology_io import load_wordnet, sha256_file, single_parent  # noqa: E402

WORDNET_URL = (
    "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/"
    "packages/corpora/wordnet.zip"
)


def download(url: str, dest: str, overwrite: bool = False, timeout: int = 180) -> str:
    if os.path.exists(dest) and not overwrite:
        return dest
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "padic-boundary"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as fh:
        while True:
            block = resp.read(1 << 20)
            if not block:
                break
            fh.write(block)
    return dest


def extract_data_noun(zip_path: str, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.endswith("data.noun")]
        if not members:
            raise RuntimeError(f"data.noun не найден в {zip_path}")
        zf.extract(members[0], out_dir)
        return os.path.join(out_dir, members[0])


def report(onto) -> None:
    arities = onto.arities()
    hist = collections.Counter(arities.values())
    edges = list(onto.edges())
    sp = single_parent(onto.parents)
    depth = {n: 0 for n in onto.node_ids}
    # глубина в лесу single_parent (итеративно)
    for n in sorted(onto.node_ids):
        chain, v, guard = [], n, 0
        while v is not None and v in depth and guard < len(onto.node_ids):
            chain.append(v)
            v = sp.get(v)
            guard += 1
        base = -1 if v is None or v not in depth else depth[v]
        for k, w in enumerate(reversed(chain)):
            depth[w] = base + 1 + k
    print(f"nodes          : {onto.n_nodes}")
    print(f"edges (is-a)   : {len(edges)}")
    print(f"max_arity      : {onto.max_arity()}  (=> q, контракт Q1)")
    print(f"arity hist     : {dict(sorted(hist.items()))}")
    print(f"roots (single) : {sum(1 for v in sp.values() if v is None)}")
    print(f"max depth      : {max(depth.values()) if depth else 0}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    zip_path = os.path.join(args.data_dir, "wordnet.zip")
    download(WORDNET_URL, zip_path, overwrite=args.overwrite)
    print(f"zip sha256     : {sha256_file(zip_path)}")

    data_noun = extract_data_noun(zip_path, args.data_dir)
    print(f"data.noun sha256: {sha256_file(data_noun)}")
    report(load_wordnet(os.path.dirname(data_noun)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
