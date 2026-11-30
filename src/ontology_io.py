# ==============================================================================
# ФАЙЛ: ontology_io.py
# НАЗНАЧЕНИЕ: Загрузка онтологий WordNet/RuWordNet: леммы, гиперонимы, глоссы, ili; sha256; single_parent.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — загрузка онтологий (WordNet EN, RuWordNet RU). Только stdlib.

Узлы = синсеты (концепты); рёбра = is-a (гипоним -> гипероним). Без nltk/networkx:
WordNet читаем из текстового ``data.noun``; RuWordNet — из SQLite (``sqlite3``).

Проверенные источники (HTTP 200, GitHub raw):
  * WordNet EN (nltk_data, ~10.8 МБ): .../nltk_data/gh-pages/packages/corpora/wordnet.zip
  * OMW-1.4 (~26.6 МБ):               .../nltk_data/gh-pages/packages/corpora/omw-1.4.zip
  * RuWordNet SQLite (~80 МБ):        github.com/avidale/python-ruwordnet (ruwordnet/static/*.db)

Замечания по модели:
  * Гиперним-граф WordNet — это **DAG** (возможны несколько гиперонимов). Для дерева
    (контракт I5) нужно выбрать одного родителя — см. ``single_parent`` (позже, при построении).
  * ``ili`` (RuWordNet) даёт пары EN↔RU для tie-члена лосса (языконезависимость).
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

__all__ = [
    "Ontology",
    "sha256_file",
    "download",
    "parse_wordnet_noun",
    "load_wordnet",
    "load_ruwordnet",
]


@dataclass
class Ontology:
    """Общий тип онтологии: узлы-синсеты + рёбра is-a (ребёнок -> гиперонимы)."""

    name: str
    node_ids: Tuple[str, ...]
    labels: Dict[str, Tuple[str, ...]]
    parents: Dict[str, Tuple[str, ...]]
    ili: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    glosses: Dict[str, str] = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)

    def index(self) -> Dict[str, int]:
        return {nid: i for i, nid in enumerate(self.node_ids)}

    def edges(self) -> Iterable[Tuple[str, str]]:
        """(child_id, parent_id) по всем is-a связям."""
        for child, ps in self.parents.items():
            for p in ps:
                yield child, p

    def roots(self) -> Tuple[str, ...]:
        return tuple(n for n in self.node_ids if not self.parents.get(n))

    def arities(self) -> Dict[str, int]:
        a: Dict[str, int] = {n: 0 for n in self.node_ids}
        for _, p in self.edges():
            if p in a:
                a[p] += 1
        return a

    def max_arity(self) -> int:
        """Максимальное ветвление (для выбора базы q, контракт Q1)."""
        return max(self.arities().values(), default=0)


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: str, expected_sha256: Optional[str] = None,
             overwrite: bool = False, timeout: int = 60) -> str:
    """Скачать ``url`` в ``dest`` (stdlib); при желании сверить sha256. Возвращает sha256."""
    if os.path.exists(dest) and not overwrite:
        actual = sha256_file(dest)
        if expected_sha256 and actual != expected_sha256:
            raise ValueError(f"sha256 не совпал для {dest}: {actual} != {expected_sha256}")
        return actual
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "padic-boundary"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as fh:
        while True:
            block = resp.read(1 << 20)
            if not block:
                break
            fh.write(block)
    actual = sha256_file(dest)
    if expected_sha256 and actual != expected_sha256:
        raise ValueError(f"sha256 не совпал для {dest}: {actual} != {expected_sha256}")
    return actual


def _finalize(name: str, labels: Dict[str, List[str]],
              parents: Dict[str, Iterable[str]],
              ili: Optional[Dict[str, Iterable[str]]] = None,
              glosses: Optional[Dict[str, str]] = None) -> Ontology:
    ids = set(labels) | {p for ps in parents.values() for p in ps} | set(ili or {})
    node_ids = tuple(sorted(ids))
    lab = {n: tuple(labels.get(n, ())) for n in node_ids}
    par = {n: tuple(dict.fromkeys(parents.get(n, ()))) for n in node_ids}
    il = {n: tuple(dict.fromkeys((ili or {}).get(n, ()))) for n in node_ids}
    gl = {n: str((glosses or {}).get(n, "")) for n in node_ids}
    return Ontology(name, node_ids, lab, par, il, gl)


def parse_wordnet_noun(text: str, name: str = "wordnet_noun") -> Ontology:
    """Разобрать текстовый ``data.noun`` (гиперним-указатели ``@``/``@i``).

    Строки-продолжения (начинающиеся с пробела) и строки без ``|`` пропускаются.
    """
    labels: Dict[str, List[str]] = {}
    parents: Dict[str, List[str]] = {}
    glosses: Dict[str, str] = {}
    for raw in text.splitlines():
        if not raw or raw[0].isspace() or "|" not in raw:
            continue
        head, gloss = raw.split("|", 1)
        tok = head.split()
        if len(tok) < 5:
            continue
        sid, ss_type = tok[0], tok[2]
        if ss_type != "n":                      # только существительные
            continue
        try:
            w_cnt = int(tok[3], 16)
        except ValueError:
            continue
        pos, words = 4, []
        for _ in range(w_cnt):
            if pos + 1 >= len(tok):
                break
            words.append(tok[pos].replace("_", " "))
            pos += 2
        labels[sid] = words
        glosses[sid] = gloss.strip()
        ps: List[str] = []
        try:
            p_cnt = int(tok[pos]); pos += 1
        except (IndexError, ValueError):
            p_cnt = 0
        for _ in range(p_cnt):
            if pos + 3 >= len(tok):
                break
            sym, tgt = tok[pos], tok[pos + 1]
            pos += 4
            if sym in ("@", "@i"):              # гипероним (в т.ч. instance)
                ps.append(tgt)
        parents[sid] = ps
    return _finalize(name, labels, parents, glosses=glosses)


def load_wordnet(path: str) -> Ontology:
    """Загрузить WordNet-существительные: ``path`` — файл ``data.noun`` или каталог."""
    fn = os.path.join(path, "data.noun") if os.path.isdir(path) else path
    with open(fn, "r", encoding="utf-8", errors="replace") as fh:
        return parse_wordnet_noun(fh.read())


def load_ruwordnet(db_path: str, pos_marker: str = None) -> Ontology:
    """Загрузить RuWordNet из SQLite (схема avidale/python-ruwordnet).

    ``hypernym_relation(hyponym_id -> hypernym_id)``; ``interlingual_index_relation``
    даёт пары RU↔EN (для tie-члена лосса).

    ``pos_marker`` — фильтр по части речи через суффикс id синсета: ``"N"`` (существительные),
    ``"V"`` (глаголы), ``"A"`` (прилагательные); ``None`` — все. Пример: ``-N`` = noun.
    """
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        all_ids = [r[0] for r in cur.execute("SELECT id FROM synset")]
        glosses: Dict[str, str] = {r[0]: (r[1] or "").strip()
                                   for r in cur.execute("SELECT id, definition FROM synset")}
        if pos_marker:
            keep = {sid for sid in all_ids if sid.endswith(f"-{pos_marker}")}
            labels: Dict[str, List[str]] = {sid: [] for sid in keep}
        else:
            keep = None
            labels = {sid: [] for sid in all_ids}
        for sid, lemma, sname in cur.execute("SELECT synset_id, lemma, name FROM sense"):
            if sid not in labels:
                continue
            word = (lemma or sname or "").strip().lower()
            if word:
                labels[sid].append(word)
        parents: Dict[str, List[str]] = {}
        for child, parent in cur.execute(
                "SELECT hyponym_id, hypernym_id FROM hypernym_relation"):
            if child in labels and (keep is None or parent in labels):
                parents.setdefault(child, []).append(parent)
        ili: Dict[str, List[str]] = {}
        for ru, wn in cur.execute(
                "SELECT ruwn_id, wn_id FROM interlingual_index_relation"):
            if ru in labels:
                ili.setdefault(ru, []).append(wn)
    finally:
        conn.close()
    return _finalize("ruwordnet", labels, parents, ili, glosses)


def single_parent(parents: Dict[str, Iterable[str]]) -> Dict[str, Optional[str]]:
    """Выбрать одного родителя на узел (DAG → лес), без циклов (union-find).

    Правило (**детерминированное соглашение**): дети обходятся в лексикографическом порядке,
    у каждого берётся **первый по алфавиту родитель, не замыкающий цикл** (проверка union-find).

    ВНИМАНИЕ: это именно соглашение, а не принцип — остальные гиперонимы (multi-parent рёбра
    DAG) **отбрасываются**. Цена редукции печатается DAG-скриптом:
    ``multi_parent_nodes`` и ``dropped-by-single_parent`` (% потерянных рёбер).

    Возвращает ``{child: parent | None}`` (``None`` = корень).
    """
    parent_of: Dict[str, Optional[str]] = {c: None for c in parents}
    comp: Dict[str, str] = {c: c for c in parents}

    def find(x: str) -> str:
        while comp[x] != x:
            comp[x] = comp[comp[x]]
            x = comp[x]
        return x

    for child in sorted(parents):
        for p in sorted(parents.get(child, ())):
            if p == child:
                continue
            a, b = find(child), find(p)
            if a != b:
                comp[a] = b
                parent_of[child] = p
                break
    return parent_of

