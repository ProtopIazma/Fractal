# ==============================================================================
# ФАЙЛ: multipos.py
# НАЗНАЧЕНИЕ: Мульти-POS онтология с ТИПОВЫМ КОРНЕМ (Фаза 3): entity/action/property/manner.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — docs/SPEC_VECTORS.md.
# ==============================================================================
"""Мульти-POS онтология с **типовым корнем** (Фаза 3).

Узлы = синсеты всех частей речи; НАД ними — типовые узлы (``entity``/``action``/
``property``/``manner``) под общим корнем ``__root__``::

    __root__
      ├─ entity    ← корни существительных (WordNet ``n`` / RuWordNet ``N``)
      ├─ action    ← корни глаголов (``v`` / ``V``)
      ├─ property  ← корни прилагательных (``a`` / ``A``)
      └─ manner    ← корни наречий (``r``)

Тип понятия = **грубейшее различение** (первый разряд адреса): ультраметрика ``d_p``
разделяет типы на радиусе ``q^0`` — см. ``type_features`` и ``docs/SPEC_VECTORS.md`` §3.

EN-ids **пространствуются по POS** (``n:00001740``): offset'ы WordNet совпадают между
файлами (noun ``00001740`` = entity, verb ``00001740`` = breathe, adj ``00001740`` = able).

Геометрия строится ``padic_object.build_padic_tree`` (редукция ``single_parent``).
"""
from __future__ import annotations

import os
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple

from src.ontology_io import Ontology, load_ruwordnet
from src.tree_ops import single_parent

__all__ = [
    "ROOT",
    "EN_TYPE",
    "RU_TYPE",
    "parse_wordnet",
    "load_wordnet_multipos",
    "load_ruwordnet_multipos",
    "build_typed_ontology",
    "node_type",
    "type_features",
]

ROOT = "__root__"
EN_TYPE = {"n": "entity", "v": "action", "a": "property", "s": "property", "r": "manner"}
RU_TYPE = {"N": "entity", "V": "action", "A": "property"}


def _type_node(t: str) -> str:
    return f"__type_{t}__"


def parse_wordnet(text: str, pos: str) -> Tuple[Dict[str, List[str]],
                                                Dict[str, List[str]], Dict[str, str]]:
    """Разобрать файл WordNet (``data.noun``/``verb``/``adj``/``adv``) для POS ``pos``.

    Иерархия — по ``@``/``@i`` (гипероним) и ``&`` (similar-to; структура прилагательных).
    Возвращает ``(labels, parents, glosses)`` с ИСХОДНЫМИ id.
    """
    labels: Dict[str, List[str]] = {}
    parents: Dict[str, List[str]] = {}
    glosses: Dict[str, str] = {}
    for raw in text.splitlines():
        if not raw or raw[0].isspace() or "|" not in raw:
            continue
        head, gloss = raw.split("|", 1)
        tok = head.split()
        if len(tok) < 5 or tok[2] not in (("a", "s") if pos == "a" else {pos}):
            continue
        sid = tok[0]
        try:
            w_cnt = int(tok[3], 16)
        except ValueError:
            continue
        p, words = 4, []
        for _ in range(w_cnt):
            if p + 1 >= len(tok):
                break
            words.append(tok[p].replace("_", " "))
            p += 2
        labels[sid] = words
        glosses[sid] = gloss.strip()
        ps: List[str] = []
        try:
            p_cnt = int(tok[p]); p += 1
        except (IndexError, ValueError):
            p_cnt = 0
        for _ in range(p_cnt):
            if p + 3 >= len(tok):
                break
            sym, tgt = tok[p], tok[p + 1]
            p += 4
            if sym in ("@", "@i", "&"):
                ps.append(tgt)
        parents[sid] = ps
    return labels, parents, glosses


def _namespace(labels, parents, glosses, prefix: str):
    """Пространство имён id по POS: ``sid -> f"{prefix}:{sid}"``."""
    lab = {f"{prefix}:{k}": v for k, v in labels.items()}
    par = {f"{prefix}:{k}": tuple(f"{prefix}:{p}" for p in v) for k, v in parents.items()}
    gl = {f"{prefix}:{k}": v for k, v in glosses.items()}
    return lab, par, gl


def build_typed_ontology(parts: Iterable[Tuple[Dict, Dict, Dict, str]],
                         name: str = "multipos") -> Ontology:
    """Собрать единую онтологию: ``__root__ -> __type_T__ -> корни синсетов``.

    ``parts`` — итерируемое ``(labels, parents, glosses, type_name)`` (id уже уникальны).
    """
    labels: Dict[str, Tuple[str, ...]] = {}
    parents: Dict[str, Tuple[str, ...]] = {}
    glosses: Dict[str, str] = {}
    types: Dict[str, str] = {}
    parts = list(parts)
    for p in parts:
        for k, v in p[0].items():
            labels[k] = tuple(v)
            glosses[k] = p[2].get(k, "")
        for k, v in p[1].items():
            parents[k] = tuple(v)
        for k in p[0]:
            types[k] = p[3]
    # редукция DAG->лес (single_parent): убирает циклы (у прилагательных `&` даёт циклы)
    # и гарантирует каждому узлу путь к типовому корню
    known = set(types)
    raw = {sid: [p for p in parents.get(sid, ()) if p in known] for sid in types}
    sp = single_parent(raw)
    for sid, t in types.items():
        p = sp.get(sid)
        parents[sid] = (p,) if p else (_type_node(t),)
    for t in sorted(set(types.values())):
        parents[_type_node(t)] = (ROOT,)
        labels[_type_node(t)] = (t,)
        glosses[_type_node(t)] = ""
    parents[ROOT] = ()
    labels[ROOT] = (ROOT,)
    glosses[ROOT] = ""
    return Ontology(name, tuple(sorted(parents)), labels, parents, glosses=glosses)


def load_wordnet_multipos(path: str, pos_list: Iterable[str] = ("n", "v", "a", "r")) -> Ontology:
    """Загрузить доступные ``data.{noun,verb,adj,adv}`` как одну типизированную онтологию."""
    d = path if os.path.isdir(path) else os.path.dirname(path)
    fname = {"n": "data.noun", "v": "data.verb", "a": "data.adj", "r": "data.adv"}
    parts = []
    for pos in pos_list:
        fp = os.path.join(d, fname[pos])
        if not os.path.exists(fp):
            continue
        with open(fp, "r", encoding="utf-8", errors="replace") as fh:
            lab, par, gl = parse_wordnet(fh.read(), pos)
        lab, par, gl = _namespace(lab, par, gl, pos)
        parts.append((lab, par, gl, EN_TYPE[pos]))
    if not parts:
        raise FileNotFoundError(f"не найдено ни одного data.* в {d}")
    return build_typed_ontology(parts, name="wordnet_multipos")


def load_ruwordnet_multipos(db_path: str) -> Ontology:
    """Загрузить RuWordNet (N/V/A) как одну типизированную онтологию (id уже уникальны)."""
    parts = []
    for marker, t in RU_TYPE.items():
        o = load_ruwordnet(db_path, pos_marker=marker)
        parts.append((dict(o.labels), dict(o.parents), dict(o.glosses), t))
    return build_typed_ontology(parts, name="ruwordnet_multipos")


def node_type(ontology: Ontology, node_id: str) -> Optional[str]:
    """Тип понятия (``entity``/``action``/…): подъём по родителям до узла ``__type_T__``."""
    seen, stack = set(), [node_id, *ontology.parents.get(node_id, ())]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        if n.startswith("__type_") and n.endswith("__"):
            return n[len("__type_"):-2]
        stack.extend(ontology.parents.get(n, ()))
    return None


def type_features(ontology: Ontology) -> Dict[str, FrozenSet[str]]:
    """Признак-тип для каждого синсета: ``{id: frozenset({"type:entity"})}`` (первый разряд)."""
    out: Dict[str, FrozenSet[str]] = {}
    for nid in ontology.node_ids:
        if nid == ROOT or nid.startswith("__type_"):
            continue
        t = node_type(ontology, nid)
        out[nid] = frozenset({f"type:{t}"}) if t else frozenset()
    return out

