# ==============================================================================
# ФАЙЛ: omw.py
# НАЗНАЧЕНИЕ: Многоязычные леммы OMW/RU-OMW → узлы EN-дерева (co-location EN↔RU).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""OMW-1.4 — многоязычные леммы (алиасы) для EN-синсетов: языконезависимость через онтологию.

OMW (Open Multilingual WordNet, пакет nltk_data ``omw-1.4``) даёт для каждого EN-синсета леммы
других языков. Привязывая их к узлам EN-дерева (по offset синсета), получаем **языконезависимую**
модель: слово любого поддержанного языка указывает на тот же узел, что и его EN-эквивалент.

Замечание: пакет ``omw-1.4`` из nltk_data **не содержит русского** (25 языков: ita/fra/nld/spa/
pol/…); RU-связь недоступна из этого источника (в сборке RuWordNet SQLite ``ili`` тоже пуст).
"""
from __future__ import annotations

import zipfile
from typing import Dict, List

__all__ = [
    "parse_omw_lemmas",
    "parse_tab_file",
    "attach_multilingual",
    "attach_from_tab",
]


def parse_tab_file(path: str, lang_code: str, pos: str = None) -> Dict[str, List[str]]:
    """``{synset_id ('00015388-n') -> [lemmas]}`` из файла ``wn-wikt-<code>.tab``.

    ``pos`` (``'n'``/``'v'``/``'a'``/``'r'``) фильтрует по части речи (суффикс синсета);
    ``None`` — все. Формат строки: ``<synset>\\t<code>:lemma\\t<word>``.
    """
    out: Dict[str, List[str]] = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if (len(parts) >= 3 and parts[1] == f"{lang_code}:lemma" and parts[2].strip()
                    and (pos is None or parts[0].endswith(f"-{pos}"))):
                out.setdefault(parts[0], []).append(parts[2].strip())
    return out


def attach_from_tab(labels: Dict[str, tuple], path: str, lang_code: str,
                    pos: str = None) -> int:
    """Дополнить ``labels`` леммами из ``.tab``-файла (по offset синсета); вернуть число узлов.

    Исходные (EN) леммы остаются первыми, новые дописываются — иначе сортировка перемешала бы
    языки и в ответе ``classify`` первой оказалась бы чужая лемма.
    """
    by_offset: Dict[str, List[str]] = {}
    for sid, lems in parse_tab_file(path, lang_code, pos).items():
        by_offset.setdefault(sid.rsplit("-", 1)[0], []).extend(lems)
    touched = 0
    for nid in list(labels):
        extra = by_offset.get(nid)
        if extra:
            cur = list(labels[nid])
            known = set(cur)
            added = [w for w in sorted(set(extra)) if w not in known]
            if added:
                labels[nid] = tuple(cur + added)
                touched += 1
    return touched


def parse_omw_lemmas(zip_path: str, lang_code: str) -> Dict[str, List[str]]:
    """``{synset_id ('00001740-n') -> [lemmas]}`` из ``omw-1.4/*/wn-data-<code>.tab``."""
    out: Dict[str, List[str]] = {}
    with zipfile.ZipFile(zip_path) as zf:
        tables = [n for n in zf.namelist() if n.endswith(f"wn-data-{lang_code}.tab")]
        for name in tables:
            for line in zf.read(name).decode("utf-8", "replace").splitlines():
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if (len(parts) >= 3 and parts[1] == f"{lang_code}:lemma"
                        and parts[2].strip()):
                    out.setdefault(parts[0], []).append(parts[2].strip())
    return out


def attach_multilingual(labels: Dict[str, tuple], zip_path: str,
                        lang_codes) -> int:
    """Добавить многоязычные леммы в ``labels`` (мутируемо); вернуть число затронутых узлов.

    ``labels`` — ``{en_synset_id ('00015388') -> tuple(lemmas)}`` (узлы EN-дерева).
    Леммы матчатся по offset синсета OMW (``'00015388-n'`` -> ``'00015388'``).
    """
    by_offset: Dict[str, List[str]] = {}
    for code in lang_codes:
        for sid, lems in parse_omw_lemmas(zip_path, code).items():
            off = sid.rsplit("-", 1)[0]
            by_offset.setdefault(off, []).extend(lems)
    touched = 0
    for nid in list(labels):
        extra = by_offset.get(nid)
        if extra:
            cur = list(labels[nid])
            known = set(cur)
            added = [w for w in sorted(set(extra)) if w not in known]
            if added:
                labels[nid] = tuple(cur + added)
                touched += 1
    return touched
