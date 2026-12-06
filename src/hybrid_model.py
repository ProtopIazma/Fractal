# ==============================================================================
# ФАЙЛ: hybrid_model.py
# НАЗНАЧЕНИЕ: Адаптер: геометрия (BerkovichModel) + алгебра (VectorModel) в одном доступе.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — docs/SPEC_VECTORS.md.
# ==============================================================================
"""Гибридный доступ: **геометрия** (``BerkovichModel``: слово → место на дереве) +
**алгебра** (``VectorModel``: слово → вектор, предложения, память ``G``) в одном объекте.

Модуль НЕ трогает ``code_version``-файлы (``berkovich_model`` и т.п.) — это тонкий адаптер
поверх двух существующих слоёв. Для слова, которое есть в обоих, ``explain`` возвращает и
геометрию (узлы/категорию), и алгебру (тип/носитель вектора); ``sentence``/``remember``/
``recall`` делегируются алгебре.
"""
from __future__ import annotations

from typing import Dict, List, Optional
__all__ = ["HybridModel"]


class HybridModel:
    """Интеграция ``BerkovichModel`` (геометрия) и ``VectorModel`` (алгебра)."""

    def __init__(self, geometry, algebra):
        self.geometry = geometry                 # BerkovichModel
        self.algebra = algebra                   # VectorModel

    # ---- геометрия ----

    @property
    def tree(self):
        return self.geometry.tree

    def classify(self, word: str, level: Optional[int] = None, **kw) -> List[dict]:
        return self.geometry.classify(word, level, **kw)

    def place(self, word: str, **kw) -> List[dict]:
        return self.geometry.place(word, **kw)

    # ---- алгебра ----

    def has(self, word: str) -> bool:
        return self.algebra.has(word)

    def type(self, word: str) -> Optional[str]:
        return self.algebra.type(word)

    def vector(self, word: str):
        return self.algebra.word_vector(word) if self.algebra.has(word) else None

    def sentence(self, slots: Dict[str, str]):
        return self.algebra.sentence(slots)

    def remember(self, slots: Dict[str, str], label: Optional[str] = None) -> int:
        return self.algebra.remember(slots, label)

    def recall(self, slots: Dict[str, str], k: int = 1):
        return self.algebra.recall(slots, k)

    def place(self, word: str, type: Optional[str] = None, level: Optional[int] = None) -> List[dict]:
        """Разместить слово в геометрии с **фильтром по типу** (``type`` как грубый отбор).

        Тип берётся из ``type`` или из алгебры (``algebra.type(word)``). Кандидаты геометрии
        аннотируются ``types`` (типы их лемм по алгебре) и ``type_match``; если тип задан и есть
        совпадения — возвращаются только совпавшие, иначе все (с пометкой).
        """
        t = type if type is not None else (self.algebra.type(word) if self.algebra.has(word) else None)
        cands = self.geometry.place(word, level=level)
        out = []
        for c in cands:
            rec = dict(c)
            types = {self.algebra.type(l) for l in rec.get("lemmas", []) if self.algebra.has(l)}
            rec["types"] = sorted(x for x in types if x)
            rec["type_match"] = (t is None) or (t in rec["types"])
            out.append(rec)
        if t is not None and any(c["type_match"] for c in out):
            return [c for c in out if c["type_match"]]
        return out

    # ---- сводка ----

    def explain(self, word: str, level: Optional[int] = None) -> dict:
        """Совмещённое описание слова: геометрия (узлы) + алгебра (тип/носитель)."""
        rec = {"word": word, "in_algebra": self.algebra.has(word),
               "type": self.type(word), "geometry": self.classify(word, level)}
        if self.algebra.has(word):
            rec["support"] = len(self.vector(word).support())
        return rec

    def info(self) -> dict:
        return {"geometry": self.geometry.info(), "algebra": self.algebra.info()}
