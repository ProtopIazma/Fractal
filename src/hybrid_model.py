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

import json
import os
from typing import Dict, List, Optional

from src.fsutil import sha256_file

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

    def place(self, word: str, type: Optional[str] = None, level: Optional[int] = None,
              filter: bool = False) -> List[dict]:
        """Разместить слово в геометрии с учётом **типа** (``type`` как грубый отбор).

        Тип берётся из ``type`` или из алгебры (``algebra.type(word)``). Кандидаты геометрии
        аннотируются ``types`` (типы их лемм по алгебре) и ``type_match``. По умолчанию —
        **boosting**: совпавшие типом идут первыми (стабильно), остальные следом. При
        ``filter=True`` несовпавшие отбрасываются (если есть хотя бы одно совпадение).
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
        if t is not None and filter and any(c["type_match"] for c in out):
            return [c for c in out if c["type_match"]]
        if t is not None:                                    # boosting: совпавшие — вперёд (stable)
            out.sort(key=lambda c: not c["type_match"])
        return out

    # ---- адресация (синонимы/омонимы) ----

    def address(self, word: str) -> dict:
        """Совмещённая адресация слова: вектор (под-адрес формы + чтения ``слово#k``) + геометрия.

        Векторный слой: ``AddressedVectors`` (под-адрес ``form:<лемма>`` + нумерованные чтения);
        геометрия: ``GeometricAddressing`` (адрес узла + под-адрес формы). См. ``src/addressing.py``.
        """
        from src.addressing import AddressedVectors, GeometricAddressing, form_subaddress
        out: dict = {"word": word}
        if self.algebra.has(word):
            av = AddressedVectors(self.algebra.wv)
            out["form_subaddress"] = form_subaddress(word)
            out["readings"] = [{"ordinal": r["ordinal"], "form": r["form"],
                                "sense_id": r["sense_id"], "n_features": r["n_features"]}
                               for r in av.readings(word)]
        else:
            out["readings"] = []
        try:
            ga = GeometricAddressing.from_model(self.geometry)
            out["geometry"] = ga.readings(word)
        except Exception:                                    # геометрия без адресов — не критично
            out["geometry"] = []
        return out

    # ---- сводка ----

    def explain(self, word: str, level: Optional[int] = None) -> dict:
        """Совмещённое описание слова: геометрия (узлы) + алгебра (тип/носитель) + адресация."""
        rec = {"word": word, "in_algebra": self.algebra.has(word),
               "type": self.type(word), "geometry": self.classify(word, level),
               "address": self.address(word)}
        if self.algebra.has(word):
            rec["support"] = len(self.vector(word).support())
        return rec

    def info(self) -> dict:
        return {"geometry": self.geometry.info(), "algebra": self.algebra.info()}

    # ---- сохранение / загрузка (геометрия + алгебра одним пакетом) ----

    def save(self, path: str) -> str:
        """Сохранить связку: геометрия (`BerkovichModel`, npz+json) + алгебра (`VectorModel`).

        Возвращает sha256 манифеста (`hybrid.json`), в котором — sha256 обеих частей.
        """
        os.makedirs(path, exist_ok=True)
        gsha = self.geometry.save(os.path.join(path, "geometry"))
        asha = self.algebra.save(os.path.join(path, "algebra.json"))
        man = os.path.join(path, "hybrid.json")
        with open(man, "w", encoding="utf-8") as fh:
            json.dump({"schema": 1, "geometry_sha256": gsha, "algebra_sha256": asha},
                      fh, ensure_ascii=False)
        return sha256_file(man)

    @classmethod
    def load(cls, path: str) -> "HybridModel":
        """Загрузить связку (обратная к ``save``)."""
        from src.berkovich_model import BerkovichModel
        from src.vector_model import VectorModel
        geo = BerkovichModel.load(os.path.join(path, "geometry"))
        alg = VectorModel.load(os.path.join(path, "algebra.json"))
        return cls(geo, alg)
