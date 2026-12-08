# ==============================================================================
# ФАЙЛ: vector_model.py
# НАЗНАЧЕНИЕ: Единый фасад векторного слоя: слова -> векторы -> предложения -> память (G).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — docs/SPEC_VECTORS.md.
# ==============================================================================
"""Фасад ``VectorModel``: один объект над всем векторным слоем (ключ — СЛОВО).

  * ``WordVectors``  — слово -> ``FractalVector`` (лемма -> синсет(ы) -> признаки+тип);
  * ``PhraseLayout`` — предложение из слов (роли = блоки);
  * ``FractalMemory``— память фраз над ``GlobalVector`` (запись/чтение).

Не трогает ``code_version``-файлы (``berkovich_model`` и т.п.) — это отдельный слой;
интеграция с ``BerkovichModel`` возможна через адаптер поверх этого фасада.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Iterable, Optional

from src.fractal_features import ConceptFeatures
from src.fractal_memory import FractalMemory
from src.fsutil import sha256_file
from src.multipos import load_ruwordnet_multipos, load_wordnet_multipos, node_type
from src.word_vectors import WordVectors

__all__ = ["VectorModel"]


class VectorModel:
    """Единый объект: слова → векторы → предложения → ассоциативная память."""

    def __init__(self, ontology, lexicon: Iterable[str],
                 ids: Optional[Iterable[str]] = None, mode: str = "onehot",
                 max_features: int = None):
        self.ontology = ontology
        self.wv = WordVectors(ontology, lexicon, ids=ids, mode=mode, max_features=max_features)
        self.layout = self.wv.layout()
        self.memory = FractalMemory(self.layout)

    # ---- доступ ----

    @property
    def concepts(self) -> ConceptFeatures:
        return self.wv.concepts

    @property
    def g(self):
        return self.memory.gv

    def has(self, word: str) -> bool:
        return self.wv.has(word)

    def type(self, word: str) -> Optional[str]:
        ts = self.wv.types(word)
        return ts[0] if ts else None

    def types(self, word: str) -> list:
        return self.wv.types(word)

    def senses(self, word: str, type: Optional[str] = None) -> list:
        return self.wv.senses_of_type(word, type) if type else self.wv.senses(word)

    def word_vector(self, word: str, type: Optional[str] = None):
        return self.wv.vector(word, type)

    def sentence(self, slots: Dict[str, str]):
        """Предложение из слов (роли-блоки) -> ``FractalVector``."""
        return self.layout.encode(slots)

    def sentence_from_tokens(self, tokens, adj_pos: str = "pre") -> "FractalVector":
        """Предложение из ПРОИЗВОЛЬНОЙ последовательности слов (роли — по частям речи)."""
        from src.role_parser import assign_roles
        return self.sentence(assign_roles(list(tokens), self.wv, adj_pos=adj_pos))

    def remember(self, slots: Dict[str, str], label: Optional[str] = None) -> int:
        return self.memory.remember(slots, label)

    def recall(self, slots: Dict[str, str], k: int = 1):
        return self.memory.recall(slots, k)

    def info(self) -> dict:
        return {"words": len(self.wv.words), "q": int(self.layout.q),
                "phrases": len(self.memory), "n_forms": len(self.g.defs),
                "mode": self.wv.mode}

    # ---- сохранение / загрузка (переносимость) ----

    def save(self, path: str) -> str:
        """Сохранить самодостаточно: признаки слов + типы + записи памяти (JSON, sha256)."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        cs = self.wv.concepts
        data = {"schema": 1, "q": self.layout.q, "mode": cs.basis.mode,
                "roles": list(self.layout.roles), "flags": list(self.layout.flags),
                "feature_sets": {w: list(fs) for w, fs in cs.feature_sets.items()},
                "word_types": {w: self.type(w) for w in cs.feature_sets},
                "slots": self.memory._slots, "labels": self.memory._labels,
                "groups": self.memory._groups,
                "senses": {w: list(s) for w, s in self.wv._senses.items()},
                "sense_features": {s: sorted(fs) for s, fs in self.wv._id_feats.items()}}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)
        return sha256_file(path)

    @classmethod
    def load(cls, path: str) -> "VectorModel":
        """Загрузить ``VectorModel`` (обратная к ``save``; без онтологии/данных)."""
        from src.phrase_vector import PhraseLayout
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        wv = WordVectors.from_features(d["feature_sets"], mode=d["mode"],
                                       word_types=d.get("word_types"),
                                       senses=d.get("senses"),
                                       sense_features=d.get("sense_features"))
        vm = cls.__new__(cls)
        vm.ontology = None
        vm.wv = wv
        vm.layout = PhraseLayout(wv.concepts, roles=tuple(d["roles"]), flags=tuple(d["flags"]))
        vm.memory = FractalMemory(vm.layout)
        for s, l, g in zip(d["slots"], d["labels"], d["groups"]):
            vm.memory.remember(s, l, g)
        return vm

    # ---- фабрики ----

    @classmethod
    def from_wordnet(cls, path: str, lexicon: Iterable[str],
                     ids: Optional[Iterable[str]] = None, mode: str = "onehot") -> "VectorModel":
        return cls(load_wordnet_multipos(path), lexicon, ids=ids, mode=mode)

    @classmethod
    def from_features(cls, wv: "WordVectors") -> "VectorModel":
        """Собрать ``VectorModel`` поверх готового ``WordVectors`` (без онтологии).

        Нужно для двуязычной модели ``unilan`` (``src/unilan.py``): слова обоих языков в одном
        общем базисе генераторов.
        """
        vm = cls.__new__(cls)
        vm.ontology = None
        vm.wv = wv
        vm.layout = wv.layout()
        vm.memory = FractalMemory(vm.layout)
        return vm

    def attach_multilingual(self, omw_zip: Optional[str] = None, ru_tab: Optional[str] = None,
                            langs=("ita", "fra", "nld", "pol")) -> int:
        """Привязать OMW/RU-OMW леммы к узлам дерева (co-location) и обновить словарь слов.

        Учитывает namespaced id (``n:00015388`` → offset ``00015388``). После вызова
        ``word_vector("кошка")`` совпадает с ``word_vector("cat")`` (тот же узел).
        """
        from src.omw import parse_omw_lemmas, parse_tab_file
        if self.ontology is None:
            return 0
        by_offset: dict = {}
        if omw_zip and os.path.exists(omw_zip):
            for code in langs:
                for sid, lems in parse_omw_lemmas(omw_zip, code).items():
                    by_offset.setdefault(sid.rsplit("-", 1)[0], []).extend(lems)
        if ru_tab and os.path.exists(ru_tab):
            for sid, lems in parse_tab_file(ru_tab, "rus", pos="n").items():
                by_offset.setdefault(sid.rsplit("-", 1)[0], []).extend(lems)
        touched = 0
        for nid in list(self.ontology.labels):
            off = nid.rsplit(":", 1)[-1]                       # "n:00015388" -> "00015388"
            extra = by_offset.get(off)
            if not extra:
                continue
            cur = list(self.ontology.labels[nid])
            known = set(cur)
            added = [w for w in sorted(set(extra)) if w not in known]
            if added:
                self.ontology.labels[nid] = tuple(cur + added)
                touched += 1
        self.wv.refresh()
        return touched

    @classmethod
    def from_ruwordnet(cls, db_path: str, lexicon: Iterable[str],
                       ids: Optional[Iterable[str]] = None, mode: str = "onehot") -> "VectorModel":
        return cls(load_ruwordnet_multipos(db_path), lexicon, ids=ids, mode=mode)
