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

from typing import Dict, Iterable, Optional

from src.fractal_features import ConceptFeatures
from src.fractal_memory import FractalMemory
from src.multipos import load_ruwordnet_multipos, load_wordnet_multipos, node_type
from src.word_vectors import WordVectors

__all__ = ["VectorModel"]


class VectorModel:
    """Единый объект: слова → векторы → предложения → ассоциативная память."""

    def __init__(self, ontology, lexicon: Iterable[str],
                 ids: Optional[Iterable[str]] = None, mode: str = "onehot"):
        self.ontology = ontology
        self.wv = WordVectors(ontology, lexicon, ids=ids, mode=mode)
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
        ss = self.wv.senses(word)
        return node_type(self.ontology, ss[0]) if ss else None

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

    # ---- фабрики ----

    @classmethod
    def from_wordnet(cls, path: str, lexicon: Iterable[str],
                     ids: Optional[Iterable[str]] = None, mode: str = "onehot") -> "VectorModel":
        return cls(load_wordnet_multipos(path), lexicon, ids=ids, mode=mode)

    @classmethod
    def from_ruwordnet(cls, db_path: str, lexicon: Iterable[str],
                       ids: Optional[Iterable[str]] = None, mode: str = "onehot") -> "VectorModel":
        return cls(load_ruwordnet_multipos(db_path), lexicon, ids=ids, mode=mode)
