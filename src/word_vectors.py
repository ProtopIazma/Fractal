# ==============================================================================
# ФАЙЛ: word_vectors.py
# НАЗНАЧЕНИЕ: Мост «слова -> векторы»: лемма -> синсет(ы) -> признаки+тип -> FractalVector.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — docs/SPEC_VECTORS.md.
# ==============================================================================
"""Слова -> векторы: лемма -> синсет(ы) -> признаки + тип -> ``FractalVector``.

Строится из **типизированной** онтологии (``multipos``) и лексикона признаков:
  * признаки понятия — ``fractal_features.concept_feature_sets`` (глоссы + леммы, наследование DAG);
  * тип понятия — ``multipos.type_features`` (``type:entity``/``action``/…);
  * леммы синсета -> поверхностные формы: у слова признаки = объединение признаков его синсетов
    (полисемия — суперпозиция смыслов).

Результат — ``ConceptFeatures``, ключ которого — **слово** (лемма), поэтому ``PhraseLayout``
и ``FractalMemory`` работают с естественными словами (``wv.vector("cat")``).
"""
from __future__ import annotations

from typing import Iterable, List, Optional

from src.fractal_features import ConceptFeatures, cap_features, concept_feature_sets
from src.multipos import (ROOT, load_ruwordnet_multipos, load_wordnet_multipos,
                          node_type as _node_type, type_features)

__all__ = ["WordVectors"]


class WordVectors:
    """Векторы слов из типизированной онтологии + лексикона признаков."""

    def __init__(self, ontology, lexicon: Iterable[str],
                 ids: Optional[Iterable[str]] = None, mode: str = "onehot",
                 max_features: int = None):
        self.ontology = ontology
        self.lexicon = {str(w).lower() for w in lexicon}
        self.mode = mode
        if ids is None:
            ids = [n for n in ontology.node_ids if not n.startswith("__")]
        self._ids = list(ids)
        feat_id = concept_feature_sets(ontology, self._ids, self.lexicon)
        type_f = type_features(ontology)
        lemma_feats: dict = {}
        self._senses: dict = {}
        self._id_feats: dict = {}
        for sid in self._ids:
            feats = set(feat_id.get(sid, frozenset())) | set(type_f.get(sid, frozenset()))
            self._id_feats[sid] = feats
            for lem in ontology.labels.get(sid, ()):
                w = str(lem).strip().lower()
                if not w:
                    continue
                lemma_feats.setdefault(w, set()).update(feats)
                self._senses.setdefault(w, []).append(sid)
        self.concepts = ConceptFeatures(lemma_feats, mode=mode)
        if max_features:
            lemma_feats, keep = cap_features(lemma_feats, int(max_features))
            self._id_feats = {s: (set(fs) & keep) for s, fs in self._id_feats.items()}
            self.concepts = ConceptFeatures(lemma_feats, mode=mode)

    # ---- доступ ----

    @property
    def words(self):
        return tuple(self.concepts.feature_sets)

    def has(self, word: str) -> bool:
        return self.concepts.has(str(word).strip().lower())

    def senses(self, word: str) -> List[str]:
        return list(self._senses.get(str(word).strip().lower(), []))

    def senses_of_type(self, word: str, type_name: str) -> List[str]:
        """Синсеты слова заданного ТИПА (``type`` как грубый фильтр полисемии)."""
        w = str(word).strip().lower()
        return [s for s in self._senses.get(w, [])
                if _node_type(self.ontology, s) == type_name]

    def sense_features(self, sense_id: str):
        """Признаки СИНСЕТА (для адресации смыслов омонима; см. ``src/addressing.py``)."""
        return tuple(sorted(self._id_feats.get(str(sense_id), ())))

    def types(self, word: str) -> List[str]:
        """Множество типов смыслов слова (``entity``/``action``/…)."""
        w = str(word).strip().lower()
        if getattr(self, "ontology", None) is None:              # восстановлено из файла
            t = getattr(self, "_word_types", {}).get(w)
            return [t] if t else []
        return sorted({_node_type(self.ontology, s) for s in self._senses.get(w, [])
                       if _node_type(self.ontology, s)})

    def vector(self, word: str, type: str = None):
        """Вектор слова; при ``type`` — только смыслы этого типа (грубый фильтр)."""
        w = str(word).strip().lower()
        if type is None:
            return self.concepts.vector(w)
        ids = self.senses_of_type(w, type)
        if not ids:
            raise KeyError(f"{word!r} не имеет смысла типа {type!r}")
        feats: set = set()
        for s in ids:
            feats |= self._id_feats.get(s, set())
        return self.concepts.basis.vector(feats)

    def layout(self, roles=None, flags=None):
        """``PhraseLayout`` поверх этих слов (без импорта наружу — ленивый импорт)."""
        from src.phrase_vector import _DEFAULT_FLAGS, _DEFAULT_ROLES, PhraseLayout
        return PhraseLayout(self.concepts, roles=roles or _DEFAULT_ROLES,
                            flags=flags or _DEFAULT_FLAGS)

    # ---- фабрики ----

    def refresh(self) -> "WordVectors":
        """Перечитать леммы из онтологии (после ``attach_multilingual``) → новые алиасы.

        Признаки узлов (``_id_feats``) не меняются, поэтому размерность/порядок базиса те же:
        алиас получает тот же вектор, что и узел (co-location).
        """
        if self.ontology is None:
            return self
        lemma_feats: dict = {}
        self._senses = {}
        for sid in self._ids:
            feats = self._id_feats.get(sid, set())
            for lem in self.ontology.labels.get(sid, ()):
                w = str(lem).strip().lower()
                if not w:
                    continue
                lemma_feats.setdefault(w, set()).update(feats)
                self._senses.setdefault(w, []).append(sid)
        self.concepts = ConceptFeatures(lemma_feats, mode=self.mode)
        return self

    @classmethod
    def from_features(cls, feature_sets, mode: str = "onehot", word_types=None,
                      senses=None, sense_features=None) -> "WordVectors":
        """Собрать БЕЗ онтологии (для ``load``): признаки слов (+опц. типы и смыслы).

        Если переданы ``senses`` (``{слово: [sense_id, ...]}``) и ``sense_features``
        (``{sense_id: [признак, ...]}``) — работают ``senses``/``sense_features`` (нужно для адресации
        омонимов; см. ``src/addressing.py``). Иначе доступны только ``vector``/``types``.
        """
        obj = cls.__new__(cls)
        obj.ontology = None
        obj.lexicon = set()
        obj.mode = mode
        obj._ids = []
        obj._senses = {str(k).strip().lower(): [str(s) for s in v]
                       for k, v in (senses or {}).items()}
        obj._id_feats = {str(s): set(fs) for s, fs in (sense_features or {}).items()}
        obj._word_types = {str(k).strip().lower(): v for k, v in (word_types or {}).items()}
        obj.concepts = ConceptFeatures(feature_sets, mode=mode)
        return obj

    @classmethod
    def from_wordnet(cls, path: str, lexicon: Iterable[str],
                     ids: Optional[Iterable[str]] = None, mode: str = "onehot") -> "WordVectors":
        return cls(load_wordnet_multipos(path), lexicon, ids=ids, mode=mode)

    @classmethod
    def from_ruwordnet(cls, db_path: str, lexicon: Iterable[str],
                       ids: Optional[Iterable[str]] = None, mode: str = "onehot") -> "WordVectors":
        return cls(load_ruwordnet_multipos(db_path), lexicon, ids=ids, mode=mode)
