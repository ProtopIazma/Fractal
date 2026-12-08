# ==============================================================================
# ФАЙЛ: fractal_features.py
# НАЗНАЧЕНИЕ: Признаковый слой: вектор понятия = сумма векторов-признаков (DAG-конъюнкция).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — docs/SPEC_VECTORS.md.
# ==============================================================================
"""Признаки понятий: ``|понятие| = Σ |признак|`` — конъюнкция сохраняется (DAG, без single_parent).

Инвариант (принцип из ``docs/SPEC_VECTORS.md``): ``|родитель| + |дифференция| = |ребёнок|``,
например ``|person| + |male| = |male person|`` и ``|male person| + |child| = |boy|``.

Признаки извлекаются из **лемм и глоссов** синсета (общие признаки ⇒ общий генератор) и
**наследуются транзитивно по всем гиперонимам DAG**. Поэтому конъюнкция не теряется: у
``man`` два гиперонима (``male person`` и ``adult``) — в отличие от ``single_parent``, где
один из них отбрасывается лексикографическим тайбрейком.

Носитель — ``Z_q^D`` (``fractal_vector``): признаки кодируются независимыми генераторами
(по умолчанию one-hot), поэтому сложение/вычитание **точны и обратимы**.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, Iterable, List, Sequence, Set

from src.fractal_vector import FractalSpace, FractalVector
from src.padic_base import next_prime, require_prime
from src.semantic_vectors import tokens

__all__ = ["FeatureBasis", "ConceptFeatures", "own_features", "concept_feature_sets", "cap_features"]


def _own_features_lowered(texts: Iterable[str], lex: Set[str]) -> Set[str]:
    """Собственные признаки, когда лексикон УЖЕ в нижнем регистре (без пересборки множества)."""
    out: Set[str] = set()
    for text in texts:
        for tok in tokens(text):
            if tok in lex:
                out.add(tok)
    return out


def own_features(texts: Iterable[str], lexicon: Set[str]) -> Set[str]:
    """Собственные признаки: слова из ``lexicon``, встречающиеся в ``texts`` (леммы/глоссы)."""
    return _own_features_lowered(texts, {str(w).lower() for w in lexicon})


def cap_features(feature_sets: Dict[str, Iterable[str]], max_features: int):
    """Оставить ``max_features`` самых частых признаков (по document frequency).

    Снижает размерность ``dc`` (лексикон глоссов → сотни) — ключевое для масштаба памяти.
    Возвращает ``(урезанные_наборы, множество_оставленных_признаков)``.
    """
    counts: Dict[str, int] = {}
    for fs in feature_sets.values():
        for f in set(fs):
            counts[f] = counts.get(f, 0) + 1
    if max_features is None or len(counts) <= int(max_features):
        return feature_sets, set(counts)
    keep = {f for f, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:int(max_features)]}
    return {c: frozenset(set(fs) & keep) for c, fs in feature_sets.items()}, keep


def _prioritize(feats: Iterable[str], priority: Iterable[str]) -> List[str]:
    """Поставить признаки с приоритетными префиксами вперёд (порядок внутри групп сохранён).

    Так «грубые» признаки (тип ``type:*``) занимают МЛАДШИЕ разряды: любое кросс-типовое
    различие оказывается в ведущем блоке, а любое контентное — глубже (``SPEC_VECTORS`` §3).
    """
    pri = [str(p) for p in (priority or ())]
    feats = list(feats)
    if not pri:
        return feats
    head = [f for f in feats if any(f.startswith(p) for p in pri)]
    tail = [f for f in feats if not any(f.startswith(p) for p in pri)]
    return head + tail


def concept_feature_sets(ontology, concept_ids: Sequence[str], lexicon: Iterable[str],
                         inherit: bool = True) -> Dict[str, FrozenSet[str]]:
    """Множества признаков для ``concept_ids`` из онтологии (леммы + глоссы).

    ``inherit=True`` — признаки наследуются **транзитивно по всем гиперонимам** DAG:
    так сохраняется конъюнкция (у ``man`` признаки ``male``/``adult`` из обоих родителей).
    """
    lex = {str(w).lower() for w in lexicon}
    memo: Dict[str, Set[str]] = {}

    def own_of(cid: str) -> Set[str]:
        texts: List[str] = list(ontology.labels.get(cid, ()))
        gloss = ontology.glosses.get(cid, "")
        if gloss:
            texts.append(gloss)
        return _own_features_lowered(texts, lex)

    def feats(cid: str, stack: FrozenSet[str]) -> Set[str]:
        if cid in memo:
            return memo[cid]
        if cid in stack:
            raise ValueError(f"цикл в гиперонимах вокруг узла {cid}")
        acc = set(own_of(cid))
        if inherit:
            for p in ontology.parents.get(cid, ()):
                acc |= feats(p, stack | {cid})
        memo[cid] = acc
        return acc

    return {cid: frozenset(feats(cid, frozenset())) for cid in concept_ids}


class FeatureBasis:
    """Генераторы признаков в ``Z_q^D``; по умолчанию one-hot (точная суперпозиция)."""

    def __init__(self, features: Iterable[str], q: int = None, mode: str = "onehot",
                 priority: Iterable[str] = ("type:",)):
        feats = list(dict.fromkeys(str(f) for f in features))       # уникальные, порядок сохранён
        feats = _prioritize(feats, priority)                        # «грубые» (тип) — в младшие разряды
        if not feats:
            raise ValueError("нужен хотя бы один признак")
        if mode not in ("onehot", "hashed"):
            raise ValueError("mode должен быть 'onehot' или 'hashed'")
        self.features = feats
        self.index = {f: i for i, f in enumerate(feats)}
        self.mode = mode
        self.q = require_prime(q) if q is not None else next_prime(max(2, len(feats) + 1))
        self.space = FractalSpace(len(feats), self.q)

    def generator(self, name: str) -> FractalVector:
        i = self.index.get(str(name))
        if i is None:
            raise KeyError(f"неизвестный признак: {name}")
        if self.mode == "onehot":
            return self.space.onehot(i)
        return self.space.generator(str(name))

    def vector(self, names: Iterable[str]) -> FractalVector:
        """Сумма генераторов перечисленных признаков (суперпозиция в ``Z_q^D``)."""
        return self.space.sum(self.generator(n) for n in names)


class ConceptFeatures:
    """Векторы понятий: ``vector(concept)`` = сумма генераторов его признаков."""

    def __init__(self, feature_sets: Dict[str, Iterable[str]], q: int = None,
                 mode: str = "onehot"):
        self.feature_sets = {str(c): tuple(dict.fromkeys(str(f) for f in fs))
                             for c, fs in feature_sets.items()}
        ordered: List[str] = []
        seen: Set[str] = set()
        for fs in self.feature_sets.values():
            for f in fs:
                if f not in seen:
                    seen.add(f)
                    ordered.append(f)
        self.basis = FeatureBasis(ordered, q=q, mode=mode)

    def has(self, concept: str) -> bool:
        return str(concept) in self.feature_sets

    def features(self, concept: str) -> Tuple[str, ...]:
        return self.feature_sets[str(concept)]

    def feature_vector(self, name: str) -> FractalVector:
        """Вектор отдельного признака, напр. ``|мужской_пол|``."""
        return self.basis.vector([name])

    def vector(self, concept: str) -> FractalVector:
        """Вектор понятия: ``Σ |признак|``."""
        return self.basis.vector(self.feature_sets[str(concept)])
