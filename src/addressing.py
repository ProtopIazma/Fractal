# ==============================================================================
# ФАЙЛ: addressing.py
# НАЗНАЧЕНИЕ: Адресация слов: под-адрес формы (синонимы) + номер смысла (омонимы).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — docs/SPEC_VECTORS.md, README.md §3.
# ==============================================================================
"""Адресация слов: под-адрес формы (синонимы) + порядковый номер смысла (омонимы).

Мотивация. В базовом слое (``src/word_vectors.py``) леммы одного синсета **склеиваются** (один
вектор, ``d_p = 0``), а слово-омоним представляется **суперпозицией** всех своих смыслов. Здесь —
надстройка, которая:

* **Синонимы** (леммы одного синсета) получают **под-адрес формы** — отдельный МЛАДШИЙ разряд
  ``form:<лемма>``. Адрес значения (старшие разряды) у них общий ⇒ синонимы остаются **близкими**
  (``d_p`` мало), но **различимы** (а не слиты в одну точку).
* **Омоним** (лемма в нескольких синсетах) **нумеруется**: чтения ``слово#1``, ``слово#2``, …;
  каждому чтению даётся **адрес соответствующего смысла** (+ под-адрес формы).

Носитель — тот же ``Z_q^D``: адрес слова = вектор; старшие разряды — признаки смысла, младший —
под-адрес формы. Так смысловые расстояния (значение) не меняются, а различие форм появляется лишь
в МЛАДШЕМ разряде (``d_p`` для синонимов = ``q^(-(D-1))`` — минимально положительное). В геометрии
Берковича это соответствует добавлению одного уровня вглубь (точка типа III под узлом синсета).

Слой **opt-in**: базовое поведение ``WordVectors`` не меняется (замороженные результаты валидны).
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Tuple

from src.fractal_features import FeatureBasis

__all__ = ["AddressedVectors", "form_subaddress", "subaddress_digits",
           "GeometricAddressing"]


def form_subaddress(lemma) -> str:
    """Имя генератора **под-адреса формы** слова: ``form:<лемма>`` (младший разряд адреса)."""
    return "form:" + str(lemma).strip().lower()


def subaddress_digits(lemma, q: int, digits: int = 3) -> Tuple[int, ...]:
    """Числовой под-адрес формы: ``digits`` цифр в базе ``q`` из ``sha256(леммы)`` (детерминировано).

    Даёт «цифровое» представление под-адреса (для отчётов/внешнего использования); векторный слой
    различает формы одним разрядом-генератором ``form:<лемма>`` (см. ``AddressedVectors``).
    """
    h = hashlib.sha256(str(lemma).strip().lower().encode("utf-8")).digest()
    return tuple(int(b) % int(q) for b in h[:int(digits)])


class AddressedVectors:
    """Слой адресации над ``WordVectors``: под-адрес формы (синонимы) + номер смысла (омонимы)."""

    def __init__(self, wv):
        self.wv = wv
        self._meaning = list(wv.concepts.basis.features)          # старшие разряды (смысл)
        self._lemmas = sorted(wv.concepts.feature_sets)           # поверхностные формы
        self._form = {w: form_subaddress(w) for w in self._lemmas}
        # под-адреса форм — В КОНЦЕ базиса (младшие разряды); смысловые разряды сохраняют порядок
        self.basis = FeatureBasis(self._meaning + [self._form[w] for w in self._lemmas])

    # ---- доступ ----

    def has(self, word: str) -> bool:
        w = str(word).strip().lower()
        return (w.split("#", 1)[0] in self._form)

    def vector(self, word: str):
        """Вектор-адрес слова: старшие разряды — значение, младший — под-адрес формы.

        Для ``слово#k`` — адрес k-го смысла (порядковый номер) с под-адресом формы.
        """
        w = str(word).strip().lower()
        if "#" in w:
            return self.vector_of_reading(w)
        if w not in self._form:
            raise KeyError(f"нет слова {word!r}")
        feats = [str(f) for f in self.wv.concepts.features(w)] + [self._form[w]]
        return self.basis.vector(feats)

    def readings(self, word: str) -> List[Dict]:
        """Чтения слова (омоним): ``[{ordinal, sense_id, form, vector, n_features}, ...]``."""
        w = str(word).strip().lower()
        out: List[Dict] = []
        for k, sid in enumerate(self.wv.senses(w), 1):
            feats = list(self.wv.sense_features(sid))
            out.append({"ordinal": k, "sense_id": sid, "form": f"{w}#{k}",
                        "n_features": len(feats),
                        "vector": self.basis.vector(feats + [self._form[w]])})
        return out

    def vector_of_reading(self, numbered: str):
        """Вектор нумерованного чтения ``слово#k`` (адрес k-го смысла + под-адрес формы)."""
        w, _, k = str(numbered).strip().lower().partition("#")
        try:
            k = int(k)
        except ValueError:
            raise KeyError(f"неверное чтение {numbered!r}")
        rs = self.readings(w)
        if not 1 <= k <= len(rs):
            raise KeyError(f"нет чтения {numbered!r}")
        return rs[k - 1]["vector"]

    def address(self, word: str) -> Tuple[str, ...]:
        """Старшие разряды адреса (генераторы СМЫСЛА, без под-адреса формы)."""
        w = str(word).strip().lower()
        if "#" in w:
            w0, _, k = w.partition("#")
            rs = self.readings(w0)
            return tuple(self.wv.sense_features(rs[int(k) - 1]["sense_id"]))
        return tuple(self.wv.concepts.features(w))

    def distance(self, a: str, b: str) -> float:
        """Ультраметрика чтения между адресами ``a`` и ``b`` (напр. ``\"cat\"`` vs ``\"feline\"``)."""
        return self.vector(a).distance(self.vector(b))


# ------------------------------------------------------------------------------
# Геометрическая адресация: адрес = путь на p-адическом дереве + под-адрес формы.
# ------------------------------------------------------------------------------

def _norm(lemma) -> str:
    return str(lemma).strip().lower().replace("_", " ")


def _base_digits(n: int, q: int) -> Tuple[int, ...]:
    """Цифры ``n`` в базе ``q`` (старшая первой); ``0 -> (0,)``."""
    n, q = int(n), int(q)
    if n <= 0:
        return (0,)
    ds: List[int] = []
    while n:
        n, r = divmod(n, q)
        ds.append(r)
    return tuple(reversed(ds))


class GeometricAddressing:
    """Адресация на p-адическом дереве (``PadicTree``): под-адрес формы + номер смысла.

    * адрес узла = ``tree.address(i)`` (путь индексов детей от корня);
    * **под-адрес формы** синонима = цифры (в базе ``q``) его позиции среди лемм синсета —
      приписываются к адресу узла ⇒ синонимы делят адрес значения и различаются МЛАДШИМИ разрядами;
    * **омоним** нумеруется: чтения ``слово#k`` ⇒ адрес k-го смысла (+ под-адрес формы).
    """

    def __init__(self, tree):
        self.tree = tree
        self._idx = tree.index()

    @classmethod
    def from_model(cls, model) -> "GeometricAddressing":
        """Адресация поверх обученной модели (``model.tree`` — ``PadicTree``)."""
        return cls(model.tree)

    def node_address(self, node_id: str) -> Tuple[int, ...]:
        return self.tree.address(self._idx[str(node_id)])

    def form_digits(self, lemma, lemmas) -> Tuple[int, ...]:
        """Под-адрес формы: цифры позиции леммы среди лемм синсета (в базе ``q``)."""
        w = _norm(lemma)
        lems = [_norm(l) for l in lemmas]
        i = lems.index(w) if w in lems else 0
        return _base_digits(i, self.tree.q)

    def address_of(self, node_id: str, lemma) -> Tuple[int, ...]:
        """Полный адрес формы: адрес узла (значение) ++ под-адрес формы."""
        return self.node_address(node_id) + self.form_digits(lemma, self.tree.labels.get(str(node_id), ()))

    def readings(self, word: str) -> List[Dict]:
        """Чтения слова: для каждого синсета (по порядку узлов) — ``{ordinal, node, address}``."""
        w = _norm(word)
        out: List[Dict] = []
        for node_id in self.tree.ids:
            lems = self.tree.labels.get(node_id, ())
            if any(_norm(l) == w for l in lems):
                na = self.node_address(node_id)
                fd = self.form_digits(w, lems)
                out.append({"ordinal": len(out) + 1, "node": node_id,
                            "node_address": na, "form_digits": fd, "address": na + fd})
        return out

    def dp(self, addr_a, addr_b) -> float:
        """Ультраметрика между адресами-кортежами: ``q ** (-lca_depth)``; 0 при совпадении."""
        a, b = tuple(addr_a), tuple(addr_b)
        k = 0
        while k < len(a) and k < len(b) and a[k] == b[k]:
            k += 1
        if k == len(a) == len(b):
            return 0.0
        return float(self.tree.q ** (-k))
