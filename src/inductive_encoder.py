# ==============================================================================
# ФАЙЛ: inductive_encoder.py
# НАЗНАЧЕНИЕ: Индуктивный энкодер word→(θ,ℓ): символьные n-граммы + глосса.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Индуктивный энкодер «слово → позиция на линии Берковича» (numpy, без транздуктивности).

``BerkovichEncoder`` — транздуктивен: позиция ``θ``/``ℓ`` есть параметр каждого узла, поэтому
НОВОГО слова он не разместит. Этот модуль учит функцию ``word -> (θ, ℓ)`` на **символьных
n-граммах** слова, дистиллируя позиции лемм онтологии (адрес узла + его глубина). После
обучения даёт позицию для ЛЮБОГО слова, включая отсутствующее в онтологии.

Честное ограничение: сигнал — **только орфография**. Индукция работает для морфологии/опечаток
(«cats» ~ «cat»), но НЕ для семантики (синонимы «cat»/«felis catus» символы не свяжут — нужны
семантические признаки/эмбеддинги, которых в numpy-стеке нет). Хеширование n-грамм стабильно
(``zlib.crc32``), поэтому признаки воспроизводимы между машинами.
"""
from __future__ import annotations

import zlib
from typing import List, Sequence, Tuple

import numpy as np

from src.padic_base import require_prime

__all__ = ["ngram_features", "semantic_features", "InductiveEncoder"]


def _hashed(tokens: Sequence[str], n_features: int) -> np.ndarray:
    vec = np.zeros(int(n_features), dtype=np.float64)
    for tok in tokens:
        if tok:
            vec[zlib.crc32(tok.encode("utf-8")) % int(n_features)] += 1.0
    return vec


def ngram_features(word: str, ngrams: Sequence[int] = (1, 2, 3),
                   n_features: int = 4096, morph: bool = False) -> np.ndarray:
    """Хешированные символьные n-граммы слова (с маркерами границ), L1-нормированные.

    ``morph=True`` добавляет **морфологические** токены: префиксы/суффиксы (1..3 символа) и части
    дефисных/подчёркнутых слов — дешёвый сигнал для словообразования, остаётся в numpy.
    """
    w = "^" + str(word).lower().strip() + "$"
    grams = [w[i:i + n] for n in ngrams for i in range(len(w) - n + 1)]
    if morph:
        core = str(word).lower().strip()
        grams += [f"^p{core[:i]}" for i in range(1, min(4, len(core)) + 1)]
        grams += [f"s{core[-i:]}$" for i in range(1, min(4, len(core)) + 1)]
        grams += [p for p in core.replace("_", "-").split("-") if p]
    vec = _hashed(grams, n_features)
    total = vec.sum()
    return vec / total if total > 0 else vec


def semantic_features(gloss: str, n_features: int = 4096, idf: np.ndarray = None) -> np.ndarray:
    """Семантический признак слова из его глоссы (WordNet definition): bag-of-words, L1-норма.

    Даёт **семантический** сигнал (слова определения), недоступный символьным n-граммам;
    применимо, когда глосса слова известна (есть в онтологии).
    ``idf`` (длины ``n_features``) — IDF-веса токенов-хешей: частые слова («a», «of») теряют вес.
    """
    toks = [t.strip(".,;:()[]\"'").lower() for t in str(gloss).split()]
    vec = _hashed([t for t in toks if t], n_features)
    if idf is not None:
        vec = vec * np.asarray(idf, dtype=float)
    total = vec.sum()
    return vec / total if total > 0 else vec


class InductiveEncoder:
    """MLP ``n-граммы слова -> (θ (dim), ℓ (1))`` с аналитическим градиентом (Adam)."""

    def __init__(self, dim: int, q: int = 2, ngrams: Sequence[int] = (1, 2, 3),
                 n_features: int = 4096, hidden: int = 64, seed: int = 0,
                 morph: bool = False, semantic: str = "hash", vectors=None):
        if dim <= 0:
            raise ValueError("dim должен быть положительным")
        if semantic not in ("hash", "glossvec", "glove"):
            raise ValueError("semantic должен быть 'hash', 'glossvec' или 'glove'")
        self.dim = int(dim)
        self.q = require_prime(q, name="q")      # база p-адики обязана быть простой
        self.ngrams = tuple(int(n) for n in ngrams)
        self.morph = bool(morph)
        self.semantic = semantic
        self.vectors = vectors                   # GlossVectors/WordVectors (не-'hash' режимы)
        self.sem_dim = int(getattr(vectors, "dim", 0)) if semantic != "hash" else 0
        self.n_features = int(n_features)
        in_dim = self.n_features + (self.sem_dim if self.sem_dim else self.n_features)
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(scale=0.05, size=(in_dim, int(hidden)))
        self.b1 = np.zeros(int(hidden))
        self.W2 = rng.normal(scale=0.05, size=(int(hidden), self.dim + 1))
        self.b2 = np.zeros(self.dim + 1)
        self.idf = None                        # IDF-веса глосс (заполняются в fit)
        self.loss_history_: List[float] = []

    def _idf(self, glosses) -> np.ndarray:
        """IDF по токенам глосс (хешированным): ``log((N+1)/(df+1)) + 1`` — частые слова теряют вес."""
        n = max(1, len(glosses))
        df = np.zeros(self.n_features, dtype=float)
        for g in glosses:
            toks = [t.strip(".,;:()[]\"'").lower() for t in str(g).split()]
            df += (_hashed([t for t in toks if t], self.n_features) > 0).astype(float)
        return np.log((n + 1.0) / (df + 1.0)) + 1.0

    def _features(self, words, glosses=None) -> np.ndarray:
        """[символьные n-граммы | семантика].

        Семантика зависит от режима: ``"hash"`` — BoW глоссы слова (нулями, если глоссы нет);
        ``"glossvec"`` — **дистрибутивный вектор слова** из корпуса глосс (``GlossVectors``),
        доступный и без собственной глоссы слова (cold-start).
        """
        width = self.n_features + (self.sem_dim if self.sem_dim else self.n_features)
        rows = []
        for k, w in enumerate(words):
            f = np.zeros(width, dtype=np.float64)
            f[:self.n_features] = ngram_features(w, self.ngrams, self.n_features, morph=self.morph)
            if self.sem_dim and self.vectors is not None:
                v = self.vectors.vector(w)
                if v is not None and v.size == self.sem_dim:
                    f[self.n_features:] = v
            elif glosses is not None:
                f[self.n_features:] = semantic_features(glosses[k], self.n_features, self.idf)
            rows.append(f)
        return np.stack(rows)

    def _forward(self, X: np.ndarray):
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(z1, 0.0)
        out = a1 @ self.W2 + self.b2
        return out, a1, z1

    def predict(self, word: str, gloss: str = None) -> Tuple[np.ndarray, float]:
        """Позиция слова: ``(θ (dim,), ℓ)`` — на линии Берковича (глосса — опционально)."""
        out, _, _ = self._forward(self._features([word], None if gloss is None else [gloss]))
        return out[0, :self.dim].copy(), float(out[0, self.dim])

    def address(self, word: str, gloss: str = None) -> tuple:
        """Цифровой адрес (длина = ``round(ℓ)``, не более ``dim``)."""
        theta, level = self.predict(word, gloss)
        length = max(0, min(int(round(level)), self.dim))
        return tuple(int(x) % self.q for x in np.rint(theta[:length]).astype(int))

    def fit(self, words: Sequence[str], theta_targets: np.ndarray, level_targets: np.ndarray,
            glosses: Sequence[str] = None, epochs: int = 200, lr: float = 0.05, batch: int = 256,
            seed: int = 0, weight_decay: float = 1e-5) -> "InductiveEncoder":
        """Дистилляция позиций лемм: MSE(θ) + MSE(ℓ) по мини-батчам (Adam).

        ``glosses`` — определения синсетов (семантический признак); ``None`` = только орфография.
        """
        if glosses is not None and not self.sem_dim:
            self.idf = self._idf(glosses)      # IDF по обучающим глоссам (частые слова теряют вес)
        X = self._features(words, glosses)
        Y = np.concatenate([np.asarray(theta_targets, dtype=float),
                            np.asarray(level_targets, dtype=float).reshape(-1, 1)], axis=1)
        rng = np.random.default_rng(seed)
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1c, b2c, eps = 0.9, 0.999, 1e-8
        step = 0
        self.loss_history_ = []
        for _ in range(epochs):
            perm = rng.permutation(X.shape[0])
            ep, nb = 0.0, 0
            for s in range(0, X.shape[0], batch):
                idx = perm[s:s + batch]
                xb, yb = X[idx], Y[idx]
                out, a1, z1 = self._forward(xb)
                diff = out - yb
                loss = float(np.mean(diff * diff))
                dout = 2.0 * diff / len(idx)
                gW2 = a1.T @ dout + weight_decay * self.W2
                gb2 = dout.sum(axis=0)
                dz1 = (dout @ self.W2.T) * (z1 > 0.0)
                gW1 = xb.T @ dz1 + weight_decay * self.W1
                gb1 = dz1.sum(axis=0)
                grads = [gW1, gb1, gW2, gb2]
                step += 1
                for k, g in enumerate(grads):
                    m[k] = b1c * m[k] + (1 - b1c) * g
                    v[k] = b2c * v[k] + (1 - b2c) * g * g
                    params[k] -= lr * (m[k] / (1 - b1c ** step)) / (np.sqrt(v[k] / (1 - b2c ** step)) + eps)
                ep += loss
                nb += 1
            self.loss_history_.append(ep / max(nb, 1))
        return self
