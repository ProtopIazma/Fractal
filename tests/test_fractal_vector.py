# ==============================================================================
# ФАЙЛ: test_fractal_vector.py
# НАЗНАЧЕНИЕ: Тесты фрактальной алгебры: точные +/- на Z_q^D, обратимость, ультраметрика.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты ``fractal_vector``: групповая алгебра (Z/q)^D и метрика чтения."""

import numpy as np
import pytest

from src.fractal_vector import FractalSpace, FractalVector, snap


def test_composite_base_raises():
    with pytest.raises(ValueError):
        FractalSpace(3, 4)                       # составная база (не простое)
    with pytest.raises(ValueError):
        FractalVector([0, 1], q=1)
    with pytest.raises(ValueError):
        FractalSpace(0, 2)


def test_add_sub_invertible_and_abelian():
    sp = FractalSpace(5, 7)
    rng = np.random.default_rng(0)
    for _ in range(50):
        a = FractalVector(rng.integers(0, 7, 5), 7)
        b = FractalVector(rng.integers(0, 7, 5), 7)
        assert (a + b) - b == a                  # обратимость (группа)
        assert (a - b) + b == a
        assert a + b == b + a                    # коммутативность
        assert a + (-a) == sp.zero()             # противоположный элемент
        assert a.is_zero() == (a == sp.zero())


def test_onehot_superposition_exact():
    sp = FractalSpace(6, 101)
    v = sp.onehot(1) + sp.onehot(4)
    assert v.support() == (1, 4)
    assert v - sp.onehot(1) == sp.onehot(4)
    assert v - sp.onehot(4) == sp.onehot(1)


def test_ultrametric_strong_triangle_and_translation():
    sp = FractalSpace(4, 7)
    rng = np.random.default_rng(1)
    vecs = [FractalVector(rng.integers(0, 7, 4), 7) for _ in range(30)]
    for _ in range(300):
        x, y, z = (vecs[int(i)] for i in rng.integers(0, len(vecs), 3))
        assert x.distance(z) <= max(x.distance(y), y.distance(z)) + 1e-12
    for _ in range(50):                          # трансляционная инвариантность
        x, y, c = (vecs[int(i)] for i in rng.integers(0, len(vecs), 3))
        assert (x + c).distance(y + c) == pytest.approx(x.distance(y))
        assert (x - c).distance(y - c) == pytest.approx(x.distance(y))


def test_distance_matches_padic_norm_of_difference():
    a = FractalVector([0, 0, 1], 5)
    b = FractalVector([0, 2, 1], 5)
    assert a.vq(b) == 1
    assert a.distance(b) == pytest.approx(5 ** -1)
    assert a.distance(a) == 0.0


def test_snap_canonicalization():
    sp = FractalSpace(3, 7)
    v = sp.snap([1.0, 8.0, -1.0])                # rint -> [1, 8, -1] -> mod 7 -> [1, 1, 6]
    assert v.coords.dtype == np.int64
    assert list(v.coords) == [1, 1, 6]
    assert np.array_equal(snap([1.0, 8.0, -1.0], 7), [1, 1, 6])
    with pytest.raises(ValueError):
        sp.snap([1.0])                           # размер не совпал


def test_generator_deterministic_and_invertible():
    g1 = FractalSpace(8, 11).generator("male")
    g2 = FractalSpace(8, 11).generator("male")
    assert g1 == g2
    assert g1 - g1 == FractalSpace(8, 11).zero()
