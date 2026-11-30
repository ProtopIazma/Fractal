# ==============================================================================
# ФАЙЛ: test_padic_base.py
# НАЗНАЧЕНИЕ: Тесты базы p-адики: is_prime/next_prime/choose_base/require_prime.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# ==============================================================================
"""Тесты выбора/проверки базы p-адики (B-lite)."""

import pytest

from src.padic_base import choose_base, is_prime, next_prime, require_prime


def test_is_prime():
    for n in (2, 3, 5, 7, 11, 47, 673):
        assert is_prime(n) is True
    for n in (-7, 0, 1, 4, 6, 9, 12, 25, 100, 664):
        assert is_prime(n) is False


def test_next_prime():
    assert next_prime(1) == 2
    assert next_prime(2) == 2
    assert next_prime(4) == 5
    assert next_prime(8) == 11
    assert next_prime(16) == 17
    assert next_prime(32) == 37
    assert next_prime(47) == 47
    assert next_prime(664) == 673


def test_choose_base_is_prime_and_ge_arity():
    for arity in (0, 1, 2, 3, 4, 8, 16, 32, 47, 664):
        q = choose_base(arity)
        assert is_prime(q)
        assert q >= max(2, arity)


def test_require_prime():
    assert require_prime(47) == 47
    assert require_prime(2) == 2
    for bad in (0, 1, 4, 6, 9):
        with pytest.raises(ValueError):
            require_prime(bad, name="q")


def _vq(x: int, q: int):
    """Уровень младшего ненулевого разряда в базе q (аналог v_q)."""
    if x == 0:
        return None
    x = abs(int(x))
    lvl = 0
    while x > 0:
        if x % q != 0:
            return lvl
        x //= q
        lvl += 1
    return lvl


def test_valuation_multiplicative_iff_prime():
    """v_q(a*b) == v_q(a) + v_q(b) <=> q простое (суть требования простоты базы)."""
    for q in (2, 3, 5, 7):
        for a in range(1, 30):
            for b in range(1, 30):
                assert _vq(a * b, q) == _vq(a, q) + _vq(b, q)
    # свидетели для составных баз: a*b == q, но v(a)+v(b)=0 != v(a*b)=1
    for q in (4, 6, 9, 12):
        witness = next((a, q // a) for a in range(2, q) if q % a == 0)
        a, b = witness
        assert _vq(a, q) + _vq(b, q) == 0
        assert _vq(a * b, q) == 1
