# ==============================================================================
# ФАЙЛ: test_padic_opt.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Tests for src.padic_opt.

NOTE ON SCOPE:
    padic_opt implements a simplification of the Berkovich-line optimizer
    from arXiv:2609.25501. See src/padic_opt.py docstring. Gradient
    cross-validation against `padic-ml` is NOT meaningful because we use
    straight-through rounding rather than smooth Berkovich gradient. Only
    `vp` and `canonicalize` are cross-checked against padic-ml, and only
    if padic-ml is installed.
"""
import numpy as np
import pytest

from src.padic_opt import (
    P,
    DIGIT_MODULUS,
    BerkovichPoint,
    berkovich_point,
    vp,
    canonicalize,
    straight_through_round,
    padic_forward,
    padic_backward,
    padic_sgd,
    padic_adam,
)


# ---------------------------------------------------------------------------
# vp
# ---------------------------------------------------------------------------

def test_vp_zero_is_inf():
    assert vp(0) == float("inf")


def test_vp_one_is_zero():
    assert vp(1) == 0.0


def test_vp_odd_is_zero():
    for x in [1, 3, 5, 7, 9, 11, 101]:
        assert vp(x) == 0.0


def test_vp_powers_of_two():
    assert vp(2) == 1.0
    assert vp(4) == 2.0
    assert vp(8) == 3.0
    assert vp(16) == 4.0
    assert vp(1024) == 10.0


def test_vp_negative_matches_positive():
    for x in [2, 4, 8, 16, 24]:
        assert vp(-x) == vp(x)


def test_vp_custom_p():
    assert vp(9, p=3) == 2.0
    assert vp(27, p=3) == 3.0
    assert vp(3, p=3) == 1.0


def test_vp_mixed_integer():
    # 24 = 2^3 * 3, so v_2(24) = 3
    assert vp(24) == 3.0


# ---------------------------------------------------------------------------
# canonicalize
# ---------------------------------------------------------------------------

def test_canonicalize_in_range():
    for x in range(-100, 100):
        c = canonicalize(x)
        assert 0 <= c < DIGIT_MODULUS


def test_canonicalize_equals_mod4():
    for x in range(-50, 50):
        assert canonicalize(x) == x % 4


def test_canonicalize_idempotent():
    for x in range(-10, 10):
        c = canonicalize(x)
        assert canonicalize(c) == c


def test_canonicalize_differs_from_canonicalize_vp():
    """Document the distinction: canonicalize(4) != canonicalize(vp(4))."""
    assert canonicalize(4) == 0
    assert canonicalize(int(vp(4))) == 2
    assert canonicalize(4) != canonicalize(int(vp(4)))


# ---------------------------------------------------------------------------
# BerkovichPoint
# ---------------------------------------------------------------------------

def test_berkovich_point_radius_zero_ok():
    bp = berkovich_point(center=5, radius=0.0)
    assert bp.center == 5
    assert bp.radius == 0.0


def test_berkovich_point_default_radius_is_zero():
    bp = berkovich_point(center=-3)
    assert bp.radius == 0.0


def test_berkovich_point_radius_nonzero_raises():
    with pytest.raises(ValueError, match="radius=0"):
        berkovich_point(center=5, radius=0.5)


def test_berkovich_point_center_must_be_int():
    with pytest.raises(TypeError, match="center must be int"):
        BerkovichPoint(center=5.0, radius=0.0)


def test_berkovich_point_accepts_numpy_int():
    bp = BerkovichPoint(center=np.int64(7), radius=0.0)
    assert bp.center == 7


# ---------------------------------------------------------------------------
# straight_through_round
# ---------------------------------------------------------------------------

def test_straight_through_round_half_up():
    theta = np.array([-1.4, -0.5, 0.0, 0.4, 0.5, 1.5, 2.6])
    values, _ = straight_through_round(theta)
    expected = np.array([-1, 0, 0, 0, 1, 2, 3])
    np.testing.assert_array_equal(values, expected)


def test_straight_through_round_grad_scale_is_one():
    theta = np.array([0.1, 0.5, 0.9, -2.3])
    _, grad_scale = straight_through_round(theta)
    np.testing.assert_array_equal(grad_scale, np.ones_like(theta))


def test_straight_through_round_dtype():
    theta = np.array([0.1, 0.6])
    values, grad_scale = straight_through_round(theta)
    assert values.dtype == np.int64
    assert grad_scale.dtype == np.float64


# ---------------------------------------------------------------------------
# padic_forward / padic_backward
# ---------------------------------------------------------------------------

def test_padic_forward_equals_round_half_up():
    theta = np.array([-2.4, -0.1, 0.6, 1.4, 3.0])
    expected = np.array([-2, 0, 1, 1, 3])
    np.testing.assert_array_equal(padic_forward(theta), expected)


def test_padic_backward_identity_with_grad_scale():
    grad_values = np.array([1.0, -1.0, 0.5, 2.0])
    cache = {"grad_scale": np.ones_like(grad_values)}
    np.testing.assert_array_equal(
        padic_backward(grad_values, cache), grad_values
    )


def test_padic_backward_no_cache_returns_identity():
    grad_values = np.array([1.0, -1.0, 0.5])
    np.testing.assert_array_equal(padic_backward(grad_values, {}), grad_values)


def test_padic_backward_surrogate_gradient_on_quadratic():
    """Verify straight-through surrogate: grad through round(theta) is 1.

    The composed function L(round(theta)) is piecewise constant, so its
    true gradient is 0 a.e. Straight-through returns the surrogate
    dL/dtheta * 1. This test confirms the surrogate is what we intend.
    """
    theta = np.array([2.0])
    dL_d_effective = 2.0 * (theta - 2.3)  # gradient of (x - 2.3)^2 at x=theta
    grad_through_padic = padic_backward(dL_d_effective, {"grad_scale": np.ones(1)})
    np.testing.assert_allclose(grad_through_padic, dL_d_effective, rtol=1e-12)


# ---------------------------------------------------------------------------
# padic_sgd
# ---------------------------------------------------------------------------

def test_padic_sgd_basic_update():
    thetas = np.array([1.0, 2.0, 3.0])
    grads = np.array([0.1, 0.2, 0.3])
    out = padic_sgd(thetas, grads, lr=1.0)
    np.testing.assert_allclose(out, np.array([0.9, 1.8, 2.7]))


def test_padic_sgd_zero_lr_no_change():
    thetas = np.array([1.0, 2.0])
    out = padic_sgd(thetas, np.array([1.0, 1.0]), lr=0.0)
    np.testing.assert_array_equal(out, thetas)


def test_padic_sgd_matches_manual():
    thetas = np.array([0.5, -0.5])
    grads = np.array([2.0, -2.0])
    lr = 0.1
    out = padic_sgd(thetas, grads, lr=lr)
    np.testing.assert_allclose(out, thetas - lr * grads)


# ---------------------------------------------------------------------------
# padic_adam
# ---------------------------------------------------------------------------

def test_padic_adam_first_step_magnitude():
    """First Adam step from zero state: update ≈ lr * sign(grad)."""
    thetas = np.array([1.0])
    grads = np.array([1.0])
    out, state = padic_adam(thetas, grads, state=None, lr=0.1)
    assert state["t"] == 1
    np.testing.assert_allclose(out, np.array([0.9]), atol=1e-6)


def test_padic_adam_state_carryover():
    thetas = np.array([1.0, 2.0])
    grads = np.array([0.1, -0.1])
    _, state1 = padic_adam(thetas, grads, state=None, lr=0.01)
    assert state1["t"] == 1
    _, state2 = padic_adam(thetas, grads, state=state1, lr=0.01)
    assert state2["t"] == 2
    assert state1["m"] is not state2["m"]  # new arrays, not mutated in place


def test_padic_adam_zero_grad_no_change():
    thetas = np.array([1.0, 2.0])
    grads = np.zeros(2)
    out, _ = padic_adam(thetas, grads, state=None, lr=0.1)
    np.testing.assert_allclose(out, thetas)


def test_padic_adam_converges_on_quadratic():
    """Long-run convergence on L(theta) = (theta - 2.3)^2."""
    theta = np.array([0.0])
    state = None
    for _ in range(1000):
        grad = 2.0 * (theta - 2.3)
        theta, state = padic_adam(theta, grad, state=state, lr=0.05)
    assert abs(theta[0] - 2.3) < 0.05


# ---------------------------------------------------------------------------
# Cross-check with padic-ml (skipped if not installed)
# ---------------------------------------------------------------------------

def test_vp_matches_padic_ml_if_available():
    padic_ml = pytest.importorskip("padic_ml")
    vp_ml = getattr(padic_ml, "vp", None)
    if vp_ml is None:
        pytest.skip("padic_ml.vp not found; skipping cross-check")
    for x in [1, 2, 3, 4, 8, 12, 16]:
        assert vp(x) == vp_ml(x, p=2)