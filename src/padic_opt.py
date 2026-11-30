# ==============================================================================
# ФАЙЛ: padic_opt.py
# НАЗНАЧЕНИЕ: p-адические примитивы: vp/canonicalize/STE, Беркович-точка тип-1, SGD/Adam.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""
Minimal numpy implementation of p-adic parameter optimization on the Berkovich line.

Reference: Google DeepMind, arXiv:2609.25501, "Continuous Optimization for
p-adic Models" (https://arxiv.org/abs/2609.25501). The full approach works
with the affine Berkovich line of Q_p — a metric tree that contains Q_p as
a dense subset — which is canonically connected and admits local derivatives,
enabling gradient-based optimization of p-adic parameters.

================================================================================
SIMPLIFICATION NOTICE
================================================================================
This module implements a *strict simplification* of the full Berkovich line:

  - Only type-1 points (radius = 0, i.e. p-adic integers Z_p) are supported.
  - Parameters are stored as real "Berkovich coordinates" theta in R.
  - Effective p-adic value is round(theta) in Z.
  - Gradients use the straight-through estimator: d round(theta) / d theta = 1.

This is sufficient for Stage 3's needs:
  - combine_padic: w, b initialized at integers (w=1, b=0) and fine-tuned
    locally. Straight-through rounding captures this regime.
  - leaf_quantize: deterministic, no optimization.

What is NOT implemented (deliberately, out of scope):
  - Full Berkovich line with type-2 points (finite radius, i.e. balls).
  - Smooth gradient flow through the tree (paper uses local analytic structure).
  - Cross-validation of gradients against padic-ml (only vp / canonicalize
    are checked, since those are p-adic primitives, not optimization primitives).

If Stage 3.1b shows that straight-through is insufficient (e.g. learning plateaus),
the upgrade path is: extend BerkovichPoint to support radius > 0, add path metric,
reimplement padic_forward/backward on the tree. That is a separate ticket.

================================================================================
CONVENTIONS
================================================================================
  - P = 2 (p-adic valuation is base-2; historically digits were "4-adic": 4 = 2^2).
  - DIGIT_MODULUS = 4 — это РАДИКС (наследие «2 бита на цифру»), НЕ база нормы.
    Для истинной Q_p база обязана быть ПРОСТОЙ (см. src/padic_base.py): составная
    база ломает мультипликативность v_q, напр. v_4(2)+v_4(2)=0 != v_4(4)=1.
  - vp(0) = +inf (convention; caller maps +inf -> digit 0).
  - canonicalize(x) = x % 4, always in {0, 1, 2, 3} (Option A from snapshot).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


# ---- constants ----

P: int = 2
DIGIT_MODULUS: int = 4


# ---- BerkovichPoint (type-1 only) ----

@dataclass
class BerkovichPoint:
    """A type-1 point on the (simplified) Berkovich line.

    Only radius = 0 is supported. Such points correspond exactly to p-adic
    integers. Non-zero radius (type-2 points, i.e. balls) is deliberately
    out of scope; see module docstring.

    Attributes
    ----------
    center : int
        The p-adic integer. Must be an int (or np.integer).
    radius : float
        Berkovich radius coordinate. Must be 0.0 (type-1 point).
    """
    center: int
    radius: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.center, (int, np.integer)):
            raise TypeError(
                f"center must be int or np.integer, got {type(self.center).__name__}"
            )
        if float(self.radius) != 0.0:
            raise ValueError(
                f"This module supports only radius=0 (type-1 points). "
                f"Got radius={self.radius}. Full Berkovich line (type-2) "
                f"is out of scope; see module docstring."
            )


def berkovich_point(center: int, radius: float = 0.0) -> BerkovichPoint:
    """Construct a BerkovichPoint (type-1, radius=0 only)."""
    return BerkovichPoint(center=int(center), radius=float(radius))


# ---- p-adic primitives ----

def vp(x: int, p: int = P) -> float:
    """p-adic valuation v_p(x).

    Returns the exponent of the highest power of p dividing x.
    Convention: v_p(0) = +inf.

    Scalar only. For vectorized use, loop at the call site.

    Examples
    --------
    >>> vp(0)
    inf
    >>> vp(1)
    0.0
    >>> vp(4)
    2.0
    >>> vp(-8)
    3.0
    """
    x = int(x)
    if x == 0:
        return float("inf")
    ax = abs(x)
    k = 0
    while ax % p == 0:
        ax //= p
        k += 1
    return float(k)


def canonicalize(x: int) -> int:
    """Canonical representative of x mod DIGIT_MODULUS in {0, 1, 2, 3}.

    Option A from the project snapshot: canonicalize(x) = x % 4.
    Always returns a value in [0, DIGIT_MODULUS - 1].

    Note: this is NOT the same as canonicalize(vp(x)). For example,
    canonicalize(4) = 0, while canonicalize(int(vp(4))) = canonicalize(2) = 2.
    The distinction matters for combine_padic.

    Examples
    --------
    >>> canonicalize(-1)
    3
    >>> canonicalize(5)
    1
    >>> canonicalize(4)
    0
    """
    return int(x) % DIGIT_MODULUS


# ---- straight-through rounding ----

def straight_through_round(
    theta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Round real thetas to integers, with straight-through gradient.

    Forward: value = floor(theta + 0.5), rounded half-up (not banker's).
    Backward: grad_scale = 1 (identity).

    Returns
    -------
    (values, grad_scale)
        values : np.int64 array, effective p-adic integer values
        grad_scale : float array, same shape, used in padic_backward
    """
    theta = np.asarray(theta, dtype=np.float64)
    values = np.floor(theta + 0.5).astype(np.int64)
    grad_scale = np.ones_like(theta)
    return values, grad_scale


# ---- forward / backward ----

def padic_forward(thetas: np.ndarray) -> np.ndarray:
    """Forward: real Berkovich coordinates -> effective p-adic integers.

    Simplification: theta -> floor(theta + 0.5). No type-2 points.

    Parameters
    ----------
    thetas : np.ndarray
        Real-valued Berkovich coordinates.

    Returns
    -------
    np.ndarray (int64)
        Effective p-adic integer values.
    """
    values, _ = straight_through_round(thetas)
    return values


def padic_backward(grad_values: np.ndarray, cache: dict) -> np.ndarray:
    """Backward: gradient w.r.t. effective p-adic values -> gradient w.r.t. thetas.

    Uses the straight-through estimator: grad_theta = grad_value * grad_scale,
    where grad_scale was produced by straight_through_round during forward.

    Parameters
    ----------
    grad_values : np.ndarray
        Gradient w.r.t. the effective p-adic integer values.
    cache : dict
        Must contain key "grad_scale" (from straight_through_round).
        If missing, identity is assumed.

    Returns
    -------
    np.ndarray
        Gradient w.r.t. thetas.
    """
    grad_values = np.asarray(grad_values, dtype=np.float64)
    grad_scale = cache.get("grad_scale")
    if grad_scale is None:
        return grad_values.copy()
    return grad_values * np.asarray(grad_scale, dtype=np.float64)


# ---- optimizers ----

def padic_sgd(
    thetas: np.ndarray,
    grad_thetas: np.ndarray,
    lr: float,
) -> np.ndarray:
    """Vanilla SGD update for Berkovich coordinates."""
    return np.asarray(thetas, dtype=np.float64) - lr * np.asarray(
        grad_thetas, dtype=np.float64
    )


def padic_adam(
    thetas: np.ndarray,
    grad_thetas: np.ndarray,
    state: Optional[dict] = None,
    lr: float = 1e-2,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[np.ndarray, dict]:
    """Adam update for Berkovich coordinates.

    Standard Adam over real thetas. The p-adic structure enters only through
    the forward projection round(theta); gradients flow through
    straight-through.

    Parameters
    ----------
    thetas : np.ndarray
        Current real-valued Berkovich coordinates.
    grad_thetas : np.ndarray
        Gradient w.r.t. thetas (already through straight-through).
    state : dict or None
        Optional optimizer state. If None, initialized from zeros.
        Must contain keys "m", "v", "t" if provided.
    lr, beta1, beta2, eps : float
        Standard Adam hyperparameters.

    Returns
    -------
    (thetas_new, state)
        thetas_new : updated coordinates
        state : updated optimizer state
    """
    thetas = np.asarray(thetas, dtype=np.float64)
    grad_thetas = np.asarray(grad_thetas, dtype=np.float64)

    if state is None:
        state = {
            "m": np.zeros_like(thetas),
            "v": np.zeros_like(thetas),
            "t": 0,
        }

    t = int(state["t"]) + 1
    m = beta1 * state["m"] + (1.0 - beta1) * grad_thetas
    v = beta2 * state["v"] + (1.0 - beta2) * (grad_thetas ** 2)
    m_hat = m / (1.0 - beta1 ** t)
    v_hat = v / (1.0 - beta2 ** t)
    thetas_new = thetas - lr * m_hat / (np.sqrt(v_hat) + eps)

    return thetas_new, {"m": m, "v": v, "t": t}