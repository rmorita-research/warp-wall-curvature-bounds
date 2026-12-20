"""Metric builders. Every builder returns a plain callable g(X) -> (D, D).

Coordinates are (t, x, y, z) for 4D, (t, x) for 2D. G = c = 1.
Model-specific parametrised families (e.g. the path-3 bump warp) live in
ftlkit.models.
"""
from __future__ import annotations

import jax.numpy as jnp

from .geometry import MetricFn


def minkowski(dim: int = 4) -> MetricFn:
    eta = jnp.diag(jnp.array([-1.0] + [1.0] * (dim - 1)))
    return lambda X: eta


def adm(lapse, shift, spatial) -> MetricFn:
    """ds^2 = -N^2 dt^2 + h_ij (dx^i + beta^i dt)(dx^j + beta^j dt).

    lapse(X) -> scalar, shift(X) -> (D-1,) contravariant beta^i, spatial(X) -> (D-1, D-1).
    NB sign: this is the standard ADM sign (+beta). The warp builders below
    pass beta = -v f e_x, i.e. dx - v f dt.
    """
    def g(X):
        N, b, h = lapse(X), shift(X), spatial(X)
        bl = h @ b
        gtt = -N**2 + b @ bl
        top = jnp.concatenate([gtt[None], bl])
        rest = jnp.concatenate([bl[:, None], h], axis=1)
        return jnp.concatenate([top[None, :], rest], axis=0)
    return g


def eulerian_vector(lapse, shift, X):
    """Unit normal n^a = (1, -beta^i)/N for the adm() convention."""
    N, b = lapse(X), shift(X)
    return jnp.concatenate([jnp.ones(1), -b]) / N


def warp_shift(f, v: float, ndim_space: int = 3):
    """R-Warp class (Natario-type, N = 1, flat slices): beta = -v f(r_s) e_x,
    r_s = |x - v t e_x|.  f: r -> profile (1 inside, 0 outside)."""
    def rs(X):
        t, x = X[0], X[1]
        return jnp.sqrt((x - v * t) ** 2 + jnp.sum(X[2:] ** 2) + 1e-30)

    one = lambda X: jnp.asarray(1.0)
    shift = lambda X: jnp.zeros(ndim_space).at[0].set(-v * f(rs(X)))
    flat = lambda X: jnp.eye(ndim_space)
    return one, shift, flat, rs


def rwarp(f, v: float) -> MetricFn:
    """ds^2 = -dt^2 + (dx - v f dt)^2 + dy^2 + dz^2 (beta = -v f e_x, as in path 3)."""
    N, b, h, _ = warp_shift(f, v)
    return adm(N, b, h)


def alcubierre_profile(R: float = 1.0, sigma: float = 8.0):
    """Alcubierre's top-hat f(r) = [tanh(s(r+R)) - tanh(s(r-R))] / (2 tanh(sR))."""
    def f(r):
        return (jnp.tanh(sigma * (r + R)) - jnp.tanh(sigma * (r - R))) / (2 * jnp.tanh(sigma * R))
    return f


def alcubierre(v: float, R: float = 1.0, sigma: float = 8.0) -> MetricFn:
    return rwarp(alcubierre_profile(R, sigma), v)


def schwarzschild_kerr_schild(M: float = 1.0) -> MetricFn:
    """Schwarzschild in Kerr-Schild Cartesian coords (regular at horizon); for tests."""
    def g(X):
        r = jnp.sqrt(jnp.sum(X[1:] ** 2))
        l = jnp.concatenate([jnp.ones(1), X[1:] / r])
        return jnp.diag(jnp.array([-1.0, 1, 1, 1])) + (2 * M / r) * jnp.outer(l, l)
    return g


def conformal_2d(rho) -> MetricFn:
    """2D conformal gauge ds^2 = e^{2 rho(t,x)} (-dt^2 + dx^2) (path-5 type models)."""
    def g(X):
        return jnp.exp(2 * rho(X)) * jnp.diag(jnp.array([-1.0, 1.0]))
    return g
