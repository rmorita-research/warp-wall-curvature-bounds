"""Geodesic integration (fixed-step RK4 inside lax.scan, differentiable)."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .geometry import MetricFn, christoffel_fn


def integrate(g: MetricFn, X0, U0, dtau: float, nsteps: int, every: int = 1):
    """Integrate d^2X/dtau^2 = -Gamma X' X'. Returns (X, U) sampled every `every`
    steps: shapes (nsteps//every, D). Works for timelike (proper time) and null
    (affine parameter) geodesics alike."""
    christ = christoffel_fn(g)

    def rhs(s):
        X, U = s
        return (U, -jnp.einsum("abc,b,c->a", christ(X), U, U))

    def step(s, _):
        k1 = rhs(s)
        k2 = rhs(jax.tree.map(lambda a, b: a + 0.5 * dtau * b, s, k1))
        k3 = rhs(jax.tree.map(lambda a, b: a + 0.5 * dtau * b, s, k2))
        k4 = rhs(jax.tree.map(lambda a, b: a + dtau * b, s, k3))
        s = jax.tree.map(lambda a, b1, b2, b3, b4: a + dtau / 6 * (b1 + 2 * b2 + 2 * b3 + b4), s, k1, k2, k3, k4)
        return s, None

    def block(s, _):
        s, _ = jax.lax.scan(step, s, None, length=every)
        return s, s

    _, traj = jax.lax.scan(block, (jnp.asarray(X0, float), jnp.asarray(U0, float)), None,
                           length=nsteps // every)
    return traj


def timelike_u0(g: MetricFn, X0, v3):
    """4-velocity with coordinate 3-velocity dx^i/dt = v3 at X0, normalised."""
    U = jnp.concatenate([jnp.ones(1), jnp.asarray(v3, float)])
    gm = g(X0)
    return U / jnp.sqrt(-(U @ gm @ U))


def flat_frame_u0(v3):
    """u = gamma (1, v3) — the path-3 initial condition (exact where g = eta)."""
    v3 = jnp.asarray(v3, float)
    gam = 1.0 / jnp.sqrt(1 - v3 @ v3)
    return gam * jnp.concatenate([jnp.ones(1), v3])


def null_k0(g: MetricFn, X0, n3):
    """Future null vector with spatial direction n3 at X0 (solves g(k,k)=0 for k^t=1 scale)."""
    gm = g(X0)
    n3 = jnp.asarray(n3, float)
    # k = (1, a n3): g_tt + 2 a g_ti n^i + a^2 g_ij n^i n^j = 0, take larger root (future, along n3)
    A = n3 @ gm[1:, 1:] @ n3
    B = 2 * gm[0, 1:] @ n3
    C = gm[0, 0]
    a = (-B + jnp.sqrt(B**2 - 4 * A * C)) / (2 * A)
    return jnp.concatenate([jnp.ones(1), a * n3])


def proper_time_grid(dtau, nsteps, every):
    return dtau * every * (1 + jnp.arange(nsteps // every))
