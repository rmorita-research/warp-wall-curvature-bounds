"""Curvature chain by automatic differentiation (any dimension).

Conventions (same as path3/code/qeiopt.py, checked against warpax 1.6.1):
    Gamma^a_{bc} = 1/2 g^{ad} (d_b g_dc + d_c g_db - d_d g_bc)
    R^a_{bcd}    = d_c Gamma^a_{db} - d_d Gamma^a_{cb} + Gamma^a_{ce} Gamma^e_{db} - Gamma^a_{de} Gamma^e_{cb}
    R_{bd}       = R^a_{bad},  G_ab = R_ab - R g_ab / 2,  T_ab = G_ab / 8pi   (G = c = 1)
A metric is any callable g(X) -> (D, D) array, X = coordinates (D,).
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

MetricFn = Callable[[jnp.ndarray], jnp.ndarray]


class Curvature(NamedTuple):
    g: jnp.ndarray          # g_ab
    ginv: jnp.ndarray       # g^ab
    christoffel: jnp.ndarray  # Gamma^a_bc
    riemann: jnp.ndarray    # R_abcd (all indices down)
    ricci: jnp.ndarray      # R_ab
    ricci_scalar: jnp.ndarray
    einstein: jnp.ndarray   # G_ab
    stress_energy: jnp.ndarray  # T_ab = G_ab / 8pi (only meaningful for D >= 3)


def christoffel_fn(g: MetricFn) -> Callable:
    def christ(X):
        dg = jax.jacfwd(g)(X)  # dg[i,j,k] = d_k g_ij
        gi = jnp.linalg.inv(g(X))
        term = jnp.einsum("dcb->dbc", dg) + dg - jnp.einsum("bcd->dbc", dg)
        return 0.5 * jnp.einsum("ad,dbc->abc", gi, term)
    return christ


def curvature(g: MetricFn, X) -> Curvature:
    """Full chain at one point. vmap/jit freely."""
    X = jnp.asarray(X, dtype=jnp.float64)
    gm = g(X)
    gi = jnp.linalg.inv(gm)
    christ = christoffel_fn(g)
    Gam = christ(X)
    dGam = jax.jacfwd(christ)(X)  # dGam[a,b,c,e] = d_e Gamma^a_bc
    Rm = (jnp.einsum("adbc->abcd", dGam) - jnp.einsum("acbd->abcd", dGam)
          + jnp.einsum("ace,edb->abcd", Gam, Gam) - jnp.einsum("ade,ecb->abcd", Gam, Gam))
    Rdn = jnp.einsum("ae,ebcd->abcd", gm, Rm)
    Ric = jnp.einsum("abad->bd", Rm)
    Rs = jnp.einsum("ab,ab->", gi, Ric)
    G = Ric - 0.5 * Rs * gm
    return Curvature(gm, gi, Gam, Rdn, Ric, Rs, G, G / (8.0 * jnp.pi))


def kretschmann(c: Curvature):
    gi = c.ginv
    Rup = jnp.einsum("ae,bf,cg,dh,efgh->abcd", gi, gi, gi, gi, c.riemann)
    return jnp.einsum("abcd,abcd->", c.riemann, Rup)


def curvature_grid(g: MetricFn, Xs):
    """Vectorised curvature over points Xs (N, D)."""
    return jax.vmap(lambda X: curvature(g, X))(jnp.asarray(Xs))
