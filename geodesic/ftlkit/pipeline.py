"""One-call pipeline: metric -> curvature -> T -> observer geodesics -> QEI / ANEC.

    from ftlkit import pipeline, metrics
    g = metrics.alcubierre(v=2.0)
    res = pipeline.observer_qei(g, starts, velocities)
    print(res.Lambda)
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import frames, geodesics, qei
from .geometry import MetricFn, curvature


class ObserverQEI(NamedTuple):
    Lambda: jnp.ndarray     # global ell_min / sqrt(global Qmax)
    Q: jnp.ndarray          # (n_obs, n_scales, n_centres)
    ell_min: jnp.ndarray
    X: jnp.ndarray          # (n_obs, S, D) worldlines
    rho: jnp.ndarray        # (n_obs, S)
    ell: jnp.ndarray        # (n_obs, S)
    tau: jnp.ndarray        # (n_obs, S)
    combos: jnp.ndarray     # (n_obs, ...) observer specs (start X0, 3-velocity)

    def per_observer(self):
        """Lambda for each observer separately (its own ell_min and Qmax)."""
        return jnp.min(self.ell, axis=1) / jnp.sqrt(jnp.max(self.Q, axis=(1, 2)))


def sample_point(g: MetricFn, X, U, ell_cap=1e3):
    c = curvature(g, X)
    u = frames.normalize(c.g, U)
    E = frames.frame_from_u(c.g, u)
    rho = frames.energy_density(c.stress_energy, u)
    ell = jnp.minimum(frames.riemann_frame_norm(c.riemann, E) ** -0.5, ell_cap)
    return rho, ell


def observer_qei(g: MetricFn, X0s, v3s, *, eps=0.1, dtau=0.005, tau_max=40.0, every=8,
                 sampler=qei.CompactPoly(), scales=qei.SCALES, ncent=400, u0="flat") -> ObserverQEI:
    """Launch timelike geodesics from X0s (n, D) with coordinate 3-velocities v3s (n, D-1)
    and evaluate the worldline QEI functional along each.

    u0="flat": u = gamma(1, v) (exact where the start point is flat — path 3 convention);
    u0="metric": normalise (1, v) with the local metric.
    """
    X0s, v3s = jnp.asarray(X0s, float), jnp.asarray(v3s, float)
    nsteps = int(tau_max / dtau)
    tau = geodesics.proper_time_grid(dtau, nsteps, every)

    def one(c):
        X0, v3 = c[: X0s.shape[1]], c[X0s.shape[1]:]
        U0 = geodesics.flat_frame_u0(v3) if u0 == "flat" else geodesics.timelike_u0(g, X0, v3)
        X, U = geodesics.integrate(g, X0, U0, dtau, nsteps, every)
        rho, ell = jax.vmap(lambda a, b: sample_point(g, a, b))(X, U)
        return X, rho, ell

    combos = jnp.concatenate([X0s, v3s], axis=1)
    X, rho, ell = jax.lax.map(one, combos)
    Q = jax.lax.map(lambda a: qei.worldline_Q(tau, a[0], a[1], eps, sampler, scales, ncent), (rho, ell))
    lmin = jnp.min(ell)
    return ObserverQEI(qei.merit(lmin, jnp.max(Q)), Q, lmin, X, rho, ell,
                       jnp.broadcast_to(tau, rho.shape), combos)


def observer_grid(v3_list, y0s, x_start=6.0):
    """Path-3 style launch set: every velocity x every impact parameter y0, start at
    (t=0, x_start, y0, 0). Returns X0s, v3s."""
    v3_list = np.asarray(v3_list, float)
    if v3_list.shape[1] == 2:
        v3_list = np.concatenate([v3_list, np.zeros((len(v3_list), 1))], 1)
    X0, V = [], []
    for v in v3_list:
        for y in np.asarray(y0s):
            X0.append([0.0, x_start, y, 0.0]); V.append(v)
    return jnp.array(X0), jnp.array(V)


def pointwise_scan(g: MetricFn, Xs, frame_fn, *, zetas=(0.5, 1.0, 1.5), axes=(1, 2), eps=1.0,
                   K=qei.C_FR, ell_cap=None):
    """Short-sampling proxy over points: for each point, Eulerian frame from
    frame_fn(curv, X) plus its boosts; returns rho, ell, eta, Q per (point, frame)."""
    def at(X):
        c = curvature(g, X)
        Fr = frames.boosted_family(frame_fn(c, X), zetas, axes)
        rho = jax.vmap(lambda E: frames.energy_density(c.stress_energy, E[0]))(Fr)
        Rn = jax.vmap(lambda E: frames.riemann_frame_norm(c.riemann, E))(Fr)
        ell = Rn ** -0.5 if ell_cap is None else jnp.minimum(Rn ** -0.5, ell_cap)
        return rho, ell, 8 * jnp.pi * jnp.maximum(-rho, 0) / Rn
    rho, ell, eta = jax.vmap(at)(jnp.asarray(Xs))
    return dict(rho=rho, ell=ell, eta=eta, Q=qei.local_Q(rho, ell, eps, K))


def anec(g: MetricFn, X0, k0, dlam=0.005, lam_max=40.0, every=1):
    """ANEC integral int T_ab k^a k^b dlambda along the null geodesic from (X0, k0).
    Returns (integral, lambda, integrand, X)."""
    nsteps = int(lam_max / dlam)
    X, K = geodesics.integrate(g, X0, k0, dlam, nsteps, every)
    integrand = jax.vmap(lambda x, k: k @ curvature(g, x).stress_energy @ k)(X, K)
    lam = geodesics.proper_time_grid(dlam, nsteps, every)
    return jnp.trapezoid(integrand, lam), lam, integrand, X
