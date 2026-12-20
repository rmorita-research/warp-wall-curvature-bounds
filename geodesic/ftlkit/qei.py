"""Quantum energy inequalities along worldlines.

Samplers (all normalised so that int g^2 dtau = 1 at scale s):
  * CompactPoly  : g(tau) = s^{-1/2} c (1 - (tau/s)^2)^4 on |tau| < s.
                   4D massless scalar Fewster-Eveson bound:
                   int rho g^2 >= -(1/16 pi^2) int (g'')^2 = -K_FE / s^4.
  * Lorentzian   : Ford-Roman, g^2 = (s/pi)/(tau^2+s^2), bound -3/(32 pi^2 s^4).
  * Gaussian     : g^2 = e^{-tau^2/s^2}/(sqrt(pi) s), FE constant computed numerically.
For 1+1D massless (c = 1) use Flanagan's bound int rho g^2 >= -(1/6pi) int (g')^2
(`flanagan_2d_bound`).

The worldline functional (path 3 "merit_geo_fe" generalised):
    Q(s, tau_c) = max(-<rho>_{s,tau_c}, 0) * s^4 / K
counted only where s <= eps * min(ell over the sampling support) (Pfenning-Ford
validity) and the support lies inside the sampled range. Then the QEI holds for
an overall scale L iff L <= l_P / sqrt(max Q), and the scale-free merit is
    Lambda = ell_min / sqrt(max Q)   [Planck lengths].
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

C_FR = 3.0 / (32.0 * np.pi**2)


def _fe_constant(h_fn, x):
    h = h_fn(x)
    c = 1 / np.sqrt(np.trapezoid(h**2, x))
    h2 = np.gradient(np.gradient(c * h, x), x)
    return c, float(np.trapezoid(h2**2, x) / (16 * np.pi**2))


_xx = np.linspace(-1, 1, 200001)
_C_POLY, K_FE = _fe_constant(lambda x: (1 - x**2) ** 4, _xx)


@dataclass(frozen=True)
class CompactPoly:
    """Default sampler (path 3). compact=True -> support |x|<1 and 'full' check."""
    K: float = K_FE
    compact: bool = True

    def g2(self, x, s):
        return jnp.where(jnp.abs(x) < 1, _C_POLY**2 * (1 - jnp.minimum(x**2, 1.0)) ** 8, 0.0) / s

    def support(self, x):
        return jnp.abs(x) < 1


@dataclass(frozen=True)
class Lorentzian:
    K: float = C_FR
    kwin: float = 3.0
    compact: bool = False

    def g2(self, x, s):
        return (1 / jnp.pi) / (x**2 + 1) / s

    def support(self, x):
        return jnp.abs(x) <= self.kwin


_xg = np.linspace(-8, 8, 400001)
_C_G, K_GAUSS = _fe_constant(lambda x: np.exp(-x**2 / 2), _xg)


@dataclass(frozen=True)
class Gaussian:
    K: float = K_GAUSS
    kwin: float = 3.0
    compact: bool = False

    def g2(self, x, s):
        return _C_G**2 * jnp.exp(-x**2) / s

    def support(self, x):
        return jnp.abs(x) <= self.kwin


def fewster_eveson_bound(g, t):
    """4D massless scalar, inertial: -(1/16pi^2) int (g'')^2 for samples g(t)."""
    g2 = np.gradient(np.gradient(np.asarray(g), t), t)
    return -np.trapezoid(g2**2, t) / (16 * np.pi**2)


def flanagan_2d_bound(g, t, c_central: float = 1.0):
    """1+1D massless CFT (central charge c): -(c/6pi) int (g')^2."""
    g1 = np.gradient(np.asarray(g), t)
    return -c_central * np.trapezoid(g1**2, t) / (6 * np.pi)


SCALES = jnp.geomspace(0.002, 50.0, 24)


def _weights(tau):
    return jnp.concatenate([jnp.diff(tau)[:1] * 0.5, 0.5 * (tau[2:] - tau[:-2]), jnp.diff(tau)[-1:] * 0.5])


def worldline_Q(tau, rho, ell, eps=0.1, sampler=CompactPoly(), scales=SCALES, ncent=400):
    """Q[s, c] along one worldline sampled at proper times tau (uniform or not)."""
    w = _weights(tau)
    tc = jnp.linspace(tau[0], tau[-1], ncent)
    dt = tc[:, None] - tau[None, :]

    def per_s(s):
        x = dt / s
        avg = sampler.g2(x, s) @ (rho * w)
        lwin = jnp.min(jnp.where(sampler.support(x), ell[None, :], jnp.inf), axis=1)
        ok = s <= eps * lwin
        if sampler.compact:
            ok = ok & (tc - s >= tau[0]) & (tc + s <= tau[-1])
        return jnp.where(ok, jnp.maximum(-avg, 0.0) * s**4 / sampler.K, 0.0)

    return jax.lax.map(per_s, scales)


def local_Q(rho, ell, eps=0.1, K=C_FR):
    """Short-sampling (pointwise) proxy: Q = max(-rho,0) (eps ell)^4 / K."""
    return jnp.maximum(-rho, 0.0) * eps**4 * ell**4 / K


def merit(ell_min, Qmax):
    """Lambda = ell_min / sqrt(Qmax) in Planck lengths (inf if no violation)."""
    return ell_min / jnp.sqrt(Qmax)


def bound_ratio(rho, t, widths, centres, dim: int = 4, c_central: float = 1.0):
    """max over (width, centre) of  int rho g^2 / bound(g)  with Gaussian g
    (path 2 / qet style). >1 would mean a QEI violation; numpy, any sampling of rho(t).
    dim=4: Fewster-Eveson massless scalar; dim=2: Flanagan CFT bound."""
    rho, t = np.asarray(rho), np.asarray(t)
    best = 0.0
    for w in widths:
        for tc in centres:
            g = np.exp(-(t - tc) ** 2 / (2 * w**2))
            b = fewster_eveson_bound(g, t) if dim == 4 else flanagan_2d_bound(g, t, c_central)
            best = max(best, np.trapezoid(rho * g**2, t) / b)
    return best
