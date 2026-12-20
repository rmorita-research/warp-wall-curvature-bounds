"""1+1D helpers (path 5 type models).

Conformal gauge ds^2 = -e^{2 rho} dx^+ dx^-, N conformal scalars, kappa = N/12.
Polyakov (conformal-anomaly) stress tensor in a state labelled by t_pm(x^pm):
    <T_{++}> = -kappa [ (d_+ rho)^2 - d_+^2 rho + t_+(x^+) ]   (same for -)
(sign convention of path5-rst/rst.py with rho -> phi-type variables; check before reuse).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


def polyakov_Tpp(rho, kappa, t_plus=lambda xp: 0.0):
    """rho(xp, xm) -> scalar. Returns T_{++}(xp, xm)."""
    d1 = jax.grad(rho, argnums=0)
    d2 = jax.grad(d1, argnums=0)
    return lambda xp, xm: -kappa * (d1(xp, xm) ** 2 - d2(xp, xm) + t_plus(xp))


def null_line_integral(F, xs):
    """Trapezoid int F(x) dx along a null line sampled at xs."""
    v = jax.vmap(F)(xs)
    return jnp.trapezoid(v, xs)


def schwarzian_T(h, x, c_central: float = 1.0):
    """2D CFT state from conformal map F with F' = e^h: T = -(c/24pi){F,x},
    {F,x} = h'' - h'^2/2 (numpy, path 4 style)."""
    import numpy as np
    hp = np.gradient(h, x); hpp = np.gradient(hp, x)
    return -(c_central / (24 * np.pi)) * (hpp - 0.5 * hp**2)
