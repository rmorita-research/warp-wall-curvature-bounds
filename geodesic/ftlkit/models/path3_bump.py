"""Path-3 warp family (ported verbatim from path3/code/qeiopt.py).

ds^2 = -N^2 dt^2 + psi^4 delta_ij (dx^i - beta^i dt)(dx^j - beta^j dt), beta = -v f(r_s) e_x
f, ln N, ln psi = sums of K=10 compact bumps on [1, R_OUT]; f monotone, f=1 inside r<1.
params = dict(fw, a0, a, b0, b); init_params() = all zeros (Alcubierre-like start).
"""
import pickle

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

R_OUT = 4.0
K = 10  # number of bumps per profile
CENTERS = jnp.linspace(1.0, R_OUT, K + 2)[1:-1]
HW = 1.2 * (R_OUT - 1.0) / (K + 1)  # bump half-width


def bump(r, c, h):
    u = (r - c) / h
    inside = jnp.abs(u) < 1.0
    us = jnp.where(inside, u, 0.0)
    return jnp.where(inside, jnp.exp(1.0 - 1.0 / (1.0 - us**2)), 0.0)


def _support_bumps(r):
    """Bumps clipped to [1, R_OUT] so every profile is constant outside."""
    h = jnp.minimum(HW, jnp.minimum(CENTERS - 1.0, R_OUT - CENTERS))
    return jax.vmap(bump, in_axes=(None, 0, 0))(r, CENTERS, h)


_XG, _WG = (jnp.asarray(z) for z in np.polynomial.legendre.leggauss(96))
_H = jnp.minimum(HW, jnp.minimum(CENTERS - 1.0, R_OUT - CENTERS))


def _bnorm(u):
    inside = jnp.abs(u) < 1.0
    us = jnp.where(inside, u, 0.0)
    return jnp.where(inside, jnp.exp(1.0 - 1.0 / (1.0 - us**2)), 0.0)


def _bump_primitives(r):
    """P_k(r) = int_{c_k-h_k}^{r} bump_k, each by 96-point Gauss-Legendre on the bump's own
    support [c_k-h_k, min(r, c_k+h_k)] (abs. error ~5e-15 per unit integral), so that the value
    of f and its prescribed derivative -B(r).w/norm agree to rounding error (review 19, item 04;
    the earlier version integrated B over [1, r] with one 96-point rule, error ~5e-4)."""
    um = jnp.clip((r - CENTERS) / _H, -1.0, 1.0)
    mid, half = 0.5 * (um - 1.0), 0.5 * (um + 1.0)
    vals = _bnorm(mid[:, None] + half[:, None] * _XG[None, :])
    return _H * half * (vals @ _WG)


_I_BUMP = _bump_primitives(jnp.asarray(R_OUT + 1.0))   # full integrals h_k * int_{-1}^{1} b


def _f_norm(w):
    return _I_BUMP @ w


def _f_quad(r, w):
    rr = jnp.clip(r, 1.0, R_OUT)
    return 1.0 - (_bump_primitives(rr) @ w) / _f_norm(w)


@jax.custom_jvp
def f_shape(r, w):
    """Monotone shape function f: 1 at r<=1, 0 at r>=R_OUT, f' = -B(r).w/norm."""
    return _f_quad(r, w)


@f_shape.defjvp
def _f_shape_jvp(primals, tangents):
    r, w = primals
    dr, dw = tangents
    rr = jnp.clip(r, 1.0, R_OUT)
    dfdr = -(_support_bumps(rr) @ w) / _f_norm(w)
    _, dfw = jax.jvp(lambda ww: _f_quad(r, ww), (w,), (dw,))
    return f_shape(r, w), dfdr * dr + dfw


def make_profile_fns(params):
    w = jax.nn.softplus(params["fw"]) + 1e-6

    def f(r):
        return f_shape(r, w)

    def lnN(r):
        return params["a0"] * f(r) + _support_bumps(r) @ params["a"]

    def lnpsi(r):
        return params["b0"] * f(r) + _support_bumps(r) @ params["b"]

    return f, lnN, lnpsi


def metric_fn(params, v):
    f, lnN, lnpsi = make_profile_fns(params)

    def g(X):
        t, x, y, z = X
        r = jnp.sqrt((x - v * t) ** 2 + y**2 + z**2 + 1e-30)
        N = jnp.exp(lnN(r))
        p4 = jnp.exp(4.0 * lnpsi(r))
        beta = jnp.array([-v * f(r), 0.0, 0.0])
        gam = p4 * jnp.eye(3)
        bl = gam @ beta
        gtt = -N**2 + beta @ bl
        top = jnp.concatenate([gtt[None], bl])
        rest = jnp.concatenate([bl[:, None], gam], axis=1)
        return jnp.concatenate([top[None, :], rest], axis=0)

    return g, (f, lnN, lnpsi)


def tetrad(params, v, X, fns):
    """ADM orthonormal tetrad (n, e1, e2, e3) as rows of contravariant vectors."""
    f, lnN, lnpsi = fns
    t, x, y, z = X
    r = jnp.sqrt((x - v * t) ** 2 + y**2 + z**2 + 1e-30)
    N = jnp.exp(lnN(r))
    ps2 = jnp.exp(2.0 * lnpsi(r))
    beta = jnp.array([-v * f(r), 0.0, 0.0])
    n = jnp.concatenate([jnp.ones(1) / N, -beta / N])
    es = jnp.concatenate([jnp.zeros((3, 1)), jnp.eye(3) / ps2], axis=1)
    return jnp.concatenate([n[None], es], axis=0)


def init_params(kind="alcubierre"):
    p = dict(fw=jnp.zeros(K), a0=jnp.array(0.0), a=jnp.zeros(K), b0=jnp.array(0.0), b=jnp.zeros(K))
    return p


def load_params(path):
    """Load a path3 result pickle (res_*.pkl) -> params dict of jnp arrays."""
    q = pickle.load(open(path, "rb"))["p"]
    return {k: jnp.asarray(x) for k, x in q.items()}


def eulerian_frame(params, v, X):
    """Eulerian tetrad (rows), same as path3 tetrad()."""
    _, fns = metric_fn(params, v)
    return tetrad(params, v, X, fns)
