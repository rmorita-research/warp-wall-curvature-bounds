"""Pointwise Lambda_pt (theorem conventions: penalty e^{-8 zeta}, all boosts) for the two profiles of the
geodesic computation (Sec. VII), to compare with the geodesic Lambda of geodesic_lambda_dense.py.
Usage: python geodesic_pointwise_compare.py   (jax[cpu]; a few minutes)"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
from ftlkit import frames
from ftlkit.geometry import curvature
from ftlkit.models import path3_bump as P3
v, K = 2.0, 459/(112*np.pi**2)
# directions (Fibonacci sphere) and rapidities
nd = 400; k = np.arange(nd) + 0.5; th = np.arccos(1 - 2*k/nd); ph = np.pi*(1 + 5**0.5)*k
DIRS = np.stack([np.cos(th), np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph)], 1)
ZS = np.linspace(0.0, 2.0, 201)
def run(params):
    g, fns = P3.metric_fn(params, v)
    def comps(r, t):
        X = jnp.array([0.0, r*jnp.cos(t), r*jnp.sin(t), 0.0])
        c = curvature(g, X); E = P3.tetrad(params, v, X, fns)
        G = 8*jnp.pi*frames.components(c.stress_energy, E)
        return G, frames.riemann_frame_norm(c.riemann, E)
    row = jax.vmap(comps, (None, 0))
    f = jax.jit(lambda rs, ts: jax.lax.map(lambda r: row(r, ts), rs))
    rs = np.linspace(1.0, 4.0, 601); ts = np.linspace(0, np.pi, 121)
    G, Rn = f(jnp.asarray(rs), jnp.asarray(ts)); G = np.asarray(G).reshape(-1, 4, 4); Rn = np.asarray(Rn).ravel()
    keep = Rn > 1e-6*Rn.max(); G, Rn = G[keep], Rn[keep]
    ch, sh = np.cosh(ZS), np.sinh(ZS)
    G00 = G[:, 0, 0]; G0e = np.einsum('pi,di->pd', G[:, 0, 1:], DIRS); Gee = np.einsum('pij,di,dj->pd', G[:, 1:, 1:], DIRS, DIRS)
    best = 0.0
    for a, b, z in zip(ch, sh, ZS):
        val = -(a*a*G00[:, None] + 2*a*b*G0e + b*b*Gee)*np.exp(-8*z)/Rn[:, None]
        best = max(best, float(val.max()))
    return best, 0.1**-2*np.sqrt(8*np.pi*K/best)
out = {}
for name, p in [('init', P3.init_params()), ('opt', P3.load_params(os.path.join(HERE, 'data', 'res_rwarp_v2.0_s0.pkl')))]:
    eta, Lpt = run(p); out[name] = dict(eta_tilde=eta, Lambda_pt=Lpt)
    print('%s: eta_tilde (sampled) = %.5f  Lambda_pt = %.1f' % (name, eta, Lpt), flush=True)
json.dump(out, open(os.path.join(HERE, 'data', 'geodesic_pointwise_compare.json'), 'w'), indent=1)
