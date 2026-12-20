"""Section VII, 'Geodesic observers' (revised): Lambda along actual geodesic observers with
  * the numerator of Sec. II.B, ell_min = inf_p ell_E(p) (Eulerian curvature radius), computed
    on a dense (r, theta) grid with local refinement, and
  * the admissibility test s <= eps * min ell_u checked on EVERY integration step of the closed
    window (plus one step beyond each end), not on decimated samples,
  * window centres at every step and 160 half-widths, so that Q_max and the optimal window are
    resolved; run at two step sizes to show convergence.
Usage: python geodesic_lambda_dense.py [dtau ...]   (default 0.005 0.0025)
Needs jax[cpu] and scipy; about 10-30 minutes on a CPU."""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax, jax.numpy as jnp, numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.signal import fftconvolve
jax.config.update("jax_enable_x64", True)
from ftlkit import pipeline, geodesics, frames, qei
from ftlkit.geometry import curvature
from ftlkit.models import path3_bump as P3

v, EPS, TAU_MAX = 2.0, 0.1, 40.0
y0s = np.linspace(0.0, 4.4, 23)
vel = np.array([[0., 0.], [0.5, 0], [-0.5, 0], [0.9, 0], [-0.9, 0], [0, 0.5], [0.7, 0.6], [-0.7, 0.6]])
X0s, V = pipeline.observer_grid(vel, y0s)
SCALES = np.geomspace(0.004, 10.0, 160)
CPOLY, KFE = qei._C_POLY, qei.K_FE


def worldlines(g, dtau):
    nsteps = int(TAU_MAX / dtau)

    def one(c):
        X0, v3 = c[:4], c[4:]
        U0 = geodesics.flat_frame_u0(v3)
        X, U = geodesics.integrate(g, X0, U0, dtau, nsteps, 1)
        rho, ell = jax.vmap(lambda a, b: pipeline.sample_point(g, a, b))(X, U)
        return rho, ell
    combos = jnp.concatenate([X0s, V], axis=1)
    rho, ell = jax.jit(lambda cs: jax.lax.map(one, cs))(combos)
    return np.asarray(rho), np.asarray(ell)


def scan_Q(rho, ell, dtau):
    """Q over all centres (every step) and SCALES for one worldline; returns best (Q, i, s, lwin)."""
    n = len(rho); best = (0.0, -1, 0.0, 0.0)
    for s in SCALES:
        m = int(np.floor(s / dtau))
        if m < 3 or 2 * m + 2 >= n:
            continue
        x = np.arange(-m, m + 1) * dtau / s
        ker = CPOLY**2 * np.clip(1 - x**2, 0, None) ** 8 / s * dtau        # trapezoid = sum (ends vanish)
        avg = fftconvolve(rho, ker, mode='same')
        lwin = minimum_filter1d(ell, size=2 * m + 3, mode='nearest')     # closed window + one step each side
        Q = np.maximum(-avg, 0) * s**4 / KFE
        ok = (s <= EPS * lwin)
        ok[: m + 1] = False; ok[n - m - 1:] = False                      # support inside the sampled range
        Q = np.where(ok, Q, 0.0)
        i = int(np.argmax(Q))
        if Q[i] > best[0]:
            best = (float(Q[i]), i, float(s), float(lwin[i]))
    return best


def inf_ell_E(params):
    """inf over space of the Eulerian curvature radius (t = 0 slice, axisymmetric about x)."""
    g, fns = P3.metric_fn(params, v)

    def ellE(r, th):
        X = jnp.array([0.0, r * jnp.cos(th), r * jnp.sin(th), 0.0])
        c = curvature(g, X)
        E = P3.tetrad(params, v, X, fns)
        return frames.riemann_frame_norm(c.riemann, E) ** -0.5
    row = jax.vmap(ellE, (None, 0))
    f = jax.jit(lambda rs, ths: jax.lax.map(lambda r: row(r, ths), rs))
    r = np.linspace(0.999, 4.001, 1501); th = np.linspace(0, np.pi, 181)
    L = np.asarray(f(jnp.asarray(r), jnp.asarray(th)))
    i, j = np.unravel_index(np.argmin(L), L.shape)
    r0, t0 = r[i], th[j]
    for k in range(4):                                                    # local refinement
        dr, dt = (r[1] - r[0]) / 4**k, (th[1] - th[0]) / 4**k
        rr = np.clip(np.linspace(r0 - 2 * dr, r0 + 2 * dr, 41), 0.999, 4.001)
        tt = np.clip(np.linspace(t0 - 2 * dt, t0 + 2 * dt, 41), 0, np.pi)
        L2 = np.asarray(f(jnp.asarray(rr), jnp.asarray(tt)))
        a, b = np.unravel_index(np.argmin(L2), L2.shape); r0, t0 = rr[a], tt[b]
    return float(L2.min()), float(r0), float(t0)


def main(dtaus):
    out = {}
    for name, p in [('init', P3.init_params()), ('opt', P3.load_params(os.path.join(HERE, 'data', 'res_rwarp_v2.0_s0.pkl')))]:
        g, _ = P3.metric_fn(p, v)
        lE, rE, thE = inf_ell_E(p)
        out[name] = dict(inf_ellE=lE, at_r=rE, at_theta=thE, runs={})
        print('%s: inf ell_E = %.8f at r=%.5f theta=%.5f' % (name, lE, rE, thE), flush=True)
        for dtau in dtaus:
            t = time.time()
            rho, ell = worldlines(g, dtau)
            bests = [scan_Q(rho[k], ell[k], dtau) for k in range(len(rho))]
            k = int(np.argmax([b[0] for b in bests])); Q, i, s, lw = bests[k]
            res = dict(Qmax=Q, observer=k, vel=vel[k // len(y0s)].tolist(), y0=float(y0s[k % len(y0s)]),
                       tau_c=(i + 1) * dtau, s=s, min_ell_window=lw, s_over_ell=s / lw,
                       Lambda=lE / np.sqrt(Q), Lambda_frame_numerator=float(ell.min()) / np.sqrt(Q),
                       min_ell_u_all=float(ell.min()), seconds=time.time() - t)
            out[name]['runs'][str(dtau)] = res
            print('  dtau=%g: Qmax=%.6e (obs %d, vel %s, y0=%.2f, tau_c=%.4f, s=%.5f, s/minell=%.4f)  '
                  'Lambda = inf ell_E/sqrt(Qmax) = %.2f   [old numerator min ell_u: %.3f]  %.0f s'
                  % (dtau, Q, k, res['vel'], res['y0'], res['tau_c'], s, s / lw, res['Lambda'],
                     res['Lambda_frame_numerator'], res['seconds']), flush=True)
    json.dump(out, open(os.path.join(HERE, 'data', 'geodesic_lambda_dense.json'), 'w'), indent=1)
    return out


if __name__ == '__main__':
    main([float(a) for a in sys.argv[1:]] or [0.005, 0.0025])
