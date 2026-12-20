"""Section VII, 'Geodesic observers' (review 19): finite-search diagnostic Lambda_S.

For the two unit-lapse profiles of Sec. VII (v=2) this script
  1. uses the profile f with exact per-bump primitives (ftlkit/models/path3_bump.py, review 19
     item 04), so that the value of f and the derivative used in the curvature agree;
  2. integrates the 184 geodesics of the search set S0 (8 initial velocities x 23 impact
     parameters, start (0, 6, y0, 0)) and records, for every worldline, the drift of
     g(u,u)+1 and of the Killing energy E = -g(d_t + v d_x, u), non-finite values, and the
     largest Eulerian Lorentz factor (review 19 item 06);
  3. on each worldline evaluates Q(tau_c, s) = [-<rho>_g]_+ s^4 / K_FE  (rho = T(u,u) = G(u,u)/(8 pi)
     the matter energy density along u, negative where the energy is negative, so that Q > 0 measures
     negative energy; it is not the curvature quantity rho of the paper's sigma = K_8 A + ...;
     g the (1-x^2)^4 window normalised to int g^2 = 1) for every
     centre (every step) and (a) 160 geometric half-widths 0.004..10 and (b) the largest
     admissible half-width s*(tau_c) = sup{s : s <= eps * min ell_u over the closed window
     plus one step}, found exactly on the step grid with a range-minimum table
     (review 19 item 03);
  4. refines the best worldline of each profile locally in y0, then in the two velocity
     components, with (b) on every candidate;
  5. scans geodesics that graze the outer edge r = 4 (start at comoving (0, 4-d, 0) with
     Eulerian velocity -0.5 e_x, integrated both ways until they leave the wall), with the
     largest admissible half-width; by Proposition 'Grazing segments' Q grows without bound
     as d -> 0 (review 19 items 01-02).
Lambda_S = inf_p ell_E / sqrt(Q_S) for a stated finite search set S is a diagnostic; it is not
an upper bound on ell_min under Assumption 1 taken over all admissible segments (Q_* = infinity).
Usage: python geodesic_lambda_refine.py [dtau]   (default 0.0025).  About 20-40 min on a CPU.
       python geodesic_lambda_refine.py --selfcheck   (sign checks only, a few seconds; also run by main)
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax, jax.numpy as jnp, numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.signal import fftconvolve
jax.config.update("jax_enable_x64", True)
from ftlkit import pipeline, geodesics, qei
from ftlkit.models import path3_bump as P3
from geodesic_lambda_dense import inf_ell_E

v, EPS = 2.0, 0.1
y0s = np.linspace(0.0, 4.4, 23)
vel = np.array([[0., 0.], [0.5, 0], [-0.5, 0], [0.9, 0], [-0.9, 0], [0, 0.5], [0.7, 0.6], [-0.7, 0.6]])
SCALES = np.geomspace(0.004, 10.0, 160)
CPOLY, KFE = qei._C_POLY, qei.K_FE
KILL = jnp.array([1.0, v, 0.0, 0.0])


def make_runner(g, dtau, tau_max):
    nsteps = int(round(tau_max / dtau))

    def one(c):
        X0, U0 = c[:4], c[4:]
        X, U = geodesics.integrate(g, X0, U0, dtau, nsteps, 1)
        rho, ell = jax.vmap(lambda a, b: pipeline.sample_point(g, a, b, ell_cap=1e12))(X, U)
        gm = jax.vmap(g)(X)
        nrm = jnp.einsum('ia,iab,ib->i', U, gm, U) + 1.0
        E = -jnp.einsum('a,iab,ib->i', KILL, gm, U)
        # Eulerian Lorentz factor -n.u = N u^t, with N^2 = -g_tt + g_ti g_ti (psi = 1 for both profiles)
        lor = U[:, 0] * jnp.sqrt(-gm[:, 0, 0] + jnp.einsum('ij,ij->i', gm[:, 0, 1:], gm[:, 0, 1:]))
        return rho, ell, nrm, E, lor, X
    f = jax.jit(lambda cs: jax.lax.map(one, cs))
    return lambda cs: [np.asarray(a) for a in f(jnp.asarray(cs))]


def u0_flat(v3):
    return np.asarray(geodesics.flat_frame_u0(jnp.asarray(np.r_[v3, 0.0] if len(v3) == 2 else v3)))


class RMQ:
    """Sparse table for range minima of ell (inclusive index ranges)."""
    def __init__(self, a):
        self.t = [np.asarray(a, float)]
        k = 1
        while 2 * k <= len(a):
            p = self.t[-1]; self.t.append(np.minimum(p[:-k], p[k:])); k *= 2

    def __call__(self, lo, hi):
        L = hi - lo + 1
        j = np.floor(np.log2(L)).astype(int)
        out = np.empty(len(lo))
        for jj in np.unique(j):
            m = j == jj; T = self.t[jj]
            out[m] = np.minimum(T[lo[m]], T[hi[m] - (1 << jj) + 1])
        return out


def Q_at(rho, i, s, dtau):
    m = int(np.floor(s / dtau)); x = np.arange(-m, m + 1) * dtau / s
    ker = CPOLY**2 * np.clip(1 - x**2, 0, None) ** 8 / s * dtau
    avg = rho[i - m:i + m + 1] @ ker
    return max(-avg, 0.0) * s**4 / KFE


def scan(rho, ell, dtau, thresh=None):
    """Best (Q, i, s, s/minell, kind) on one worldline over (a) SCALES and (b) s*(i).
    (b) is evaluated at the centres where the grid value is >= thresh (default 0.3 x the
    worldline's own grid best). Since s*(i) < 1.0504 x the next grid half-width below it,
    Q(s*) <~ 1.22 Q(grid) if the window average varies smoothly with the half-width, so thresh = 0.5 x the
    global grid best is used as a heuristic; it is not a guarantee (review 41: the fourth power of the width
    alone does not bound the change of the signed average, and a narrow negative-energy peak between two grid
    half-widths could be missed)."""
    n = len(rho); best = (0.0, -1, 0.0, 0.0, '')
    qgrid = np.zeros(n)
    for s in SCALES:
        m = int(np.floor(s / dtau))
        if m < 3 or 2 * m + 2 >= n:
            continue
        x = np.arange(-m, m + 1) * dtau / s
        ker = CPOLY**2 * np.clip(1 - x**2, 0, None) ** 8 / s * dtau
        avg = fftconvolve(rho, ker, mode='same')
        lwin = minimum_filter1d(ell, size=2 * m + 3, mode='nearest')
        Q = np.maximum(-avg, 0) * s**4 / KFE
        ok = s <= EPS * lwin; ok[:m + 2] = False; ok[n - m - 2:] = False
        Q = np.where(ok, Q, 0.0); qgrid = np.maximum(qgrid, Q)
        i = int(np.argmax(Q))
        if Q[i] > best[0]:
            best = (float(Q[i]), i, float(s), float(s / lwin[i]), 'grid')
    # (b) largest admissible half-width at every candidate centre
    rmq = RMQ(ell)
    th = 0.3 * best[0] if thresh is None else thresh
    if best[0] <= 0 or best[0] * 1.5 < th:
        return best
    idx = np.nonzero(qgrid >= th)[0]
    for i in idx:
        lo_m, hi_m = 3, min(i - 1, n - 2 - i)            # window [i-m-1, i+m+1] inside the data
        if hi_m < lo_m:
            continue
        def adm(m):
            return m * dtau <= EPS * rmq(np.array([i - m - 1]), np.array([i + m + 1]))[0]
        if not adm(lo_m):
            continue
        a, b = lo_m, hi_m
        if adm(b):
            a = b
        else:
            while b - a > 1:
                c = (a + b) // 2
                a, b = (c, b) if adm(c) else (a, c)
        mmin = rmq(np.array([i - a - 1]), np.array([i + a + 1]))[0]
        s = min(EPS * mmin, (a + 1) * dtau * (1 - 1e-12))
        if a == hi_m:                                     # cannot certify beyond the data
            s = min(s, (a + 1) * dtau * (1 - 1e-12))
        q = Q_at(rho, i, s, dtau)
        if q > best[0]:
            best = (q, int(i), float(s), float(s / mmin), 'boundary')
    return best


def search(run, X0s, U0s, dtau, drift_tol=1e-3):
    """Integrate, test each worldline, then scan. Exclusion: non-finite values, |g(u,u)+1| >= drift_tol,
    or |E(tau)-E(0)|/u^t(0) >= drift_tol (E can vanish, e.g. for initial velocity +0.5 e_x at v=2,
    so the drift is measured relative to the initial Lorentz factor)."""
    cs = np.concatenate([X0s, U0s], 1)
    rho, ell, nrm, E, lor, X = run(cs)
    info, grid = [], []
    for k in range(len(cs)):
        fin = bool(np.all(np.isfinite(rho[k])) and np.all(np.isfinite(ell[k])) and np.all(np.isfinite(nrm[k])))
        dn = float(np.nanmax(np.abs(nrm[k]))) if fin else float('inf')
        dE = float(np.nanmax(np.abs(E[k] - E[k][0])) / abs(U0s[k][0])) if fin else float('inf')
        ok = fin and dn < drift_tol and dE < drift_tol
        info.append((fin, dn, dE, ok, float(np.nanmax(lor[k]))))
        grid.append(scan(rho[k], ell[k], dtau, thresh=float('inf'))[0] if ok else 0.0)
    G = max(grid)
    res = []
    for k in range(len(cs)):
        fin, dn, dE, ok, ml = info[k]
        b = scan(rho[k], ell[k], dtau, thresh=0.5 * G) if ok else (0.0, -1, 0.0, 0.0, 'excluded')
        res.append(dict(Q=b[0], i=b[1], tau_c=(b[1] + 1) * dtau, s=b[2], s_over_minell=b[3], kind=b[4],
                        norm_drift=dn, energy_drift=dE, finite=fin, included=ok, max_lorentz=ml))
    return res


def launch(y0, v3):
    return np.array([0.0, 6.0, y0, 0.0]), u0_flat(np.asarray(v3, float))


def grazing(g, fns, dtau, ds, lE):
    """Geodesics through comoving (0, 4-d, 0) at t=0 with Eulerian velocity -0.5 e_x."""
    f = fns[0]; out = []
    run = make_runner(g, dtau, 1.0)
    for d in ds:
        X0 = np.array([0.0, 0.0, 4.0 - d, 0.0])
        fr = float(f(jnp.asarray(4.0 - d)))
        T, Pm = 2 / np.sqrt(3), -1 / np.sqrt(3)
        U0 = T * np.array([1.0, v * fr, 0, 0]) + Pm * np.array([0, 1.0, 0, 0])   # N = 1, psi = 1
        fw = run(np.concatenate([X0, U0])[None]); bw = run(np.concatenate([X0, -U0])[None])
        rf, lf, nf = fw[0][0], fw[1][0], fw[2][0]; rb, lb, nb = bw[0][0], bw[1][0], bw[2][0]
        rho0, ell0 = pipeline.sample_point(g, jnp.asarray(X0), jnp.asarray(U0), ell_cap=1e12)
        rho = np.r_[rb[::-1], float(rho0), rf]; ell = np.r_[lb[::-1], float(ell0), lf]
        tau = np.arange(-len(rb), len(rf) + 1) * dtau
        Xf, Xb = fw[5][0], bw[5][0]
        rr = lambda X: np.hypot(X[:, 1] - v * X[:, 0], X[:, 2])
        left_f, left_b = bool(rr(Xf)[-1] > 4.0), bool(rr(Xb)[-1] > 4.0)
        lmin = float(ell.min()); s = EPS * lmin * (1 - 1e-12)
        x = tau / s; ker = CPOLY**2 * np.clip(1 - x**2, 0, None) ** 8 / s * dtau
        Q = max(-(rho @ ker), 0.0) * s**4 / KFE
        out.append(dict(d=float(d), s=s, Q=Q, Lambda=lE / np.sqrt(Q) if Q > 0 else None, int_rho=float(rho.sum() * dtau),
                        left_wall_both_ways=left_f and left_b, norm_drift=float(max(np.abs(nf).max(), np.abs(nb).max()))))
        print('   graze d=%.4f: s=%.4g Q=%.4g Lambda_win=%s  (left wall: %s, drift %.1e)' %
              (d, s, Q, '%.4g' % out[-1]['Lambda'] if Q > 0 else '-', left_f and left_b, out[-1]['norm_drift']), flush=True)
    return out


def self_check(p, g, fns, rE, dtau=0.0025):
    """Sign checks (review 45 item 9): (i) a constant negative density gives Q > 0 and a constant
    positive density gives Q = 0, both in Q_at and in scan; (ii) the density returned by
    pipeline.sample_point for the Eulerian observer on the equator of the wall (x = 0, r = rE) equals
    the analytic T(n,n) = -v^2 f'(r)^2 / (32 pi) (N = psi = 1), which is negative."""
    n = 4001; ell = np.full(n, 1e6); i = n // 2
    for c, sgn in ((-1.0, 1), (1.0, 0)):
        rho = np.full(n, c)
        q1 = Q_at(rho, i, 1.0, dtau); q2 = scan(rho, ell, dtau, thresh=float('inf'))[0]
        assert (q1 > 0 and q2 > 0) if sgn else (q1 == 0 and q2 == 0), (c, q1, q2)
    X = jnp.array([0.0, 0.0, rE, 0.0])
    nvec = P3.tetrad(p, v, X, fns)[0]
    rho0 = float(pipeline.sample_point(g, X, nvec, ell_cap=1e12)[0])
    fp = float(jax.grad(fns[0])(jnp.asarray(rE)))
    ana = -v**2 * fp**2 / (32 * np.pi)
    assert ana < 0 and abs(rho0 - ana) <= 1e-8 * abs(ana) + 1e-14, (rho0, ana)
    print('  self-check: constant rho=-1 -> Q>0, rho=+1 -> Q=0; Eulerian T(n,n) at (0,0,%.5f,0) = %.10e '
          '(analytic %.10e)' % (rE, rho0, ana), flush=True)


def main(dtau, only_check=False):
    out = dict(dtau=dtau, eps=EPS, note=__doc__.split('\n')[0])
    for name, p in [('init', P3.init_params()), ('opt', P3.load_params(os.path.join(HERE, 'data', 'res_rwarp_v2.0_s0.pkl')))]:
        t0 = time.time()
        g, fns = P3.metric_fn(p, v)
        lE, rE, thE = inf_ell_E(p)
        self_check(p, g, fns, rE)
        if only_check:
            continue
        w = np.asarray(jax.nn.softplus(p['fw']) + 1e-6)
        o = out[name] = dict(inf_ellE=lE, at_r=rE, at_theta=thE, weights=w.tolist())
        print('%s: inf ell_E = %.8f at r=%.5f theta=%.5f' % (name, lE, rE, thE), flush=True)
        # 1. search set S0
        run = make_runner(g, dtau, 40.0)
        L = [launch(y, vv) for vv in vel for y in y0s]
        res = search(run, np.array([a for a, b in L]), np.array([b for a, b in L]), dtau)
        k = int(np.argmax([r['Q'] for r in res])); r = res[k]
        o['S0'] = dict(best=dict(r, observer=k, vel=vel[k // len(y0s)].tolist(), y0=float(y0s[k % len(y0s)]),
                                 Lambda_S=lE / np.sqrt(r['Q'])),
                       excluded=int(sum(not q['included'] for q in res)),
                       max_norm_drift_included=max(q['norm_drift'] for q in res if q['included']),
                       max_energy_drift_included=max(q['energy_drift'] for q in res if q['included']),
                       max_lorentz_all=max(q['max_lorentz'] for q in res),
                       min_max_lorentz_excluded=min([q['max_lorentz'] for q in res if not q['included']] or [None]),
                       max_max_lorentz_included=max(q['max_lorentz'] for q in res if q['included']))
        print('  S0: Q=%.6e obs %d vel %s y0=%.2f tau_c=%.4f s=%.5f s/minell=%.5f (%s)  Lambda_S=%.2f; excluded %d; drift %.1e/%.1e  [%.0f s]'
              % (r['Q'], k, o['S0']['best']['vel'], o['S0']['best']['y0'], r['tau_c'], r['s'], r['s_over_minell'], r['kind'],
                 o['S0']['best']['Lambda_S'], o['S0']['excluded'], o['S0']['max_norm_drift_included'],
                 o['S0']['max_energy_drift_included'], time.time() - t0), flush=True)
        # step-size check of the best S0 worldline at dtau/2
        X0, U0 = launch(o['S0']['best']['y0'], o['S0']['best']['vel'])
        rh = search(make_runner(g, dtau / 2, max(8.0, r['tau_c'] + 3.0)), X0[None], U0[None], dtau / 2)[0]
        o['S0']['half_step'] = dict(rh, Lambda_S=lE / np.sqrt(rh['Q']))
        print('  S0 best worldline at dtau/2: Q=%.6e tau_c=%.5f s=%.5f Lambda_S=%.3f' % (rh['Q'], rh['tau_c'], rh['s'], lE / np.sqrt(rh['Q'])), flush=True)
        # 2. local refinement of the best worldline (coordinate-wise, two sweeps)
        y, vv = o['S0']['best']['y0'], np.array(o['S0']['best']['vel'])
        bestQ = r['Q']; bestrec = dict(r, y0=y, vel=vv.tolist())
        runr = make_runner(g, dtau, max(8.0, r['tau_c'] + 3.0))
        for sweep, (hy, hv) in enumerate([(0.1, 0.1), (0.02, 0.02)]):
            for coord in ('y0', 'vx', 'vy'):
                if coord == 'y0':
                    cands = [(yy, vv) for yy in y + hy * np.linspace(-1, 1, 11)]
                else:
                    j = 0 if coord == 'vx' else 1
                    cands = []
                    for dv in hv * np.linspace(-1, 1, 11):
                        v2 = vv.copy(); v2[j] += dv
                        if v2 @ v2 < 0.95**2:
                            cands.append((y, v2))
                L = [launch(a, b) for a, b in cands]
                rr = search(runr, np.array([a for a, b in L]), np.array([b for a, b in L]), dtau)
                kk = int(np.argmax([q['Q'] for q in rr]))
                if rr[kk]['Q'] > bestQ:
                    bestQ = rr[kk]['Q']; y, vv = cands[kk][0], np.array(cands[kk][1])
                    bestrec = dict(rr[kk], y0=float(y), vel=vv.tolist())
            print('  refine sweep %d: Q=%.6e y0=%.4f vel=%s tau_c=%.4f s=%.5f s/minell=%.5f Lambda_S=%.2f' %
                  (sweep, bestQ, y, np.round(vv, 4).tolist(), bestrec['tau_c'], bestrec['s'], bestrec['s_over_minell'],
                   lE / np.sqrt(bestQ)), flush=True)
        o['refined'] = dict(bestrec, Lambda_S=lE / np.sqrt(bestQ))
        # 3. grazing geodesics
        o['grazing'] = grazing(g, fns, dtau / 2, [0.05, 0.03, 0.02, 0.015, 0.0125, 0.01, 0.0075], lE)
        o['seconds'] = time.time() - t0
    if only_check:                                        # do not overwrite the stored results
        return out
    json.dump(out, open(os.path.join(HERE, 'data', 'geodesic_lambda_refine.json'), 'w'), indent=1, default=float)
    return out


if __name__ == '__main__':
    if '--selfcheck' in sys.argv:
        main(0.0025, only_check=True)
    else:
        main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.0025)
