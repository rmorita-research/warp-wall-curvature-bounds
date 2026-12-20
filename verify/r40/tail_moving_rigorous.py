# Corollary 5(a) for a lapse that moves with the bubble (v > 0): computer-assisted bound at the equatorial point.
# Units r(p) = 1, c = sigma*u, u = |c|/r(p) = 1/x in [0, 1/2]. Comoving metric (eq:comovtail); in (t,x,y,z) the slices are flat,
# shift 0, N = 1 + c/|(x - v t, y, z)|. Observer at p = (0,1,0) (equator), tanh(zeta) = 1/4, boosted along e = e_y (c>0, radial)
# or e = e_z (c<0, tangential). All bounds are rigorous (mpmath.iv, outward rounding):
#  (1) a priori region: rapidity w.r.t. Eulerian observers zeta' <= zM  (|d zeta'/d tau| <= cosh(zeta') |grad ln N|),
#      comoving velocity w = U_sp - v tdot e_x with |w(tau) - w0| <= Ac |tau|, so |xi(tau) - xi0 - w0 tau| <= Ac tau^2/2;
#  (2) on each piece of the segment: r_min, the boosted Riemann norm (closed form P, max over |U_sp| <= sinh zM), and
#      C2 = sup |T(U,U,U,U)| ell_E(p)^4 with T = covariant Hessian of G (verify/r40/derive_T.py), |U^0| <= cosh zM, |U^i| <= sinh zM;
#  (3) Lemma 1: eps = tau0/ell_u(p) <= 0.108 kappa_adm, r_min >= 1/1.06, ell_E(p) <= eps^-2 sqrt(8 pi K/(eta0 - C2 eps^2/38)).
# Output: for boxes in (u, v), a verified bound on ell_E(p)/x. Usage: python tail_moving_rigorous.py [vmax] [nv]  (search for tau0)
#         python tail_moving_rigorous.py --recheck [result_10.pkl]   (re-verify with stored tau0; exit code 1 on any failure)
import os, sys, pickle, itertools as it, numpy as np, sympy as sp
from mpmath import iv, mpf
from multiprocessing import Pool
iv.dps = 25
here = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.join(here, '..', '..'))
T, Gf = pickle.load(open('verify/r40/T.pkl', 'rb'))
u = sp.Symbol('u', nonnegative=True); sg = sp.Symbol('sg')
jsyms = sorted({s for e in T.values() for s in e.free_symbols}, key=lambda s: s.name)
Jmap = {s: (sp.Symbol('J0') if s.name == 'N0' else sp.Symbol('J_' + s.name[2:])) for s in jsyms}
def scale(e):
    num, den = sp.fraction(sp.together(e))
    sub = {s: (1 + sg*u*Jmap[s]) if s.name == 'N0' else sg*u*Jmap[s] for s in jsyms}
    num = sp.expand(num.subs(sub)); den = den.subs(sub)
    assert sp.expand(num.subs(u, 0)) == 0
    return sp.expand(num/u)/den
CACHE = 'verify/r40/Tu.pkl'
RECHECK = len(sys.argv) > 1 and sys.argv[1] == '--recheck'
if os.path.exists(CACHE) and not RECHECK: keys, Tu = pickle.load(open(CACHE, 'rb'))
else:
    # in the proof mode (--recheck) the u-scaled expressions are always regenerated from the symbolic T.pkl
    # (including the check that every numerator vanishes at u = 0), and a cache, if present, must agree exactly
    keys = [k for k in T if T[k] != 0]; Tu = [scale(T[k]) for k in keys]
    if RECHECK and os.path.exists(CACHE):
        ck, cT = pickle.load(open(CACHE, 'rb'))
        same = (list(ck) == list(keys)) and all(sp.expand(sp.together(a - b)) == 0 for a, b in zip(cT, Tu))
        print('cache Tu.pkl agrees with expressions regenerated from T.pkl:', 'YES' if same else 'NO', flush=True)
        if not same: sys.exit(3)
    if not RECHECK: pickle.dump((keys, Tu), open(CACHE, 'wb'))
Jsyms = sorted({s for e in Tu for s in e.free_symbols if s.name.startswith('J')}, key=lambda s: s.name)
argsyms = [u, sg] + Jsyms
Tu_iv = sp.lambdify(argsyms, Tu, 'mpmath'); Tu_np = sp.lambdify(argsyms, Tu, 'numpy')
# spatial derivatives of 1/R
xi, y, z = sp.symbols('xi y z', real=True); Rinv = 1/sp.sqrt(xi**2 + y**2 + z**2)
D = {}
for a in range(6):
    for b in range(5):
        for c in range(5):
            if a + b + c <= 4: 
                e = sp.diff(Rinv, xi, a, y, b, z, c) if a + b + c else Rinv
                D[(a, b, c)] = e
D_iv = {k: sp.lambdify((xi, y, z), e, modules=[{'sqrt': iv.sqrt}, 'mpmath']) for k, e in D.items()}
D_np = {k: sp.lambdify((xi, y, z), e, 'numpy') for k, e in D.items()}
def jets(box, v, mode):
    out = []
    for s in Jsyms:
        idx = '' if s.name == 'J0' else s.name[2:]
        k = idx.count('t'); a = idx.count('x') + k; b = idx.count('y'); c = idx.count('z')
        d = (D_iv if mode == 'iv' else D_np)[(a, b, c)](*box)
        out.append(((-v)**k)*d if k else d)
    return out
z0 = np.arctanh(0.25)
K = 459/(112*np.pi**2); K8 = 3125/27
def P(a, b): return 8*(4*a*a - 4*a*b + 4*a + 10*b*b + 10*b + 3)
def absup(x): return max(abs(x.a), abs(x.b)) if hasattr(x, 'a') else abs(x)
def lo(x): return x.a if hasattr(x, 'a') else x
def hi(x): return x.b if hasattr(x, 'b') else x
def fdown(x):
    """binary64 lower bound of an mpf / interval lower end (outward rounding)."""
    x = lo(x); f = float(x)
    return f if mpf(f) <= x else float(np.nextafter(f, -np.inf))
def fup(x):
    """binary64 upper bound of an mpf / interval upper end (outward rounding)."""
    x = hi(x); f = float(x)
    return f if mpf(f) >= x else float(np.nextafter(f, np.inf))
A_CONST, B_CONST, U_STAR = 17600, 990, 0.07     # paper: ell_E <= (1+v^2) max(1.76e4, 990 x)
def evaluate(U, V, sigma, tau0, npieces=8, mode='iv'):
    """U, V: (lo, hi) for u and v. Returns dict with verified quantities (mode='iv') or floats (mode='np' at midpoints)."""
    if mode == 'iv':
        u_ = iv.mpf([U[0], U[1]]); v_ = iv.mpf([V[0], V[1]]); s0 = 1/iv.sqrt(15); c0 = 4/iv.sqrt(15)
        t0 = iv.mpf(tau0); sqrt = iv.sqrt
        cosh = lambda q: (iv.exp(q) + iv.exp(-q))/2; sinh = lambda q: (iv.exp(q) - iv.exp(-q))/2
        zeta = iv.log(iv.mpf(5)/3)/2
    else:
        u_ = (U[0]+U[1])/2; v_ = (V[0]+V[1])/2; s0 = np.sinh(z0); c0 = np.cosh(z0); t0 = tau0
        sqrt, cosh, sinh = np.sqrt, np.cosh, np.sinh; zeta = z0
    N0 = 1 + sigma*u_
    e = (0, 1, 0) if sigma > 0 else (0, 0, 1)
    w0 = [s0*e[0] - v_*c0/N0, s0*e[1], s0*e[2]]
    # bootstrap on the global region: box = p + w0*[-t0, t0] + [-dg, dg]
    dg = 0.002; zM = zeta + 0.003
    for it_ in range(30):
        tt = iv.mpf([-1, 1])*t0 if mode == 'iv' else None
        if mode == 'iv':
            box = [w0[0]*tt + iv.mpf([-dg, dg]), 1 + w0[1]*tt + iv.mpf([-dg, dg]), w0[2]*tt + iv.mpf([-dg, dg])]
            R2 = box[0]**2 + box[1]**2 + box[2]**2; Rmin = sqrt(iv.mpf(lo(R2)))
            Rmin = iv.mpf(lo(Rmin))
        else:
            ext = [abs(w0[0])*t0 + dg, abs(w0[1])*t0 + dg, abs(w0[2])*t0 + dg]
            Rmin = max(1 - ext[1], 1e-9)
        gmax = u_/Rmin**2
        Nmin = (1 + 0*u_) if sigma > 0 else 1 - u_/Rmin
        if mode == 'iv' and lo(Nmin) <= 0: return dict(fail='N')
        amax = gmax/Nmin
        zM_new = zeta + t0*cosh(zM)*amax
        WM = sinh(zM) + v_*cosh(zM)/Nmin
        Ac = gmax*cosh(zM)**2/Nmin + v_*(sinh(zM)*cosh(zM)*amax/Nmin + cosh(zM)*gmax*WM/Nmin**2)
        dg_new = Ac*t0**2/2
        okz = hi(zM_new) <= hi(zM); okd = hi(dg_new) <= dg
        if okz and okd: break
        zM = (hi(zM_new) if mode == 'iv' else zM_new)*1.02 + 1e-6; dg = max(dg, hi(dg_new)*1.05 + 1e-9)
        if mode == 'iv': zM = iv.mpf(zM)
    else:
        return dict(fail='bootstrap')
    if mode == 'iv': zMs = iv.mpf(hi(zM))
    else: zMs = zM
    shM = sinh(zMs); chM = cosh(zMs)
    # pieces
    Smax = 0; rmin = 10; Pmax = P(0, shM**2*1)  # P max over a+b <= S^2 is at (0, S^2) for small S (convex, check vertices)
    Pv = [P(0, 0), P(shM**2, 0), P(0, shM**2)]
    Pmax = max(hi(p) for p in Pv) if mode == 'iv' else max(Pv)
    riem_max = 0
    for k in range(npieces):
        if mode == 'iv':
            # piece endpoints enclosed in intervals; consecutive pieces overlap, so [-tau0, tau0] is covered
            ea = -t0 + 2*t0*k/npieces; eb = -t0 + 2*t0*(k+1)/npieces
            tt = iv.mpf([lo(ea), hi(eb)]); dl = Ac*tt**2/2; dli = iv.mpf([-hi(dl), hi(dl)])
        else:
            a_, b_ = -tau0 + 2*tau0*k/npieces, -tau0 + 2*tau0*(k+1)/npieces
        if mode == 'iv':
            box = [w0[0]*tt + dli, 1 + w0[1]*tt + dli, w0[2]*tt + dli]
            R2 = box[0]**2 + box[1]**2 + box[2]**2
            rk = sqrt(iv.mpf(lo(R2)))
            r_lo = lo(rk)
        else:
            tm = (a_+b_)/2; box = [w0[0]*tm, 1 + w0[1]*tm, w0[2]*tm]; r_lo = float(np.sqrt(box[0]**2+box[1]**2+box[2]**2))
        rmin = min(rmin, r_lo)
        J = jets(box, v_, mode)
        vals = (Tu_iv if mode == 'iv' else Tu_np)(u_, sigma, *J)
        m = [chM, shM, shM, shM]
        S = 0
        for key, val in zip(keys, vals):
            a, b, c, d = key
            if mode == 'iv': S = S + iv.mpf(absup(val))*iv.mpf(absup(m[a]*m[b]*m[c]*m[d]))
            else: S = S + absup(val)*absup(m[a]*m[b]*m[c]*m[d])
        Smax = max(Smax, hi(S) if mode == 'iv' else S)
        Nk = (1 + 0*u_) if sigma > 0 else 1 - u_/r_lo
        riem = (1/iv.mpf(lo(Nk))/iv.mpf(r_lo)**3) if mode == 'iv' else 1/Nk/r_lo**3   # times u*sqrt(P)
        riem_max = max(riem_max, hi(riem) if mode == 'iv' else riem)
    P0 = P(s0**2, 0) if sigma > 0 else P(0, s0**2)
    # kappa_adm >= sqrt( (sqrt(P0)/N0) / (sqrt(Pmax)*riem_max) )
    kappa = sqrt((sqrt(P0)/N0)/(sqrt(iv.mpf(Pmax) if mode == 'iv' else Pmax)*riem_max))
    eps = t0*sqrt(u_*sqrt(P0)/N0)
    eta0 = 1/(np.sqrt(6)*K8) if sigma > 0 else 1/(2*np.sqrt(6)*K8)
    if mode == 'iv': eta0 = 1/(iv.sqrt(6)*iv.mpf(3125)/27) if sigma > 0 else 1/(2*iv.sqrt(6)*iv.mpf(3125)/27)
    # C2 eps^2/38 = (S/u) * N0^2/24 * t0^2*sqrt(P0)/N0 / 38   (ell_E(p)^4 = N0^2/(24 u^2))
    c2e = Smax*N0*t0**2*sqrt(P0)/(24*38)
    eff = eta0 - c2e
    Kp = 459/(112*iv.pi**2) if mode == 'iv' else K
    if (hi(c2e) if mode == 'iv' else c2e) > 0.9*(lo(eta0) if mode == 'iv' else eta0): return dict(fail='C2', c2e_rel=float(hi(c2e/eta0)))
    ell_over_x = N0/(t0**2*sqrt(P0))*sqrt(8*(iv.pi if mode == 'iv' else np.pi)*Kp/eff)
    ok_adm = hi(eps) <= lo(iv.mpf('0.108')*kappa) if mode == 'iv' else eps <= 0.108*kappa
    ok_r = rmin >= 1/1.06 if mode != 'iv' else rmin >= hi(iv.mpf(100)/106)
    return dict(zM=hi(zMs) if mode == 'iv' else zMs, rmin=rmin, kappa=lo(kappa) if mode == 'iv' else kappa,
                eps=hi(eps) if mode == 'iv' else eps, c2e_rel=hi(c2e/eta0) if mode == 'iv' else c2e/eta0,
                ellx=hi(ell_over_x) if mode == 'iv' else ell_over_x, ok=bool(ok_adm and ok_r),
                ok_r=bool(ok_r), ok_adm=bool(ok_adm), ok_c2=bool((hi(c2e/eta0) <= lo(iv.mpf(78)/100)) if mode == 'iv' else (c2e/eta0 <= 0.78)))
def verify_box(args):
    """Scan tau0 on a geometric grid with the rigorous evaluation and keep the best verified bound."""
    U, V, sigma = args
    best = None
    for tau0 in np.geomspace(0.004, 0.3, 22):
        r = evaluate(U, V, sigma, float(tau0), mode='iv')
        if r and r.get('ok') and (best is None or r['ellx'] < best[1]['ellx']): best = (float(tau0), r)
    if best is None: return (U, V, sigma, None, None)
    return (U, V, sigma, best[0], to_floats(best[1]))
def to_floats(rr):
    """Convert verified quantities to binary64 with outward rounding (lower bounds down, upper bounds up)."""
    r = {}
    for k, x in rr.items():
        if isinstance(x, bool): r[k] = x
        elif k in ('kappa', 'rmin'): r[k] = fdown(x)
        else: r[k] = fup(x)
    return r
def final_bound_ok(U, V, ellx_hi):
    """ell_E/x <= (1+v^2) max(A u, B) for all (u, v) in the box; worst case at u = U[0], v = V[0]."""
    rhs = (1 + iv.mpf(V[0])**2)*iv.mpf(max(lo(iv.mpf(A_CONST)*iv.mpf(U[0])), B_CONST))
    return hi(ellx_hi) <= lo(rhs), fup(iv.mpf(hi(ellx_hi))/iv.mpf(lo(rhs)))
def recheck_box(args):
    U, V, sigma, tau0 = args
    r = evaluate(U, V, sigma, tau0, mode='iv')
    if not r or 'ok' not in r: return (U, V, sigma, tau0, None, False, None)
    okb, ratio = final_bound_ok(U, V, r['ellx'])
    r = dict(r, ok_final=bool(okb))
    # each stated threshold is judged separately: exterior (r_min >= 1/1.06), admissibility (eps <= 0.108 kappa),
    # correction term (C2 eps^2/38 <= 0.78 eta0), final bound
    allok = r['ok_r'] and r['ok_adm'] and r['ok_c2'] and okb
    return (U, V, sigma, tau0, to_floats(r), bool(allok), ratio)
def covered(edges, a, b):
    """boxes (lo, hi) with exactly matching float endpoints cover [a, b] without gaps"""
    e = sorted(set(edges))
    if not e: return False
    if e[0][0] != a or e[-1][1] != b: return False
    return all(e[i][1] == e[i+1][0] for i in range(len(e)-1))
def main_recheck(path):
    """Re-verify every stored box with its stored tau0: coverage, exterior, sampling conditions, final bound.
    Exit code 0 only if everything passes."""
    res = pickle.load(open(path, 'rb'))
    jobs = [(q[0], q[1], q[2], q[3]) for q in res]
    ok_cov = True
    for s in (1, -1):
        Us = [tuple(q[0]) for q in jobs if q[2] == s]; Vs = [tuple(q[1]) for q in jobs if q[2] == s]
        grid = {(a, b) for a, b in zip(Us, Vs)}
        ok_cov &= covered(Us, 0, 0.5) and covered(Vs, 0.0, 10.0) and len(grid) == len(set(Us))*len(set(Vs)) == len(Us)
    if any(q[3] is None for q in jobs): print('missing tau0'); sys.exit(2)
    out = []; nfail = 0; worst = 0.0
    with Pool(8) as Pl:
        for U, V, s, tau, r, ok, ratio in Pl.imap_unordered(recheck_box, jobs):
            out.append((U, V, s, tau, r, ok, ratio)); nfail += (not ok)
            if ratio is not None: worst = max(worst, ratio)
            print('%s c%s u=[%r,%r] v=[%r,%r] tau0=%r %s final/bound<=%.7f'
                  % ('PASS' if ok else 'FAIL', '+' if s > 0 else '-', U[0], U[1], float(V[0]), float(V[1]), tau,
                     ' '.join('%s=%r' % (k, r[k]) for k in ('zM', 'rmin', 'kappa', 'eps', 'c2e_rel', 'ellx', 'ok_r', 'ok_adm', 'ok_c2', 'ok_final')) if r else 'no-result',
                     ratio if ratio is not None else float('nan')), flush=True)
    pickle.dump(out, open('verify/r40/recheck_10.pkl', 'wb'))
    print('coverage of [0,1/2]x[0,10] for both signs:', 'OK' if ok_cov else 'FAILED')
    print('boxes: %d  failed: %d  max (ell_E/x)/((1+v^2)max(1.76e4 u, 990)) <= %.7f' % (len(out), nfail, worst))
    sys.exit(0 if (ok_cov and nfail == 0) else 1)
if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == '--recheck':
    main_recheck(sys.argv[2] if len(sys.argv) > 2 else 'verify/r40/result_10.pkl')
if __name__ == '__main__':
    vmax = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0; nv = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    vgrid = np.r_[0, np.geomspace(0.05, vmax, nv)]
    ugrid = [0, 0.005, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
    jobs = [((ugrid[i], ugrid[i+1]), (vgrid[j], vgrid[j+1]), s) for s in (1, -1) for i in range(len(ugrid)-1) for j in range(len(vgrid)-1)]
    res = []
    with Pool(8) as Pl:
        for U, V, s, tau, r in Pl.imap_unordered(verify_box, jobs):
            res.append((U, V, s, tau, r))
            tag = 'VERIFIED' if r and r['ok'] else 'FAILED'
            if r: print('%s c%s u=[%.3f,%.3f] v=[%.3f,%.3f] tau0=%.4f zM=%.4f rmin=%.4f kappa=%.4f eps=%.4f C2eps2/38/eta0=%.4f ell/x<=%.4g ell/(x(1+v^2))<=%.4g'
                        % (tag, '+' if s > 0 else '-', U[0], U[1], V[0], V[1], tau, r['zM'], float(r['rmin']), float(r['kappa']), float(r['eps']), float(r['c2e_rel']), float(r['ellx']), float(r['ellx'])/(1+V[0]**2)), flush=True)
            else: print('FAILED c%s u=[%.3f,%.3f] v=[%.3f,%.3f]' % ('+' if s > 0 else '-', U[0], U[1], V[0], V[1]), flush=True)
    pickle.dump(res, open('verify/r40/result_%g.pkl' % vmax, 'wb'))
    nf = sum(1 for q in res if not (q[4] and q[4]['ok']))
    print('boxes:', len(res), 'failed:', nf)
    for s in (1, -1):
        w = max(float(q[4]['ellx'])/(1+q[1][0]**2) for q in res if q[2] == s and q[4] and q[4]['ok'])
        print('sigma=%+d  max ell/(x(1+v_lo^2)) = %.4g' % (s, w))
