# Review 28 (item 14): copy of verify/r45/table_pairs.py with the even (mirror-symmetric) lapse bump of Fig. 1 and Table III,
# N = 1 + A[exp(-(r-1)^2/0.09) + exp(-(r+1)^2/0.09)], which is smooth at the origin; r44-r47 used the single term.
# Usage: python table_pairs_even.py [comma-separated row names; default: the eight lapse rows]  (writes table_pairs_even.json here)
# Review 25, N2: pairs of Table III and Figs. 1-2 selected with (i) the diamond condition on the ball of Sec. II,
# (ii) the same condition on the image of the flat causal diamond in comoving coordinates, which includes the drift of the
# Eulerian observers (xi = p + X - (beta/N) T e_x, beta = v(1-f)), and (iii) admissibility at eps = 0.1 for eps_0 = 0.114
# (kappa_adm >= 0.1/0.114), with the sampling geodesic integrated in the comoving metric
#     ds^2 = -N^2 dt^2 + (dxi + beta dt)^2 + dy^2 + dz^2,  H = [-(p_t - beta p_xi)^2/N^2 + |p|^2]/2.
# For the selected pair: kappa_adm, and C2 as defined (one-sided, max (d^2 G(gdot,gdot)/dtau^2)_+ ell_E^4) and two-sided.
# Candidates in decreasing ratio on the grid of Sec. VII (as verify/r44/table_diamond.py).
import sys, os, json
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(here, '..', '..')
sys.path.insert(0, os.path.join(root, 'numerics')); os.chdir(root)
from lam import *
from scipy.integrate import solve_ivp
EPS, EPS0, EPSD2 = 0.1, 0.114, 0.02
def fields(jf, jN, v, P):
    a = [np.broadcast_to(np.asarray(t, float), P[:, 0].shape) for t in jf(P[:, 0], P[:, 1], P[:, 2])]
    b = [np.broadcast_to(np.asarray(t, float), P[:, 0].shape) for t in jN(P[:, 0], P[:, 1], P[:, 2])]
    args = [b[0], a[0], np.full_like(a[0], v), *a[1:4], *a[4:10], *b[1:4], *b[4:10]]
    R = np.array([np.broadcast_to(np.asarray(t, float), a[0].shape) for t in np.array(Rl(*args), dtype=object).ravel()]).reshape(4, 4, 4, 4, -1)
    G = np.array([[np.broadcast_to(np.asarray(t, float), a[0].shape) for t in row] for row in Gl(*args)])
    return R, G, a, b
def grid(jf, jN, v, X, Y, chunk=4000):
    P = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1); out = {k: [] for k in ('rho', 'eta', 'z', 'e', 'f', 'N')}
    for s in range(0, len(P), chunk):
        R, G, a, b = fields(jf, jN, v, P[s:s+chunk]); r = np.sqrt((R**2).sum((0, 1, 2, 3)))
        Gnn = G[0, 0]; Gne = np.einsum('ei,ik->ek', DIRS, G[0, 1:]); Gee = np.einsum('ei,ijk,ej->ek', DIRS, G[1:, 1:], DIRS)
        best = np.maximum(-Gnn, 0); z = np.zeros_like(best); e = np.zeros((len(best), 3)); e[:, 0] = 1
        for zz in Z:
            c, sh = np.cosh(zz), np.sinh(zz)
            val = -(c*c*Gnn) + 2*c*sh*np.abs(Gne) - sh*sh*Gee; k = val.argmax(0); vm = val[k, np.arange(len(k))]*np.exp(-8*zz)
            upd = vm > best; best = np.where(upd, vm, best); z = np.where(upd, zz, z)
            sgn = -np.sign(Gne[k, np.arange(len(k))]); e = np.where(upd[:, None], DIRS[k]*sgn[:, None], e)
        out['rho'].append(r); out['eta'].append(best/np.maximum(r, 1e-300)); out['z'].append(z); out['e'].append(e); out['f'].append(a[0]); out['N'].append(b[0])
    return P, {k: np.concatenate(v_) for k, v_ in out.items()}
rr_, th_ = np.meshgrid(np.sqrt(np.linspace(0, 1, 41)[1:]), np.linspace(0, 2*np.pi, 97)[:-1])
DISK = np.concatenate([[[0, 0]], np.stack([(rr_*np.cos(th_)).ravel(), (rr_*np.sin(th_)).ravel()], 1)])
SD = fib(60); TP = np.linspace(-1, 1, 21)
DIAM = np.concatenate([[[0, 0, 0, 0]]] + [np.c_[np.full(len(SD), t), (1 - abs(t))*s*SD] for t in TP for s in (1.0, 0.5)])
def ball_pts(p, rad):
    q = p[:2] + rad*DISK; q[:, 1] = np.abs(q[:, 1]); return np.c_[q, np.zeros(len(q))]
def image_pts(p, z, e, tau, beta, N):
    tp, xp = DIAM[:, 0]*tau, DIAM[:, 1:]*tau; ex = xp @ e
    T = np.cosh(z)*tp + np.sinh(z)*ex; X = xp + ((np.cosh(z) - 1)*ex + np.sinh(z)*tp)[:, None]*e
    Q = p + X; Q[:, 0] -= beta/N*T
    return np.c_[Q[:, 0], np.hypot(Q[:, 1], Q[:, 2]), np.zeros(len(Q))]
def maxrho(jf, jN, v, sets):
    R, _, _, _ = fields(jf, jN, v, np.concatenate(sets)); r = np.sqrt((R**2).sum((0, 1, 2, 3)))
    out, i = [], 0
    for s_ in sets: out.append(r[i:i+len(s_)].max()); i += len(s_)
    return np.array(out)
def norm_u(R, U):
    H = np.diag([-1., 1, 1, 1]) + 2*np.outer(U, U)
    return np.sqrt(np.einsum('abcd...,ae,bf,cg,dh,efgh...->...', R, H, H, H, H, R))
def segment(jf, jN, v, p, z, e, m=200):
    R0, G0, a, b = fields(jf, jN, v, p[None]); U = np.r_[np.cosh(z), np.sinh(z)*e]
    rhoE = np.sqrt((R0[..., 0]**2).sum()); lu = norm_u(R0[..., 0], U)**-0.5; tau0 = EPS*lu
    N0, f0 = b[0][0], a[0][0]; beta0 = v*(1 - f0); pt = -N0*U[0] + beta0*U[1]
    def rhs(_, Y):
        P_ = Y[None, :3]; aa = [np.asarray(t, float).ravel()[0] for t in jf(*P_.T)]; bb = [np.asarray(t, float).ravel()[0] for t in jN(*P_.T)]
        f, gf, N, gN = aa[0], np.array(aa[1:4]), bb[0], np.array(bb[1:4]); beta = v*(1 - f); A = pt - beta*Y[3]
        dH = A*Y[3]*(-v*gf)/N**2 + A*A*gN/N**3
        return np.r_[beta*A/N**2 + Y[3], Y[4], Y[5], -dH]
    Us, Ps = [], []
    for sg in (1, -1):
        Y0 = np.r_[p, sg*U[1:]]; ptl = sg*pt
        def rhs_s(t_, Y, ptl=ptl):
            P_ = Y[None, :3]; aa = [np.asarray(t, float).ravel()[0] for t in jf(*P_.T)]; bb = [np.asarray(t, float).ravel()[0] for t in jN(*P_.T)]
            f, gf, N, gN = aa[0], np.array(aa[1:4]), bb[0], np.array(bb[1:4]); beta = v*(1 - f); A = ptl - beta*Y[3]
            return np.r_[beta*A/N**2 + Y[3], Y[4], Y[5], -(A*Y[3]*(-v*gf)/N**2 + A*A*gN/N**3)]
        ts = np.linspace(0, tau0, m + 1)
        sol = solve_ivp(rhs_s, (0, tau0), Y0, method='DOP853', rtol=1e-11, atol=1e-13, t_eval=ts)
        Ys = sol.y.T; Pq = Ys[:, :3]; _, _, aa, bb = fields(jf, jN, v, Pq)
        beta = v*(1 - aa[0]); A = ptl - beta*Ys[:, 3]; Uq = sg*np.c_[-A/bb[0], Ys[:, 3:]]   # Eulerian components of gdot (time-forward)
        Us.append(Uq if sg == 1 else Uq[::-1]); Ps.append(Pq if sg == 1 else Pq[::-1])
    Uall = np.concatenate([Us[1][:-1], Us[0]]); Pall = np.concatenate([Ps[1][:-1], Ps[0]])
    R, G, _, _ = fields(jf, jN, v, Pall)
    nrm = np.array([norm_u(R[..., k], Uall[k]) for k in range(len(Pall))]); Gu = np.einsum('ak,abk,bk->k', Uall.T, G, Uall.T)
    gerr = np.abs(-Uall[:, 0]**2 + (Uall[:, 1:]**2).sum(1) + 1).max()
    h = tau0/m; dd = (Gu[2:] - 2*Gu[1:-1] + Gu[:-2])/h**2
    return dict(kappa=float((nrm**-0.5).min()/lu), C2=float(max(dd.max(), 0)/rhoE**2), C2abs=float(np.abs(dd).max()/rhoE**2),
                lu_lE=float(lu*rhoE**0.5), gerr=float(gerr), xrange=[float((Pall[:, 0].min() - p[0])/tau0), float((Pall[:, 0].max() - p[0])/tau0)])
def run(name, fexpr, Nexpr, v, xs):
    jf = jets(fexpr); jN = jets(Nexpr)
    ys = np.linspace(0.002, 1.6, 129); Xg, Yg = np.meshgrid(xs, ys); P, d = grid(jf, jN, v, Xg, Yg)
    rho = d['rho']; ok = rho > 1e-6*rho.max(); order = np.argsort(-np.where(ok, d['eta'], -1)); order = order[ok[order]]
    thr = EPSD2/EPS**2; tested = 0
    def checks(k):
        tauE = EPS*rho[k]**-0.5; beta = v*(1 - d['f'][k]); flow = beta/d['N'][k]
        fb, fi = maxrho(jf, jN, v, [ball_pts(P[k], np.cosh(d['z'][k])*tauE), image_pts(P[k], d['z'][k], d['e'][k], tauE, beta, d['N'][k])])/rho[k]
        return fb, fi, flow
    k0 = order[0]; fb0, fi0, fl0 = checks(k0); seg0 = segment(jf, jN, v, P[k0], d['z'][k0], d['e'][k0])
    sel = None
    for k in order:
        tested += 1; fb, fi, fl = checks(k)
        if fb > thr or fi > thr: continue
        sg = segment(jf, jN, v, P[k], d['z'][k], d['e'][k])
        if sg['kappa'] >= EPS/EPS0: sel = (k, fb, fi, fl, sg); break
    k, fb, fi, fl, sg = sel
    res = dict(eta0=d['eta'][k0], Lam0=LAM0/np.sqrt(d['eta'][k0]), ball0=fb0, image0=fi0, flow0=fl0, kappa0=seg0['kappa'], C2_0=seg0['C2'], C2abs_0=seg0['C2abs'],
               eta=d['eta'][k], Lam=LAM0/np.sqrt(d['eta'][k]), p=P[k, :2].tolist(), ball=fb, image=fi, flow=fl, rank=tested - 1, **sg)
    print('%-20s max pair: eta=%.5f Lam=%4.0f ball=%.3g image=%.3g flow=%.2f kappa=%.4f C2=%.3g (|G\'\'| %.3g) | selected: rank=%d p=(%.4f,%.4f) eta=%.5f Lam=%4.0f ball=%.3f image=%.3f flow=%.2f kappa=%.4f C2=%.3g (|G\'\'| %.3g) lu/lE=%.3f x/tau0=[%.2f,%.2f] gerr=%.0e'
          % (name, res['eta0'], res['Lam0'], fb0, fi0, fl0, seg0['kappa'], seg0['C2'], seg0['C2abs'], res['rank'], *res['p'], res['eta'], res['Lam'], fb, fi, fl, sg['kappa'], sg['C2'], sg['C2abs'], sg['lu_lE'], *sg['xrange'], sg['gerr']), flush=True)
    return res
r = sp.sqrt(x**2 + y**2 + z**2)
F = lambda u_, sig=8: (sp.tanh(sig*(u_ + 1)) - sp.tanh(sig*(u_ - 1)))/(2*sp.tanh(sig))
bump = lambda A: 1 + A*(sp.exp(-(r - 1)**2/sp.Float(0.09)) + sp.exp(-(r + 1)**2/sp.Float(0.09)))
xs = np.linspace(-1.6, 1.6, 257); out = {}
only = sys.argv[1].split(',') if len(sys.argv) > 1 else None  # default below: the lapse rows only
cfg = []
for v in (0.1, 0.5, 1, 2, 5, 10): cfg.append(('alc v=%g' % v, F(r), sp.Integer(1), v, xs))
for ak in (2, 4, 8): cfg.append(('ripple ak=%g' % ak, F(r + sp.Rational(ak, 8)*sp.sin(8*x)), sp.Integer(1), 2, xs))
for n in (4, 16):
    rs = np.linspace(0.7, 1.3, n); cfg.append(('steps n=%d' % n, sum(F(r/sp.Float(R0), 16) for R0 in rs)/n, sp.Integer(1), 2, xs))
for a_ in (0.25, 0.05): cfg.append(('oblate a=%g' % a_, F(sp.sqrt((x/a_)**2 + y**2 + z**2)), sp.Integer(1), 2, a_*xs))
for A in (1, 3, 10, 30, 100, 300): cfg.append(('lapse A=%g v=2' % A, F(r), bump(A), 2, xs))
for v in (0.5, 5): cfg.append(('lapse A=100 v=%g' % v, F(r), bump(100), v, xs))
if only is None: only = [c[0] for c in cfg if c[0].startswith('lapse')]
for c in cfg:
    if c[0] in only: out[c[0]] = run(*c)
json.dump({k: {a: (b if isinstance(b, list) else float(b)) for a, b in d.items()} for k, d in out.items()},
          open(os.path.join(here, 'table_pairs_even.json'), 'w'), indent=1)
