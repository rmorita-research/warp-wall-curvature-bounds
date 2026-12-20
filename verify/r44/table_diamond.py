# Review 24, N2/N3: diamond condition of Sec. II for every configuration of Table III and Figs. 1-2.
# Condition (scale-invariant form): eps^2 * ell_E(p)^2 * max_D |Riem|_E <= eps_D^2, eps_D^2 = 0.02 (factor 2 at eps = 0.1),
# D = flat-space estimate of the causal diamond, the ball of radius cosh(zeta) * eps * ell_E(p) around p (at the pairs used
# ell_u/ell_E = 0.94-1.00, verify/r45/table_pairs.log; review 25 also adds the comoving drift image, see verify/r45). The configurations are axisymmetric about the x axis, so
# the image of the 3D ball in the meridian half-plane (x, rho) is exactly the disk (x-x0)^2+(rho-y0)^2 <= rad^2, rho >= 0;
# we sample that disk densely (polar grid 40 x 96 plus centre). For each configuration: the best pointwise pair of Table II
# (grid of Sec. VII), its diamond factor, and the best pair that satisfies the condition (candidates in decreasing eta).
# Then, for the configurations whose best pair passes only at eps = 0.1, the eps needed with the tighter eps_D = eps_0 = 0.11.
import sys, os, json
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(here, '..', '..')
sys.path.insert(0, os.path.join(root, 'numerics')); os.chdir(root)
from lam import *
def fields(jf, jN, v, P):
    a = [np.broadcast_to(np.asarray(t, float), P[:, 0].shape) for t in jf(P[:, 0], P[:, 1], P[:, 2])]
    b = [np.broadcast_to(np.asarray(t, float), P[:, 0].shape) for t in jN(P[:, 0], P[:, 1], P[:, 2])]
    args = [b[0], a[0], np.full_like(a[0], v), *a[1:4], *a[4:10], *b[1:4], *b[4:10]]
    R = np.array([np.broadcast_to(np.asarray(t, float), a[0].shape) for t in np.array(Rl(*args), dtype=object).ravel()]).reshape(4, 4, 4, 4, -1)
    G = np.array([[np.broadcast_to(np.asarray(t, float), a[0].shape) for t in row] for row in Gl(*args)])
    return np.sqrt((R**2).sum((0, 1, 2, 3))), G, a[0]
def grid(jf, jN, v, X, Y, chunk=4000):
    P = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1); rho = []; eta = []; zb = []; ff = []
    for s in range(0, len(P), chunk):
        r, G, f0 = fields(jf, jN, v, P[s:s+chunk])
        Gnn = G[0, 0]; Gne = np.einsum('ei,ik->ek', DIRS, G[0, 1:]); Gee = np.einsum('ei,ijk,ej->ek', DIRS, G[1:, 1:], DIRS)
        best = np.maximum(-Gnn, 0); z = np.zeros_like(best)
        for zz in Z:
            c, sh = np.cosh(zz), np.sinh(zz)
            val = (-(c*c*Gnn) + 2*c*sh*np.abs(Gne) - sh*sh*Gee).max(0)*np.exp(-8*zz)
            z = np.where(val > best, zz, z); best = np.maximum(best, val)
        rho.append(r); eta.append(best/np.maximum(r, 1e-300)); zb.append(z); ff.append(f0)
    return P, np.concatenate(rho), np.concatenate(eta), np.concatenate(zb), np.concatenate(ff)
rr_, th_ = np.meshgrid(np.sqrt(np.linspace(0, 1, 41)[1:]), np.linspace(0, 2*np.pi, 97)[:-1])
DISK = np.concatenate([[[0, 0]], np.stack([(rr_*np.cos(th_)).ravel(), (rr_*np.sin(th_)).ravel()], 1)])
def factors(jf, jN, v, ps, rads, rhop):
    Q = []
    for p, rad in zip(ps, rads):
        q = p[:2] + rad*DISK; q[:, 1] = np.abs(q[:, 1]); Q.append(np.c_[q, np.zeros(len(q))])
    r, _, _ = fields(jf, jN, v, np.concatenate(Q))
    return r.reshape(len(ps), -1).max(1)/rhop
def factor_eps(jf, jN, v, p, z0, rhop, eps):
    return factors(jf, jN, v, [p], [np.cosh(z0)*eps*rhop**-0.5], np.array([rhop]))[0]
def run(name, fexpr, Nexpr, v, xs, eps=0.1, epsD2=0.02):
    jf = jets(fexpr); jN = jets(Nexpr)
    ys = np.linspace(0.002, 1.6, 129); X, Y = np.meshgrid(xs, ys)
    P, rho, eta, zb, f0 = grid(jf, jN, v, X, Y)
    ok = rho > 1e-6*rho.max(); order = np.argsort(-np.where(ok, eta, -1)); order = order[ok[order]]
    thr = epsD2/eps**2
    k0 = order[0]; fac0 = factor_eps(jf, jN, v, P[k0], zb[k0], rho[k0], eps)
    kp, facp, ntest = None, None, 0
    for s in range(0, len(order), 25):
        ks = order[s:s+25]; ntest += len(ks)
        fs = factors(jf, jN, v, P[ks], np.cosh(zb[ks])*eps*rho[ks]**-0.5, rho[ks])
        good = np.nonzero(fs <= thr)[0]
        if len(good): kp, facp = ks[good[0]], fs[good[0]]; break
    res = dict(eta=eta[k0], Lam=LAM0/np.sqrt(eta[k0]), p=P[k0, :2].tolist(), f=f0[k0], lE_rel=float((rho[k0]/rho.max())**-0.5), factor=fac0,
               eta_pass=eta[kp], Lam_pass=LAM0/np.sqrt(eta[kp]), p_pass=P[kp, :2].tolist(), factor_pass=facp, rank_pass=int(np.nonzero(order == kp)[0][0]))
    # tighter tolerance eps_D = eps_0 = 0.11 (scale-invariant): largest eps with eps^2 * factor(eps) <= 0.0121, bisection
    lo, hi = 0.01, 0.1
    if eps**2*res['factor_pass'] <= 0.0121: lo = 0.1
    else:
        for _ in range(30):
            mid = 0.5*(lo+hi)
            if mid**2*factor_eps(jf, jN, v, P[kp], zb[kp], rho[kp], mid) <= 0.0121: lo = mid
            else: hi = mid
    res['eps_tight'] = lo; res['Lam_mult_tight'] = (0.1/lo)**2
    print('%-22s best: eta=%.5f Lam_pt=%5.0f p=(%.4f,%.4f) f=%.5f ell_E/ell_min=%7.1f factor=%9.3g | passing: eta=%.5f Lam_pt=%5.0f p=(%.4f,%.4f) factor=%.3f rank=%d | eps_D=0.11: eps=%.4f Lam x%.2f'
          % (name, res['eta'], res['Lam'], *res['p'], res['f'], res['lE_rel'], res['factor'], res['eta_pass'], res['Lam_pass'], *res['p_pass'], res['factor_pass'], res['rank_pass'], res['eps_tight'], res['Lam_mult_tight']), flush=True)
    return res
r = sp.sqrt(x**2 + y**2 + z**2)
F = lambda u_, sig=8: (sp.tanh(sig*(u_ + 1)) - sp.tanh(sig*(u_ - 1)))/(2*sp.tanh(sig))
xs = np.linspace(-1.6, 1.6, 257); out = {}
bump = lambda A: 1 + A*sp.exp(-(r - 1)**2/sp.Float(0.09))
for v in (0.1, 0.5, 1, 2, 5, 10): out['alc v=%g' % v] = run('Alcubierre v=%g' % v, F(r), sp.Integer(1), v, xs)
for ak in (2, 4, 8): out['ripple ak=%g' % ak] = run('ripple 8a=%g' % ak, F(r + sp.Rational(ak, 8)*sp.sin(8*x)), sp.Integer(1), 2, xs)
for n in (4, 16):
    rs = np.linspace(0.7, 1.3, n); out['steps n=%d' % n] = run('steps n=%d' % n, sum(F(r/sp.Float(R0), 16) for R0 in rs)/n, sp.Integer(1), 2, xs)
for a in (0.25, 0.05):
    re_ = sp.sqrt((x/a)**2 + y**2 + z**2); out['oblate a=%g' % a] = run('oblate a=%g' % a, F(re_), sp.Integer(1), 2, a*xs)
for A in (1, 3, 10, 30, 100, 300): out['lapse A=%g v=2' % A] = run('lapse A=%g v=2' % A, F(r), bump(A), 2, xs)
for v in (0.5, 5): out['lapse A=100 v=%g' % v] = run('lapse A=100 v=%g' % v, F(r), bump(100), v, xs)
json.dump({k: {a: (b if isinstance(b, list) else float(b)) for a, b in d.items()} for k, d in out.items()}, open(os.path.join(here, 'table_diamond.json'), 'w'), indent=1)
