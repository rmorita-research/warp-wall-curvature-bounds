# Round 24 (independent check): curvature in the causal diamond at the best pointwise pairs of Sec. VII.
# Reproduces verify/r43/diamond_bestpair.py (same curvature expressions, grid, directions, rapidities, best pair = argmax eta)
# and extends it:
#   (A) r43 estimate: ball of radius cosh(zeta)*eps*ell_E around p (ell_E = Eulerian curvature radius), dense sampling + refinement;
#   (B) the same ball with tau0 = eps*ell_u(p), ell_u = curvature radius in the frame of the observer (as stated in Sec. S5 of the Supplemental Material);
#   (C) the flat-space causal diamond of the segment itself, built in the local Eulerian frame and mapped to comoving
#       coordinates, including the drift of Eulerian observers through the stationary comoving geometry
#       (d xi/dT = -(v w/N) e_x, w = 1 - f), with tau0 = eps*ell_u(p);
#   (D) (C) with the spatial extent enlarged by N_max/N(p) (coordinate speed of light N varies over the diamond).
# Then, for each estimate, the largest eps on a fine grid (refined by bisection) at which the factor obeys
#   (i) factor <= 2 (the paper's choice), (ii) factor <= 1.21 at every eps, (iii) factor <= (eps0/eps)^2 with eps0 = 0.11
# (the tolerance formula quoted in the paper, which equals 1.21 only at eps = 0.1; equivalently tau0^2 max_D|Riem|_E <= eps0^2 ell_u^2/ell_E^2,
# the diamond analogue of segment admissibility), and the Lambda multiplier (0.1/eps)^2 (exact for C2 = 0).
# Usage: python -I diamond24.py <path to curvature/RG.pkl>   (the pickle is loaded with a sympy-only allowlist)
import sys, os, time
import numpy as np, sympy as sp
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from safe_load import load

Rs, Gs = load(sys.argv[1])
names = ['N0','f0','v','p_x','p_y','p_z','h_xx','h_xy','h_xz','h_yy','h_yz','h_zz','q_x','q_y','q_z','m_xx','m_xy','m_xz','m_yy','m_yz','m_zz']
sy = [sp.Symbol(n, positive=True) if n in ('N0', 'f0') else sp.Symbol(n, real=True) for n in names]
Rl = sp.lambdify(sy, sp.Array(Rs).tolist(), 'numpy'); Gl = sp.lambdify(sy, Gs.tolist(), 'numpy')
x, y, z = sp.symbols('x y z', real=True)

def jets(expr):
    X = [x, y, z]; g = [sp.diff(expr, a) for a in X]; H = [[sp.diff(gi, a) for a in X] for gi in g]
    return sp.lambdify((x, y, z), [expr] + g + [H[0][0], H[0][1], H[0][2], H[1][1], H[1][2], H[2][2]], 'numpy')

def fib(n):
    i = np.arange(n) + 0.5; ph = np.arccos(1 - 2*i/n); th = np.pi*(1 + 5**0.5)*i
    return np.stack([np.cos(th)*np.sin(ph), np.sin(th)*np.sin(ph), np.cos(ph)], 1)

DIRS = fib(400); Z = np.linspace(0, 2.0, 201)[1:]

class Config:
    def __init__(self, name, fexpr, Nexpr, v):
        self.name, self.v = name, v
        self.jf, self.jN = jets(fexpr), jets(Nexpr)
    def fields(self, P, chunk=20000):
        P = np.atleast_2d(P); Rout, Gout, fout, Nout = [], [], [], []
        for s in range(0, len(P), chunk):
            Q = P[s:s+chunk]
            a = [np.broadcast_to(np.asarray(t, float), Q[:, 0].shape) for t in self.jf(Q[:, 0], Q[:, 1], Q[:, 2])]
            b = [np.broadcast_to(np.asarray(t, float), Q[:, 0].shape) for t in self.jN(Q[:, 0], Q[:, 1], Q[:, 2])]
            args = [b[0], a[0], np.full_like(a[0], self.v), *a[1:4], *a[4:10], *b[1:4], *b[4:10]]
            R = np.array([np.broadcast_to(np.asarray(t, float), a[0].shape) for t in np.array(Rl(*args), dtype=object).ravel()]).reshape(4, 4, 4, 4, -1)
            G = np.array([[np.broadcast_to(np.asarray(t, float), a[0].shape) for t in row] for row in Gl(*args)])
            Rout.append(R); Gout.append(G); fout.append(np.array(a[0])); Nout.append(np.array(b[0]))
        return np.concatenate(Rout, -1), np.concatenate(Gout, -1), np.concatenate(fout), np.concatenate(Nout)
    def rho(self, P):
        R = self.fields(P)[0]
        return np.sqrt((R**2).sum((0, 1, 2, 3)))

def eta_best(G, rho):          # identical to r43
    Gnn = G[0, 0]; Gne = np.einsum('ei,ik->ek', DIRS, G[0, 1:]); Gee = np.einsum('ei,ijk,ej->ek', DIRS, G[1:, 1:], DIRS)
    best = np.maximum(-Gnn, 0); zb = np.zeros_like(best)
    for zz in Z:
        c, sh = np.cosh(zz), np.sinh(zz)
        val = (-(c*c*Gnn) + 2*c*sh*np.abs(Gne) - sh*sh*Gee).max(0)*np.exp(-8*zz)
        zb = np.where(val > best, zz, zb); best = np.maximum(best, val)
    return best/np.maximum(rho, 1e-300), zb

def best_direction(G1, z0):
    """direction e (signed) of the best observer at one point for rapidity z0"""
    if z0 == 0: return np.zeros(3)
    Gnn = G1[0, 0]; Gne = DIRS @ G1[0, 1:]; Gee = np.einsum('ei,ij,ej->e', DIRS, G1[1:, 1:], DIRS)
    c, sh = np.cosh(z0), np.sinh(z0)
    val = -(c*c*Gnn) + 2*c*sh*np.abs(Gne) - sh*sh*Gee
    k = np.argmax(val)
    return -np.sign(Gne[k]) * DIRS[k]      # -G(u,u) = -c^2 Gnn - 2 c sh Gne - sh^2 Gee is maximal for this sign

def boost_matrix(U):
    g0 = U[0]; b = U[1:] / g0; b2 = b @ b
    L = np.zeros((4, 4)); L[0, 0] = g0; L[1:, 0] = g0 * b; L[0, 1:] = g0 * b
    L[1:, 1:] = np.eye(3) + ((g0 - 1) / b2 * np.outer(b, b) if b2 > 0 else 0)
    return L

def norm_in(Rf, U):
    L = boost_matrix(U)
    return np.sqrt(np.sum(np.einsum('abcd,ai,bj,ck,dl->ijkl', Rf, L, L, L, L)**2))

def ball_points(p, rad, nsurf=6000, nshell=(1.0, 0.85, 0.7, 0.5, 0.3), nint=4000, seed=0):
    S = fib(nsurf); pts = [p[None, :] + rad*s*S for s in nshell]
    rng = np.random.default_rng(seed); u = rng.normal(size=(nint, 3)); u /= np.linalg.norm(u, axis=1)[:, None]
    pts.append(p + u * rad * rng.random(nint)[:, None]**(1/3)); pts.append(p[None, :])
    return np.vstack(pts)

def refine_ball(cfg, p, rad, starts):
    def neg(q):
        d = q - p; r = np.linalg.norm(d)
        if r > rad: q = p + d * rad / r
        return -cfg.rho(q[None, :])[0]
    best = -np.inf
    for q0 in starts:
        res = minimize(neg, q0, method='Nelder-Mead', options={'xatol': 1e-7*rad, 'fatol': 1e-12, 'maxiter': 600})
        best = max(best, -res.fun)
    return best

def factor_ball(cfg, p, rad, rho_p):
    Q = ball_points(p, rad); r = cfg.rho(Q)
    top = Q[np.argsort(r)[-4:]]
    return max(r.max(), refine_ball(cfg, p, rad, top)) / rho_p

def diamond_points(p, tau0, zeta, e, drift, scale=1.0, nsurf=3000, ns=13, nint=60000, seed=1):
    """comoving positions of the flat-space causal diamond of the segment of half-length tau0 through p with velocity
    cosh(zeta) n + sinh(zeta) e; drift = v w(p)/N(p): comoving drift per unit Eulerian proper time along -e_x;
    scale enlarges the spatial extent (coordinate speed of light)"""
    c, s = np.cosh(zeta), np.sinh(zeta)
    aT, aX = -tau0*c, -tau0*s*e; bT, bX = tau0*c, tau0*s*e
    S = fib(nsurf); fr = np.linspace(0, 1, ns)
    lam_a = tau0 / (c - s*(S @ e)); lam_b = tau0 / (c + s*(S @ e))
    TX = []
    for f_ in fr:
        TX.append(np.column_stack([aT + f_*lam_a, aX + (f_*lam_a)[:, None]*S]))
        TX.append(np.column_stack([bT - f_*lam_b, bX + (f_*lam_b)[:, None]*S]))
    rng = np.random.default_rng(seed)
    T = rng.uniform(-tau0*c, tau0*c, nint); u = rng.normal(size=(nint, 3)); u /= np.linalg.norm(u, axis=1)[:, None]
    X = u * (tau0*c) * rng.random(nint)[:, None]**(1/3)
    ok = (np.linalg.norm(X - aX, axis=1) <= T - aT) & (np.linalg.norm(X - bX, axis=1) <= bT - T)
    TX.append(np.column_stack([T[ok], X[ok]]))
    TX = np.vstack(TX)
    ex = np.array([1.0, 0, 0])
    return p[None, :] + scale*TX[:, 1:] - drift*TX[:, :1]*ex[None, :], TX

def factor_diamond(cfg, p, tau0, zeta, e, drift, rho_p, scale=1.0):
    Q, TX = diamond_points(p, tau0, zeta, e, drift, scale)
    r = cfg.rho(Q)
    c, s = np.cosh(zeta), np.sinh(zeta)
    aT, aX = -tau0*c, -tau0*s*e; bT, bX = tau0*c, tau0*s*e
    ex = np.array([1.0, 0, 0])
    def neg(tx):
        T, X = tx[0], tx[1:]
        # project into the diamond (shrink towards the centre until inside)
        for _ in range(60):
            if np.linalg.norm(X - aX) <= T - aT + 1e-15 and np.linalg.norm(X - bX) <= bT - T + 1e-15: break
            T *= 0.97; X = X*0.97
        q = p + scale*X - drift*T*ex
        return -cfg.rho(q[None, :])[0]
    best = r.max()
    for k in np.argsort(r)[-4:]:
        res = minimize(neg, TX[k], method='Nelder-Mead', options={'xatol': 1e-7*tau0, 'fatol': 1e-12, 'maxiter': 800})
        best = max(best, -res.fun)
    return best / rho_p, Q

EPS_LIST = [0.1, 0.095, 0.09, 0.085, 0.08, 0.075, 0.07, 0.065, 0.06, 0.055, 0.05, 0.045, 0.04, 0.035, 0.03, 0.025, 0.02]

def thresholds(epsl, fac, fac_fn):
    """largest eps with factor <= tolerance, for three tolerances; scan downward, then bisection on the first crossing"""
    tols = {'<=2': lambda e: 2.0, '<=1.21 fixed': lambda e: 1.21, '<=(0.11/eps)^2': lambda e: (0.11/e)**2}
    out = {}
    for name, tol in tols.items():
        ok = [f <= tol(e) for e, f in zip(epsl, fac)]
        if ok[0]: out[name] = epsl[0]; continue
        j = next((i for i, o in enumerate(ok) if o), None)
        if j is None: out[name] = None; continue
        hi, lo = epsl[j-1], epsl[j]          # fails at hi, passes at lo
        for _ in range(12):
            mid = 0.5*(hi + lo)
            if fac_fn(mid) <= tol(mid): lo = mid
            else: hi = mid
        out[name] = lo
    return out

def run(cfg, eps_list=EPS_LIST, quick=False):
    t0 = time.time()
    xs = np.linspace(-1.6, 1.6, 257)*getattr(cfg, 'xscale', 1.0); ys = np.linspace(0.002, 1.6, 129); X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
    R, G, f, N = cfg.fields(P); rho = np.sqrt((R**2).sum((0, 1, 2, 3)))
    eta, zb = eta_best(G, rho); ok = rho > 1e-6*rho.max()
    k = np.argmax(np.where(ok, eta, -1)); p = P[k]; z0 = zb[k]; rho_p = rho[k]; lE = rho_p**-0.5
    e = best_direction(G[:, :, k], z0)
    U = np.concatenate([[np.cosh(z0)], np.sinh(z0)*e])
    lu = norm_in(R[..., k], U)**-0.5
    Np, fp = N[k], f[k]; drift = cfg.v*(1 - fp)/Np
    lam_pt = 100*np.sqrt(8*np.pi*459/(112*np.pi**2)/eta[k])
    print('%s: best pair p=(%.4f,%.4f) eta=%.5f zeta=%.3f e=(%+.3f,%+.3f,%+.3f) Lambda_pt=%.0f  ell_E=%.4f ell_u=%.4f (ell_u/ell_E=%.3f)'
          '  N(p)=%.3f f(p)=%.4f  drift v(1-f)/N=%.3f' % (cfg.name, p[0], p[1], eta[k], z0, *e, lam_pt, lE, lu, lu/lE, Np, fp, drift), flush=True)
    res = {}
    fA = lambda ep: factor_ball(cfg, p, np.cosh(z0)*ep*lE, rho_p)
    fB = lambda ep: factor_ball(cfg, p, np.cosh(z0)*ep*lu, rho_p)
    fC = lambda ep: factor_diamond(cfg, p, ep*lu, z0, e, drift, rho_p)[0]
    def fD(ep):
        _, Q = factor_diamond(cfg, p, ep*lu, z0, e, drift, rho_p)
        Nmax = cfg.fields(Q)[3].max()
        return factor_diamond(cfg, p, ep*lu, z0, e, drift, rho_p, scale=max(1.0, Nmax/Np))[0]
    if quick:
        print('   factor at eps=0.1:  A ball,ell_E (r43) %.3f   D diamond+drift+N, ell_u %.3f' % (fA(0.1), fD(0.1)))
        print('   [%.0f s]' % (time.time() - t0), flush=True)
        return res
    for lab, fn in (('A ball, ell_E (r43)', fA), ('B ball, ell_u', fB), ('C diamond+drift, ell_u', fC), ('D C with N_max/N(p)', fD)):
        fac = [fn(ep) for ep in eps_list]
        th = thresholds(eps_list, fac, fn)
        res[lab] = (fac, th)
        print('   %-24s factor at eps=%s' % (lab, ' '.join('%.2f:%.3f' % (ep, fa) for ep, fa in zip(eps_list, fac) if ep in (0.1, 0.09, 0.085, 0.08, 0.07, 0.05, 0.04, 0.035, 0.03, 0.02))), flush=True)
        print('   %-24s largest admissible eps: %s' % ('', ';  '.join('%s: %s (x%.2f)' % (n, ('%.4f' % v_) if v_ else 'none', (0.1/v_)**2 if v_ else np.nan) for n, v_ in th.items())), flush=True)
    print('   [%.0f s]' % (time.time() - t0), flush=True)
    return res

if __name__ == '__main__':
    r = sp.sqrt(x**2 + y**2 + z**2)
    F = lambda u_, sig=8: (sp.tanh(sig*(u_ + 1)) - sp.tanh(sig*(u_ - 1)))/(2*sp.tanh(sig))
    quick = '--quick' in sys.argv
    which = [a for a in sys.argv[2:] if a != '--quick'] or ['all']
    cfgs = []
    for v in (0.5, 2, 5): cfgs.append(Config('Alcubierre v=%g' % v, F(r), sp.Integer(1), v))
    for A in (10, 30, 100): cfgs.append(Config('lapse bump A=%g v=2' % A, F(r), 1 + A*sp.exp(-(r - 1)**2/sp.Float(0.09)), 2))
    for v in (0.5, 5): cfgs.append(Config('lapse bump A=100 v=%g' % v, F(r), 1 + 100*sp.exp(-(r - 1)**2/sp.Float(0.09)), v))
    # further rows of Table II (unit lapse unless stated; definitions as in numerics/runs.py and more.py)
    cfgs.append(Config('Alcubierre v=0.1', F(r), sp.Integer(1), 0.1))
    cfgs.append(Config('ripple ak=8 v=2', F(r + sp.Rational(1)*sp.sin(8*x)), sp.Integer(1), 2))
    cfgs.append(Config('steps n=16 v=2', sum(F(r/sp.Float(R0), 16) for R0 in np.linspace(0.7, 1.3, 16))/16, sp.Integer(1), 2))
    ob = Config('oblate a=0.05 v=2', F(sp.sqrt((x/sp.Float(0.05))**2 + y**2 + z**2)), sp.Integer(1), 2); ob.xscale = 0.05; cfgs.append(ob)
    cfgs.append(Config('lapse bump A=1 v=2', F(r), 1 + 1*sp.exp(-(r - 1)**2/sp.Float(0.09)), 2))
    cfgs.append(Config('lapse bump A=300 v=2', F(r), 1 + 300*sp.exp(-(r - 1)**2/sp.Float(0.09)), 2))
    for c in cfgs:
        if 'all' in which or any(w == c.name for w in which): run(c, quick=quick)
