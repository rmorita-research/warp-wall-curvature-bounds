# Round 27 (independent check) of the new bound in Sec. S5 of the Supplemental Material (verify/r46/nvar_ball.py): curvature in the causal diamond of
# the sampling segment when the variation of N (and of the shift beta = v(1-f)) over the diamond is included.
#
# Comoving coordinates: ds^2 = -N^2 dt^2 + (dxi + beta dt e_x)^2 + dy^2 + dz^2, t-independent.  Own implementation of:
#   (1) the timelike geodesic of the segment (Hamiltonian H = [-(p_t - beta p_x)^2/N^2 + |p|^2]/2, p_t conserved),
#       end points a = gamma(-tau), b = gamma(+tau), coordinate times t_a < 0 < t_b;
#   (2) the paper's containment (Sec. S5 of the Supplemental Material): S_R = max_{B_R(p)} (N + beta), smallest R >= (|a-p| + |b-p| + S_R Dt)/2,
#       ellipsoid E = {|q-a| + |q-b| <= S_R Dt}; factor max_{E} |Riem|_E / |Riem|_E(p).  Here S_R is maximized densely
#       (3D ball sampling + Nelder-Mead), and E is sampled densely (shells x fib(nd) + random interior) with refinement;
#   (3) the TRUE causal diamond J+(a) n J-(b): its slice at coordinate time t is the region enclosed by the front of the
#       future light cone of a (null geodesics from a) intersected with the region enclosed by the front of the past
#       light cone of b.  Null rays are integrated with t as parameter (vectorized RK4):
#            dxi/dt = -beta e_x - (N^2/A) p,  dp/dt = -p_x v grad f + A grad N / N,  A = p_t - beta p_x < 0,
#       nd rays from each end, nt time slices; each front is replaced by its convex hull (convexity is checked) and the
#       slice by the intersection of the two hulls; the maximum of |Riem|_E is taken over (i) the front points of one
#       cone that lie inside the other hull, (ii) the corner 2-sphere where the two cones meet (the point where each ray
#       leaves the other cone's region, interpolated in t; refined with extra rays around the best corner point),
#       (iii) the tips a, b and random interior points.  This includes the variation of N and of beta.
#   (4) the paper's flat image (drift beta(p)/N(p)), densely sampled, for reference.
# Tests: tests/test_fronts27.py (constant fields: true diamond = flat image), tests/test_rays27.py (exact hyperbolic
# arrival times for a linear lapse; Randers minimality with a shift).
# Usage: python -I nvar27.py <curvature/RG.pkl> <verify/r45/table_pairs.json> <nd> <nt> [row names, comma separated] [out.json]
import sys, os, json, time
import numpy as np, sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from scipy.spatial import Delaunay, ConvexHull
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diamond24 as D            # loads sys.argv[1] with the sympy-only allowlist

EPS = 0.1
x, y, z = D.x, D.y, D.z
r = sp.sqrt(x**2 + y**2 + z**2)
F = lambda u_, sig=8: (sp.tanh(sig*(u_ + 1)) - sp.tanh(sig*(u_ - 1)))/(2*sp.tanh(sig))
bump = lambda A: 1 + A*sp.exp(-(r - 1)**2/sp.Float(0.09))
ROWS = {}
for v in (0.1, 0.5, 1, 2, 5, 10): ROWS['alc v=%g' % v] = (F(r), sp.Integer(1), v)
for ak in (2, 4, 8): ROWS['ripple ak=%g' % ak] = (F(r + sp.Rational(ak, 8)*sp.sin(8*x)), sp.Integer(1), 2)
for n in (4, 16):
    rs = np.linspace(0.7, 1.3, n); ROWS['steps n=%d' % n] = (sum(F(r/sp.Float(R0), 16) for R0 in rs)/n, sp.Integer(1), 2)
for a_ in (0.25, 0.05): ROWS['oblate a=%g' % a_] = (F(sp.sqrt((x/a_)**2 + y**2 + z**2)), sp.Integer(1), 2)
for A in (1, 3, 10, 30, 100, 300): ROWS['lapse A=%g v=2' % A] = (F(r), bump(A), 2)
for v in (0.5, 5): ROWS['lapse A=100 v=%g' % v] = (F(r), bump(100), v)


class Fields:
    """f, grad f, N, grad N (vectorized) from first-derivative lambdas (independent of the curvature pickle)"""
    def __init__(self, fexpr, Nexpr, v):
        X = [x, y, z]; self.v = v
        self.lf = sp.lambdify((x, y, z), [fexpr] + [sp.diff(fexpr, a) for a in X], 'numpy')
        self.lN = sp.lambdify((x, y, z), [Nexpr] + [sp.diff(Nexpr, a) for a in X], 'numpy')
    def __call__(self, Q):
        Q = np.atleast_2d(Q); sh = Q[:, 0].shape
        a = [np.broadcast_to(np.asarray(t, float), sh) for t in self.lf(Q[:, 0], Q[:, 1], Q[:, 2])]
        b = [np.broadcast_to(np.asarray(t, float), sh) for t in self.lN(Q[:, 0], Q[:, 1], Q[:, 2])]
        return a[0], np.stack(a[1:], 1), b[0], np.stack(b[1:], 1)
    def speed(self, Q):
        f, _, N, _ = self(Q); return N + self.v*(1 - f)


def setup(name, J):
    fexpr, Nexpr, v = ROWS[name]
    cfg = D.Config(name, fexpr, Nexpr, v); fl = Fields(fexpr, Nexpr, v)
    p = np.array([J[name]['p'][0], J[name]['p'][1], 0.0])
    R, G, f, N = cfg.fields(p[None, :]); rho_p = float(np.sqrt((R**2).sum((0, 1, 2, 3)))[0])
    eta, zb = D.eta_best(G, np.array([rho_p])); z0 = float(zb[0])
    e = D.best_direction(G[:, :, 0], z0) if z0 > 0 else np.zeros(3)
    U = np.concatenate([[np.cosh(z0)], np.sinh(z0)*e])
    lE = rho_p**-0.5; lu = D.norm_in(R[..., 0], U)**-0.5
    return dict(name=name, cfg=cfg, fl=fl, v=v, p=p, rho=rho_p, eta=float(eta[0]), z=z0, e=e, U=U, lE=lE, lu=lu)


def endpoints(S, tau):
    """own integration of the timelike geodesic through p with Eulerian velocity U over |s| <= tau"""
    fl, v, p, U = S['fl'], S['v'], S['p'], S['U']
    f0, _, N0, _ = fl(p[None]); f0, N0 = float(f0[0]), float(N0[0])
    pt = -N0*U[0] + v*(1 - f0)*U[1]
    out = {}
    for sg in (1, -1):
        def rhs(s_, Y, sg=sg):
            f, gf, N, gN = fl(Y[None, :3]); f, gf, N, gN = float(f[0]), gf[0], float(N[0]), gN[0]
            beta = v*(1 - f); A = sg*pt - beta*Y[3]
            return np.r_[beta*A/N**2 + Y[3], Y[4], Y[5], A*Y[3]*v*gf/N**2 - A*A*gN/N**3, -A/N**2]
        sol = solve_ivp(rhs, (0, tau), np.r_[p, sg*U[1:], 0.0], method='DOP853', rtol=1e-12, atol=1e-14)
        out[sg] = (sol.y[:3, -1].copy(), float(sol.y[6, -1]))
    (a, ta), (b, tb) = out[-1], out[1]
    assert ta < 0 < tb
    return a, b, ta, tb


def ball_max_speed(S, c, R, extra=()):
    """max of N + beta over the closed ball B_R(c): dense sampling + Nelder-Mead refinement (projected to the ball)"""
    Q = D.ball_points(c, R, nsurf=4000, nshell=(1.0, 0.8, 0.6, 0.4, 0.2), nint=3000)
    s = S['fl'].speed(Q); best = s.max()
    def neg(q):
        d = q - c; rr = np.linalg.norm(d)
        if rr > R: q = c + d*R/rr
        return -S['fl'].speed(q[None])[0]
    for q0 in list(Q[np.argsort(s)[-3:]]) + list(extra):
        res = minimize(neg, q0, method='Nelder-Mead', options={'xatol': 1e-9*R, 'fatol': 1e-13, 'maxiter': 800})
        best = max(best, -res.fun)
    return float(best)


def containment(S, a, b, Dt):
    p = S['p']; da, db = np.linalg.norm(a - p), np.linalg.norm(b - p); R = (da + db)/2
    for _ in range(200):
        Smax = ball_max_speed(S, p, R); Rn = (da + db + Smax*Dt)/2*(1 + 1e-9)
        if abs(Rn - R) < 1e-13*max(R, 1e-300): R = Rn; break
        R = Rn
    return R, Smax


def ellipsoid_points(a, b, Aax, nd=3000, shells=(1.0, 0.97, 0.92, 0.85, 0.7, 0.5, 0.3), nint=20000, seed=3):
    m = (a + b)/2; c = np.linalg.norm(b - a)/2; u = (b - a)/(2*c) if c > 0 else np.array([1.0, 0, 0])
    Bax = np.sqrt(max(Aax**2 - c**2, 0.0))
    w1 = np.cross(u, [0, 0, 1.0]);
    if np.linalg.norm(w1) < 1e-8: w1 = np.cross(u, [0, 1.0, 0])
    w1 /= np.linalg.norm(w1); w2 = np.cross(u, w1)
    Sph = D.fib(nd); pts = [m[None]]
    for s_ in shells: pts.append(m + s_*(np.outer(Sph[:, 0]*Aax, u) + np.outer(Sph[:, 1]*Bax, w1) + np.outer(Sph[:, 2]*Bax, w2)))
    rng = np.random.default_rng(seed); g = rng.normal(size=(nint, 3)); g /= np.linalg.norm(g, axis=1)[:, None]
    g *= rng.random(nint)[:, None]**(1/3)
    pts.append(m + np.outer(g[:, 0]*Aax, u) + np.outer(g[:, 1]*Bax, w1) + np.outer(g[:, 2]*Bax, w2))
    return np.vstack(pts)


def ellipsoid_factor(S, a, b, Aax):
    """max |Riem|_E over E = {|q-a|+|q-b| <= 2 Aax} / |Riem|_E(p): dense sampling, then Nelder-Mead in the unit-ball
    parametrization q = m + M w, w = u/max(1,|u|) (every trial point lies in E)"""
    cfg, rho_p = S['cfg'], S['rho']
    m = (a + b)/2; c = np.linalg.norm(b - a)/2; ua = (b - a)/(2*c) if c > 0 else np.array([1.0, 0, 0])
    Bax = np.sqrt(max(Aax**2 - c**2, 0.0))
    w1 = np.cross(ua, [0, 0, 1.0])
    if np.linalg.norm(w1) < 1e-8: w1 = np.cross(ua, [0, 1.0, 0])
    w1 /= np.linalg.norm(w1); w2 = np.cross(ua, w1); M = np.column_stack([Aax*ua, Bax*w1, Bax*w2])
    Q = ellipsoid_points(a, b, Aax); rr = cfg.rho(Q); best = rr.max()
    assert np.all(np.linalg.norm(Q - a, axis=1) + np.linalg.norm(Q - b, axis=1) <= 2*Aax*(1 + 1e-9))
    def qmap(u):
        nu = np.linalg.norm(u); return m + M @ (u/max(1.0, nu))
    def neg(u): return -cfg.rho(qmap(u)[None])[0]
    Minv = np.linalg.inv(M)
    for q0 in Q[np.argsort(rr)[-6:]]:
        res = minimize(neg, Minv @ (q0 - m), method='Nelder-Mead', options={'xatol': 1e-10, 'fatol': 1e-14, 'maxiter': 2000})
        q = qmap(res.x); assert np.linalg.norm(q - a) + np.linalg.norm(q - b) <= 2*Aax*(1 + 1e-9)
        best = max(best, -res.fun)
    return float(best/rho_p)


def null_fronts(S, start, t_from, t_to, nd, nt):
    """positions of the nd null rays from (t_from, start) at nt+1 equally spaced coordinate times up to t_to (RK4)"""
    return null_fronts_dirs(S, start, t_from, t_to, D.fib(nd), nt)


def null_fronts_dirs(S, start, t_from, t_to, k, nt):
    fl, v = S['fl'], S['v']; nd = len(k)
    f0, _, N0, _ = fl(start[None]); f0, N0 = float(f0[0]), float(N0[0])
    pt = -N0 + v*(1 - f0)*k[:, 0]                       # Eulerian energy 1, momentum k (future-directed, A = -N0 < 0)
    def rhs(Y):
        q, pp = Y[:, :3], Y[:, 3:]; f, gf, N, gN = fl(q); beta = v*(1 - f); A = pt - beta*pp[:, 0]
        dq = -(N**2/A)[:, None]*pp; dq[:, 0] -= beta
        dp = -(pp[:, 0]*v)[:, None]*gf + (A/N)[:, None]*gN
        return np.hstack([dq, dp])
    Y = np.hstack([np.repeat(start[None], nd, 0), k.copy()]); h = (t_to - t_from)/nt; out = [Y[:, :3].copy()]
    for _ in range(nt):
        k1 = rhs(Y); k2 = rhs(Y + h/2*k1); k3 = rhs(Y + h/2*k2); k4 = rhs(Y + h*k3)
        Y = Y + h/6*(k1 + 2*k2 + 2*k3 + k4); out.append(Y[:, :3].copy())
    # null check
    q, pp = Y[:, :3], Y[:, 3:]; f, _, N, _ = fl(q); A = pt - v*(1 - f)*pp[:, 0]
    nerr = np.abs(A**2/N**2 - (pp**2).sum(1)).max()
    return np.array(out), nerr


def hull_g(H, Q):
    """signed inside-ness of points Q w.r.t. a convex hull: -max over facets of (n.q + d) (> 0 inside, ~distance)"""
    return -(H.equations[:, :3] @ Q.T + H.equations[:, 3:4]).max(0)


def corners(F_own, hulls_other, idx_other):
    """for each ray of one cone (positions F_own[j], j = 0..nt), the point where it leaves the region of the other cone:
    g_j = hull_g(other hull at the same time, ray point); first sign change + -> -, linear interpolation in t"""
    nt = len(F_own) - 1; nd = F_own.shape[1]; G = np.full((nt + 1, nd), np.nan)
    for j in range(nt + 1):
        H = hulls_other.get(idx_other(j))
        if H is not None: G[j] = hull_g(H, F_own[j])
    out = []
    for k in range(nd):
        g = G[:, k]; ok = np.where(np.isfinite(g))[0]
        for j0, j1 in zip(ok[:-1], ok[1:]):
            if g[j0] >= 0 > g[j1]:
                lam = g[j0]/(g[j0] - g[j1]); out.append(F_own[j0, k] + lam*(F_own[j1, k] - F_own[j0, k])); break
    return np.array(out), G


def true_factor(S, a, b, ta, tb, nd=2000, nt=120, nint=300, seed=5, refine=True):
    """max |Riem|_E over the true causal diamond J+(a) n J-(b) (projected to space), relative to |Riem|_E(p)"""
    cfg, rho_p = S['cfg'], S['rho']
    Fa, ea = null_fronts(S, a, ta, tb, nd, nt)            # Fa[j] at t = ta + j h
    Fb, eb = null_fronts(S, b, tb, ta, nd, nt)            # Fb[j] at t = tb - j h  ->  slice j of Fa pairs with Fb[nt-j]
    HA = {j: ConvexHull(Fa[j]) for j in range(1, nt + 1)}  # Fa[0] = a (degenerate)
    HB = {j: ConvexHull(Fb[j]) for j in range(1, nt + 1)}
    nonconvex = max(max(nd - len(H.vertices) for H in HA.values()), max(nd - len(H.vertices) for H in HB.values()))
    rng = np.random.default_rng(seed); cand = []
    for j in range(1, nt):
        A_ = Fa[j]; B_ = Fb[nt - j]; hA, hB = HA[j], HB[nt - j]
        inA = A_[hull_g(hB, A_) >= 0]; inB = B_[hull_g(hA, B_) >= 0]
        lo = np.minimum(A_.min(0), B_.min(0)); hi = np.maximum(A_.max(0), B_.max(0))
        R_ = lo + (hi - lo)*rng.random((nint, 3)); R_ = R_[(hull_g(hA, R_) >= 0) & (hull_g(hB, R_) >= 0)]
        cand += [inA, inB, R_]
    # corner 2-sphere (where the two light cones meet), from both sides
    CA, _ = corners(Fa, HB, lambda j: nt - j); CB, _ = corners(Fb, HA, lambda j: nt - j)
    cand.append(np.vstack([a, b]))                         # the tips (extreme points for timelike directions)
    C = np.vstack(cand); rr = cfg.rho(C); k = int(np.argmax(rr))
    rA = cfg.rho(CA) if len(CA) else np.array([0.0]); rB = cfg.rho(CB) if len(CB) else np.array([0.0])
    best = max(rr[k], rA.max(), rB.max())
    out = dict(factor=float(best/rho_p), cones=float(rr[k]/rho_p), cornerA=float(rA.max()/rho_p), cornerB=float(rB.max()/rho_p),
               nerr=max(ea, eb), nonconvex=int(nonconvex), ncand=len(C), ncorner=(len(CA), len(CB)))
    if refine:
        # local refinement on the corner: extra rays in a cap around the direction of the best corner point of each side
        for side, Fown, Hoth, Cc, rc, start, t0_, t1_ in (('A', Fa, HB, CA, rA, a, ta, tb), ('B', Fb, HA, CB, rB, b, tb, ta)):
            if len(Cc) == 0: continue
            kk = D.fib(nd); g = np.full(nd, -np.inf)
            # identify the ray of the best corner point: nearest ray position at the exit slice
            q = Cc[int(np.argmax(rc))]; dist = np.min(np.linalg.norm(Fown[1:] - q[None, None, :], axis=2), axis=0); k0 = int(np.argmin(dist))
            cap = 3.5*np.sqrt(4*np.pi/nd)
            ax = kk[k0]; w1 = np.cross(ax, [0.3, 0.5, 0.8]); w1 /= np.linalg.norm(w1); w2 = np.cross(ax, w1)
            ang = cap*np.sqrt(rng.random(nd)); ph = 2*np.pi*rng.random(nd)
            dirs = np.cos(ang)[:, None]*ax + np.sin(ang)[:, None]*(np.cos(ph)[:, None]*w1 + np.sin(ph)[:, None]*w2)
            Floc, _ = null_fronts_dirs(S, start, t0_, t1_, dirs, nt)
            Cl, _ = corners(Floc, Hoth, lambda j: nt - j)
            if len(Cl): out['refine' + side] = float(cfg.rho(Cl).max()/rho_p); out['factor'] = max(out['factor'], out['refine' + side])
    return out


def flat_image_factor(S, tau, nd=3000, nint=60000):
    """the paper's flat image (drift beta(p)/N(p)), dense, for reference"""
    f, _, N, _ = S['fl'](S['p'][None]); drift = S['v']*(1 - float(f[0]))/float(N[0])
    Q, _ = D.diamond_points(S['p'], tau, S['z'], S['e'], drift, nsurf=nd, nint=nint)
    return float(S['cfg'].rho(Q).max()/S['rho'])


if __name__ == '__main__':
    J = json.load(open(sys.argv[2])); nd, nt = int(sys.argv[3]), int(sys.argv[4]); RES = {}
    names = sys.argv[5].split(',') if len(sys.argv) > 5 else list(ROWS)
    for name in names:
        t0 = time.time(); S = setup(name, J)
        line = '%-18s zeta=%.3f N(p)=%.3f lu/lE=%.4f' % (name, S['z'], float(S['fl'](S['p'][None])[2][0]), S['lu']/S['lE'])
        for lab, tau in (('tau0', EPS*S['lu']), ('tauE', EPS*S['lE'])):
            a, b, ta, tb = endpoints(S, tau); Dt = tb - ta
            R, Smax = containment(S, a, b, Dt)
            fe = ellipsoid_factor(S, a, b, Smax*Dt/2)
            tf = true_factor(S, a, b, ta, tb, nd=nd, nt=nt)
            fi = flat_image_factor(S, tau)
            line += ' | %s: Dt=%.6g R/Rball=%.3f ell=%.4f true=%.4f [cones %.4f cornA %.4f cornB %.4f refA %.4f refB %.4f] img=%.4f (nerr %.0e, nonconv %d)' % (
                lab, Dt, R/(np.cosh(S['z'])*EPS*S['lE']), fe, tf['factor'], tf['cones'], tf['cornerA'], tf['cornerB'], tf.get('refineA', np.nan), tf.get('refineB', np.nan), fi, tf['nerr'], tf['nonconvex'])
            RES.setdefault(name, {})[lab] = dict(Dt=Dt, R=R, Smax=Smax, ell=fe, img=fi, **{k_: (v_ if not isinstance(v_, tuple) else list(v_)) for k_, v_ in tf.items()})
        RES[name].update(zeta=S['z'], eta=S['eta'], lu_lE=S['lu']/S['lE'])
        print(line + '  [%.0f s]' % (time.time() - t0), flush=True)
        if len(sys.argv) > 6: json.dump(RES, open(sys.argv[6], 'w'), indent=1)
