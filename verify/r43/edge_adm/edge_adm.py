# Round 23: are the wall-edge points (n_x = 0) with ratio near 0.0329 admissible in the sense of Assumption 1?
# Thin spherical wall, f = phi((R - r)/W), phi' = 2 cos^2(pi tau) on |tau| < 1/2 (the paper's C^2 profile), lapse N.
# Comoving metric ds^2 = -N^2 dt^2 + (dxi + v w dt)^2 + dy^2 + dz^2, w = 1 - f.  Eulerian frame n = (d_t - v w d_xi)/N.
# Curvature: Lemma 2 (curvlib, checked against direct SymPy in round 22).  Geodesics: Christoffels from the metric.
# Usage: python -I edge_adm.py
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from curvlib import riem_frame, einstein

K = 459 / (112 * np.pi**2)          # Fewster-Eveson constant used in the paper
HF = 1 / (18.63 * 3125 / 27)        # 1/(c_F K_8)
EPS, EPS0 = 0.1, 0.11

class Wall:
    def __init__(self, v, R=100.0, W=1.0, lapse=None):
        self.v, self.R, self.W = v, R, W
        self.lapse = lapse if lapse is not None else (lambda X: (1.0, np.zeros(3), np.zeros((3, 3))))

    def prof(self, tau):
        if tau <= -0.5: return 0.0, 0.0, 0.0
        if tau >= 0.5: return 1.0, 0.0, 0.0
        return (tau + 0.5 + np.sin(2*np.pi*tau)/(2*np.pi), 1 + np.cos(2*np.pi*tau), -2*np.pi*np.sin(2*np.pi*tau))

    def fields(self, X):
        X = np.asarray(X, float); r = np.linalg.norm(X); xh = X / r
        s = self.R - r; tau = s / self.W
        ph, ph1, ph2 = self.prof(tau)
        ds = -xh; Hs = -(np.eye(3) - np.outer(xh, xh)) / r
        f = ph; df = ph1 * ds / self.W
        h = ph2 * np.outer(ds, ds) / self.W**2 + ph1 * Hs / self.W
        N, dN, m = self.lapse(X)
        return f, df, h, N, dN, m

    def frame_curv(self, X):
        f, df, h, N, dN, m = self.fields(X)
        Rf = riem_frame(1 - f, df, h, N, dN, m, self.v)
        return Rf, einstein(Rf), N, f

    def metric(self, X):
        f, df, h, N, dN, m = self.fields(X)
        v = self.v; w = 1 - f; dw = -df
        g = np.array([[-N**2 + v**2 * w**2, v * w, 0, 0], [v * w, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        dg = np.zeros((4, 4, 4))      # dg[k] = d_k g, k = 0 (t), 1..3 (xi, y, z)
        for k in range(3):
            dg[k + 1, 0, 0] = -2 * N * dN[k] + 2 * v**2 * w * dw[k]
            dg[k + 1, 0, 1] = dg[k + 1, 1, 0] = v * dw[k]
        return g, dg, N, w

    def rhs(self, tau, Y):
        x, u = Y[:4], Y[4:]
        g, dg, N, w = self.metric(x[1:])
        gi = np.linalg.inv(g)
        # Gamma^mu_ab = 1/2 g^{mu nu}(d_a g_{nu b} + d_b g_{nu a} - d_nu g_ab)
        T = np.einsum('anb->nab', dg) + np.einsum('bna->nab', dg) - dg      # [nu, a, b]
        Gam = 0.5 * np.einsum('mn,nab->mab', gi, T)
        acc = -np.einsum('mab,a,b->m', Gam, u, u)
        return np.concatenate([u, acc])

def boost_matrix(U):
    g0 = U[0]; b = U[1:] / g0; b2 = b @ b
    L = np.zeros((4, 4)); L[0, 0] = g0; L[1:, 0] = g0 * b; L[0, 1:] = g0 * b
    L[1:, 1:] = np.eye(3) + ((g0 - 1) / b2 * np.outer(b, b) if b2 > 0 else 0)
    return L   # columns: new frame vectors in old frame components

def norm_in(Rf, U):
    L = boost_matrix(U)
    Rp = np.einsum('abcd,ai,bj,ck,dl->ijkl', Rf, L, L, L, L)
    return np.sqrt(np.sum(Rp**2))

def obs(zeta, th, ph):
    e = np.array([np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), np.cos(th)])
    return np.concatenate([[np.cosh(zeta)], np.sinh(zeta) * e])

def sup_ratio(Rf, G):
    nE = np.sqrt(np.sum(Rf**2))
    def val(p):
        if p[0] < 0 or p[0] > 2: return -1e9      # keep the rapidity in [0, 2]
        U = obs(*p); return np.exp(-8*p[0]) * (-(U @ G @ U)) / nE
    best = None
    for z in np.linspace(0.0, 0.6, 31):
        for th in np.linspace(0, np.pi, 13):
            for ph in np.linspace(0, 2*np.pi, 25)[:-1]:
                vv = val((z, th, ph))
                if best is None or vv > best[0]: best = (vv, (z, th, ph))
    res = minimize(lambda p: -val(p), best[1], method='Nelder-Mead', options={'xatol': 1e-10, 'fatol': 1e-14, 'maxiter': 4000})
    return -res.fun, res.x, nE

def coord_velocity(U, N, w, v):
    # U = Eulerian-frame components; n = (1/N)(d_t - v w d_xi), E_x = d_xi, E_y = d_y, E_z = d_z
    return np.array([U[0] / N, -v * w * U[0] / N + U[1], U[2], U[3]])

def euler_components(xdot, N, w, v):
    return np.array([N * xdot[0], v * w * xdot[0] + xdot[1], xdot[2], xdot[3]])

def analyse(wall, X0, label):
    Rf, G, N, f = wall.frame_curv(X0)
    val, p, nE = sup_ratio(Rf, G)
    U = obs(*p); lE = nE**-0.5
    nU = norm_in(Rf, U); lu = nU**-0.5; tau0 = EPS * lu
    xd0 = coord_velocity(U, N, 1 - f, wall.v)
    Y0 = np.concatenate([[0.0], X0, xd0])
    ts = np.linspace(0, tau0, 401)
    out = []
    for sgn in (1, -1):
        sol = solve_ivp(wall.rhs, (0, sgn * tau0), Y0, method='DOP853', rtol=1e-12, atol=1e-14, t_eval=sgn * ts)
        out.append(sol)
    taus = np.concatenate([out[1].t[::-1][:-1], out[0].t]); Ys = np.concatenate([out[1].y[:, ::-1][:, :-1], out[0].y], axis=1)
    kap = np.inf; Gs = []; norm_err = 0; depth = []
    for j in range(len(taus)):
        x = Ys[1:4, j]; xd = Ys[4:, j]
        Rj, Gj, Nj, fj = wall.frame_curv(x)
        Uj = euler_components(xd, Nj, 1 - fj, wall.v)
        norm_err = max(norm_err, abs(-Uj[0]**2 + Uj[1:] @ Uj[1:] + 1))
        nj = norm_in(Rj, Uj)
        kap = min(kap, (nU / nj)**0.5 if nj > 0 else np.inf)
        Gs.append(Uj @ Gj @ Uj)
        depth.append(wall.R - np.linalg.norm(x))
    Gs = np.array(Gs); h = taus[1] - taus[0]
    d2 = (Gs[2:] - 2 * Gs[1:-1] + Gs[:-2]) / h**2
    C2 = np.max(np.abs(d2)) * lE**4
    eta0 = val
    bound = 100 * np.sqrt(8 * np.pi * K / (eta0 - C2 / 3800)) if eta0 > C2 / 3800 else np.inf
    zeta = p[0]; e = U[1:] / np.sinh(zeta) if zeta > 0 else np.zeros(3)
    d0 = wall.R - np.linalg.norm(X0); sgn_in = 1.0 if d0 < 0 else -1.0       # move towards the wall's centre line
    Xd = X0 / np.linalg.norm(X0) * (np.linalg.norm(X0) - sgn_in * tau0)
    Rd = wall.frame_curv(Xd)[0]; cdiam = np.sqrt(np.sum(Rd**2)) / nE
    print('%-34s ratio=%.5f  zeta=%.4f e=(%+.3f,%+.3f,%+.3f)  lE/W=%.4f  tau0/W=%.4f  kappa_adm=%.6f  C2=%.3g  '
          'depth range/W=[%.5f,%.5f]  |U|err=%.1e  diamond curv. factor=%.3g  l_E<=%.0f lP  => W<=%.3g lP'
          % (label, val, zeta, *e, lE / wall.W, tau0 / wall.W, kap, C2, min(depth) / wall.W, max(depth) / wall.W,
             norm_err, cdiam, bound, bound * wall.W / lE))
    return val, kap, C2, bound * wall.W / lE

if __name__ == '__main__':
    print('exact edge value 9/(50 sqrt30) = %.6f;  Theorem 1 value 1/(c_F K8) = %.4e;  need kappa_adm >= eps/eps0 = %.4f'
          % (9 / (50 * np.sqrt(30)), HF, EPS / EPS0))
    for v in (0.5, 2.0, 10.0):
        for RW in (100.0, 10.0):
            wall = Wall(v, R=RW, W=1.0)
            for edge in ('outer', 'inner'):
                for u0 in (0.003, 0.01, 0.03, 0.1, 0.2):
                    s = (-0.5 + u0) if edge == 'outer' else (0.5 - u0)
                    r0 = wall.R - s * wall.W
                    X0 = np.array([0.0, r0, 0.0])      # equator: normal -e_y, n_x = 0
                    analyse(wall, X0, 'v=%g R/W=%g %s u0=%g' % (v, RW, edge, u0))
    # smaller depths at the inner edge, and flatter walls
    for RW, u0s in ((100.0, (1e-3, 3e-4)), (1e4, (1e-3, 1e-4, 3e-5))):
        wall = Wall(2.0, R=RW, W=1.0)
        for u0 in u0s:
            X0 = np.array([0.0, wall.R - (0.5 - u0), 0.0])
            analyse(wall, X0, 'v=2 R/W=%g inner u0=%g' % (RW, u0))
    # large constant lapse
    for Nc in (50.0,):
        wall = Wall(2.0, R=100.0, W=1.0, lapse=lambda X, Nc=Nc: (Nc, np.zeros(3), np.zeros((3, 3))))
        for edge in ('outer', 'inner'):
            for u0 in (0.01, 0.03, 0.1):
                s = (-0.5 + u0) if edge == 'outer' else (0.5 - u0)
                X0 = np.array([0.0, wall.R - s, 0.0])
                analyse(wall, X0, 'N=%g v=2 R/W=100 %s u0=%g' % (Nc, edge, u0))
