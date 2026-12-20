# Review 32, item S10: admissibility of the segments of the maximizing observers at the tail points (0,y,0)
# of the Table III profile F (unit lapse). Far from the wall the metric is flat to ~1e-18, so the segment is a
# straight line in the lab frame: x(tau) = p + sinh(zeta) e tau, t = cosh(zeta) tau, i.e. comoving position
# xi(tau) = p + (sinh(zeta) e - v cosh(zeta) e_x) tau (the bubble moves at v). Along it we evaluate
# |Riem|_u = Euclidean norm of the Riemann tensor in the frame of u (Eulerian-frame components from the
# curvature code of numerics/lam.py, boosted), and kappa_adm = min_tau l_u(gamma(tau)) / l_u(p),
# l_u = |Riem|_u^{-1/2}, tau_0 = eps l_u(p), eps = 0.1. Observer (e, zeta) maximized continuously as in edge_cont.py,
# with e oriented so that the signed -G(u,u) attains the maximum (review 33, item 8; the first version printed an
# unoriented e). Straight-line approximation, unit lapse, three speeds: a check of these segments only.
import sys, os, warnings
warnings.filterwarnings('ignore')
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', '..', 'numerics')); os.chdir(os.path.join(here, '..', '..'))
from lam import *
from scipy.optimize import minimize
r = sp.sqrt(x**2 + y**2 + z**2)
F = sp.cosh(8)**2/(sp.cosh(8*(r + 1))*sp.cosh(8*(r - 1)))
jf = jets(F); jN = jets(sp.Integer(1))
def RG(q, v):
    a = [float(t) for t in jf(*q)]; b = [float(t) for t in jN(*q)]
    args = [b[0], a[0], v, *a[1:4], *a[4:10], *b[1:4], *b[4:10]]
    return np.array(Rl(*args), dtype=float), np.array(Gl(*args), dtype=float)
def frame(e, zz):
    e = e/np.linalg.norm(e); c, s = np.cosh(zz), np.sinh(zz)
    t1 = np.cross(e, [0, 0, 1.]) if abs(e[2]) < 0.9 else np.cross(e, [1., 0, 0]); t1 /= np.linalg.norm(t1); t2 = np.cross(e, t1)
    return np.array([[c, *(s*e)], [s, *(c*e)], [0, *t1], [0, *t2]])
def rho_u(Rm, L):
    return np.sqrt((np.einsum('ai,bj,ck,dl,ijkl->abcd', L, L, L, L, Rm)**2).sum())
def val(G, e, zz):
    e = e/np.linalg.norm(e); c, s = np.cosh(zz), np.sinh(zz)
    return (-(c*c*G[0, 0]) + 2*c*s*abs(G[0, 1:] @ e) - s*s*(e @ G[1:, 1:] @ e))*np.exp(-8*zz)
def best_obs(G):
    cands = []
    for e in list(DIRS) + [np.eye(3)[i]*sg for i in range(3) for sg in (1, -1)]:
        for zz in np.linspace(0, 2, 41): cands.append((val(G, e, zz), e, zz))
    cands.sort(key=lambda t: -t[0]); out = cands[0]
    for _, e, z0 in cands[:8]:
        th, ph = np.arccos(np.clip(e[2], -1, 1)), np.arctan2(e[1], e[0])
        E = lambda p: np.array([np.sin(p[0])*np.cos(p[1]), np.sin(p[0])*np.sin(p[1]), np.cos(p[0])])
        rr = minimize(lambda p: -val(G, E(p), abs(p[2])), [th, ph, z0], method='Nelder-Mead', options=dict(xatol=1e-10, fatol=1e-30, maxiter=20000))
        if -rr.fun > out[0]: out = (-rr.fun, E(rr.x), abs(rr.x[2]))
    # val() uses |G_ne . e|; orient e so that the boost direction is the one that attains it (G_ne . e <= 0),
    # and check that the signed -G(u,u) e^{-8 zeta} of that observer equals the maximized value
    h, e, zz = out
    if G[0, 1:] @ e > 0: e = -e
    c, s = np.cosh(zz), np.sinh(zz)
    signed = -(c*c*G[0, 0] + 2*c*s*(G[0, 1:] @ e) + s*s*(e @ G[1:, 1:] @ e))*np.exp(-8*zz)
    assert abs(signed - h) <= 1e-9*abs(h), (signed, h)
    return h, e, zz
eps = 0.1
for v in (0.5, 2, 5):
    for yy in (3., 4.):
        p = np.array([0., yy, 0.])
        Rm, G = RG(p, v)
        h, e, zz = best_obs(G)
        L = frame(e, zz); r0 = rho_u(Rm, L); tau0 = eps/np.sqrt(r0)
        d = np.sinh(zz)*e - v*np.cosh(zz)*np.array([1., 0, 0])
        taus = np.concatenate([np.linspace(-1, 1, 2001)*min(tau0, 5.), np.linspace(-1, 1, 201)*tau0])
        mx = max(rho_u(RG(p + t*d, v)[0], L) for t in taus)
        print('v=%-4g y=%g  eta=%.5f  e=(%+.3f,%+.3f,%+.3f) zeta=%.4f  tau0=%.3e  kappa_adm=%.5f'
              % (v, yy, h/np.sqrt((Rm**2).sum()), *e, zz, tau0, np.sqrt(r0/mx)))
