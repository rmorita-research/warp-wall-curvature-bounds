# Review 24, N6: depth below the inner edge at which edge pairs start to satisfy the diamond condition (factor 2 at
# eps = 0.1; ball of radius cosh(zeta)*0.1*ell_E(p), conservative), and the bound of Lemma 1 there.
# Thin spherical wall f = phi((R - r)/W), phi' = 2 cos^2(pi tau) on |tau| < 1/2, R/W = 100, W = 1, constant lapse.
# Pair: equatorial point (n_x = 0) at depth d inside the wall from the inner edge, observer maximizing e^{-8z} eta.
# W bound from Lemma 1 with C_2 = 0: W <= (W/ell_E) * 100 sqrt(8 pi K / eta) l_P (C_2 <= 0.3 changes it by < 0.1%).
import sys, os
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(here, '..', '..')
sys.path.insert(0, os.path.join(root, 'numerics')); os.chdir(root)
from lam import *
Rw = 100.0
r = sp.sqrt(x**2 + y**2 + z**2); tau = (Rw - r)
phi = sp.Piecewise((0, tau <= -sp.Rational(1, 2)), (1, tau >= sp.Rational(1, 2)), (tau + sp.Rational(1, 2) + sp.sin(2*sp.pi*tau)/(2*sp.pi), True))
jf = jets(phi)
D = np.vstack([fib(2000), np.eye(3), -np.eye(3)]); Zg = np.append(np.linspace(0, 0.5, 501)[1:], 0.5*np.arctanh(0.25))
def fields(N0, v, P):
    jN = jets(sp.Float(N0))
    a = [np.broadcast_to(np.asarray(t, float), P[:, 0].shape) for t in jf(P[:, 0], P[:, 1], P[:, 2])]
    b = [np.broadcast_to(np.asarray(t, float), P[:, 0].shape) for t in jN(P[:, 0], P[:, 1], P[:, 2])]
    args = [b[0], a[0], np.full_like(a[0], v), *a[1:4], *a[4:10], *b[1:4], *b[4:10]]
    R = np.array([np.broadcast_to(np.asarray(t, float), a[0].shape) for t in np.array(Rl(*args), dtype=object).ravel()]).reshape(4, 4, 4, 4, -1)
    G = np.array([[np.broadcast_to(np.asarray(t, float), a[0].shape) for t in row] for row in Gl(*args)])
    return np.sqrt((R**2).sum((0, 1, 2, 3))), G
u_ = np.random.default_rng(0).normal(size=(4000, 3)); u_ /= np.linalg.norm(u_, axis=1)[:, None]
rr_ = np.random.default_rng(1).random(4000)**(1/3)
def pair(N0, v, d):
    p = np.array([[0.0, Rw - 0.5 + d, 0.0]]); rho, G = fields(N0, v, p); G = G[..., 0]
    best, zb = 0, 0
    for zz in Zg:
        c, s = np.cosh(zz), np.sinh(zz)
        val = (-(c*c*G[0, 0]) + 2*c*s*np.abs(D @ G[0, 1:]) - s*s*np.einsum('ei,ij,ej->e', D, G[1:, 1:], D)).max()*np.exp(-8*zz)
        if val > best: best, zb = val, zz
    lE = rho[0]**-0.5; rad = np.cosh(zb)*0.1*lE
    Q = np.vstack([p + u_*rad, p + u_*(rr_[:, None]*rad)]); rq, _ = fields(N0, v, Q)
    return best/rho[0], lE, rq.max()/rho[0]
for N0, v in ((1, 0.5), (1, 2), (1, 10), (50, 2)):
    lo, hi = 1e-3, 0.25
    for _ in range(40):
        mid = 0.5*(lo + hi); _, _, fac = pair(N0, v, mid)
        if fac <= 2: hi = mid
        else: lo = mid
    eta, lE, fac = pair(N0, v, hi)
    print('N=%g v=%-4g threshold depth d*=%.4f W  ratio=%.4f  ell_E/W=%.3f  factor=%.3f  W <= %.3g l_P'
          % (N0, v, hi, eta, lE, fac, 100*np.sqrt(8*np.pi*459/(112*np.pi**2)/eta)/lE), flush=True)
