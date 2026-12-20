# Review 23, N1(c): curvature in the causal diamond of the sampling segment at the best pointwise pair
# (smallest Lambda_pt) of the numerical configurations of Sec. VII (unit-lapse Alcubierre walls, sigma=8, and
# the lapse bump N = 1 + A exp(-(r-1)^2/0.09) at v=2). The diamond of a segment of half-length tau0 = eps*ell_u(p)
# lies within about cosh(zeta)*tau0 of p; we report max |Riem|_E over the ball of radius cosh(zeta)*eps*ell_E(p) >= that
# radius (at the pairs used ell_u/ell_E = 0.94-1.00, verify/r45/table_pairs.log, so the ball is up to 7% larger) divided by |Riem|_E(p) (flat-space estimate of the diamond; |Riem| in the
# Eulerian frame). The diamond condition of Sec. II is factor <= 0.02/eps^2 (verify/r44 checks all configurations).
import sys, os
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(here, '..', '..')
sys.path.insert(0, os.path.join(root, 'numerics')); os.chdir(root)
from lam import *
def fields(fexpr, Nexpr, v, P):
    jf = jets(fexpr); jN = jets(Nexpr)
    a = [np.broadcast_to(np.asarray(t, float), P[:, 0].shape) for t in jf(P[:, 0], P[:, 1], P[:, 2])]
    b = [np.broadcast_to(np.asarray(t, float), P[:, 0].shape) for t in jN(P[:, 0], P[:, 1], P[:, 2])]
    args = [b[0], a[0], np.full_like(a[0], v), *a[1:4], *a[4:10], *b[1:4], *b[4:10]]
    R = np.array([np.broadcast_to(np.asarray(t, float), a[0].shape) for t in np.array(Rl(*args), dtype=object).ravel()]).reshape(4, 4, 4, 4, -1)
    G = np.array([[np.broadcast_to(np.asarray(t, float), a[0].shape) for t in row] for row in Gl(*args)])
    return R, G
def eta_best(G, rho):
    Gnn = G[0, 0]; Gne = np.einsum('ei,ik->ek', DIRS, G[0, 1:]); Gee = np.einsum('ei,ijk,ej->ek', DIRS, G[1:, 1:], DIRS)
    best = np.maximum(-Gnn, 0); zb = np.zeros_like(best)
    for zz in Z:
        c, sh = np.cosh(zz), np.sinh(zz)
        val = (-(c*c*Gnn) + 2*c*sh*np.abs(Gne) - sh*sh*Gee).max(0)*np.exp(-8*zz)
        zb = np.where(val > best, zz, zb); best = np.maximum(best, val)
    return best/np.maximum(rho, 1e-300), zb
def check(name, fexpr, Nexpr, v, eps=0.1):
    xs = np.linspace(-1.6, 1.6, 257); ys = np.linspace(0.002, 1.6, 129); X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
    R, G = fields(fexpr, Nexpr, v, P); rho = np.sqrt((R**2).sum((0, 1, 2, 3)))
    eta, zb = eta_best(G, rho)
    ok = rho > 1e-6*rho.max()
    lam = np.full(rho.shape, np.inf); lam[ok] = LAM0/np.sqrt(eta[ok])/np.sqrt(rho[ok])*np.sqrt(rho.max())/np.sqrt(rho.max())
    # Lambda_pt in units of ell_E: Lambda = eps^-2 sqrt(8 pi K/eta) is scale-free; the best pair is the max of eta
    k = np.argmax(np.where(ok, eta, -1)); p = P[k]; lE = rho[k]**-0.5; z0 = zb[k]
    rad = np.cosh(z0)*eps*lE
    u = np.random.default_rng(0).normal(size=(6000, 3)); u /= np.linalg.norm(u, axis=1)[:, None]
    rr = rad*np.random.default_rng(1).random(6000)**(1/3)
    Q = np.vstack([p + u*rad, p + u*rr[:, None]])
    Rq, _ = fields(fexpr, Nexpr, v, Q); rq = np.sqrt((Rq**2).sum((0, 1, 2, 3)))
    print('%-22s best pair p=(%.4f,%.4f) eta=%.5f zeta=%.3f ell_E=%.4f  diamond radius=%.4f  max|Riem| in diamond / |Riem|(p) = %.3f'
          % (name, p[0], p[1], eta[k], z0, lE, rad, rq.max()/rho[k]))
    # sensitivity to the tolerance: factor at smaller eps (the diamond radius scales with eps)
    out = []
    for e2 in (0.07, 0.05, 0.03, 0.02):
        rad2 = np.cosh(z0)*e2*lE; Q2 = np.vstack([p + u[:3000]*rad2, p + u[3000:]*rad2*np.random.default_rng(2).random(3000)[:, None]**(1/3)])
        Rq2, _ = fields(fexpr, Nexpr, v, Q2); out.append('eps=%.2f: %.3f' % (e2, np.sqrt((Rq2**2).sum((0, 1, 2, 3))).max()/rho[k]))
    print('%-22s   factor at smaller eps: %s' % ('', ', '.join(out)))
r = sp.sqrt(x**2 + y**2 + z**2)
F = lambda u_, sig=8: (sp.tanh(sig*(u_ + 1)) - sp.tanh(sig*(u_ - 1)))/(2*sp.tanh(sig))
for v in (0.5, 2, 5): check('Alcubierre v=%g' % v, F(r), sp.Integer(1), v)
for A in (10, 30, 100): check('lapse bump A=%g v=2' % A, F(r), 1 + A*sp.exp(-(r - 1)**2/sp.Float(0.09)), 2)
