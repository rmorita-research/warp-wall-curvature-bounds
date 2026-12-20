# Review 25, N3: edge pairs above the threshold depth (shallower) satisfy the scale-invariant diamond condition only at
# smaller eps; the bound of Lemma 1 there is weaker by (0.1/eps)^2, so the threshold depth gives the strongest bound.
# Same setting and pair as verify/r44/edge_threshold.py (R/W = 100, cos^2, N = 1, inner edge, ball radius cosh(z) eps ell_E).
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, '..', 'r44', 'edge_threshold.py')).read().split('for N0, v in')[0]
__file__ = os.path.join(here, '..', 'r44', 'edge_threshold.py'); exec(src)
def factor_eps(N0, v, d, eps):
    p = np.array([[0.0, Rw - 0.5 + d, 0.0]]); rho, G = fields(N0, v, p); G = G[..., 0]
    best, zb = 0, 0
    for zz in Zg:
        c, s = np.cosh(zz), np.sinh(zz)
        val = (-(c*c*G[0, 0]) + 2*c*s*np.abs(D @ G[0, 1:]) - s*s*np.einsum('ei,ij,ej->e', D, G[1:, 1:], D)).max()*np.exp(-8*zz)
        if val > best: best, zb = val, zz
    lE = rho[0]**-0.5; rad = np.cosh(zb)*eps*lE
    Q = np.vstack([p + u_*rad, p + u_*(rr_[:, None]*rad)]); rq, _ = fields(N0, v, Q)
    return best/rho[0], lE, rq.max()/rho[0]
K = 459/(112*np.pi**2)
for v in (0.5, 2, 10):
    row = []
    for d in (0.001, 0.003, 0.01, 0.02):
        lo, hi = 0.003, 0.1
        if 0.1**2*factor_eps(1, v, d, 0.1)[2] <= 0.02: lo = 0.1
        else:
            for _ in range(30):
                mid = 0.5*(lo + hi)
                if mid**2*factor_eps(1, v, d, mid)[2] <= 0.02: lo = mid
                else: hi = mid
        eta, lE, _ = factor_eps(1, v, d, lo)
        row.append('d=%.3fW: eps=%.4f W<=%.3g' % (d, lo, lo**-2*np.sqrt(8*np.pi*K/eta)/lE))
    print('v=%-4g ' % v + '  '.join(row), flush=True)
