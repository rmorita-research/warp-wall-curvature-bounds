# Cross-check of the closed forms used in tail_rigorous.py against the direct geodesic integration of verify/r35/monopole.py
# (independent code: 4-index boost of the full Riemann tensor, RK4 geodesic): ell_u(p), kappa_adm and C2 at sample x.
import os, sys, numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, '..', 'r35')); sys.path.insert(0, here)
argv = sys.argv; sys.argv = ['x']; import monopole as M; sys.argv = argv
z = np.arctanh(0.25); S = np.sinh(z)**2
def P(wr2, wt2): return 8*(4*wr2**2 - 4*wr2*wt2 + 4*wr2 + 10*wt2**2 + 10*wt2 + 3)
for sg in (1, -1):
    for x in (2, 5, 20, 1000):
        # direct check of P at p against the 4-index boost
        c = float(sg); r = x; xv = np.array([r, 0, 0.]); e = np.array([1., 0, 0]) if sg > 0 else np.array([0., 1, 0])
        N, gN, Gm, Rm = M.fields(xv, c); U = np.r_[np.cosh(z), np.sinh(z)*e]
        k = c/(N*r**3); wr2, wt2 = (S, 0.) if sg > 0 else (0., S)
        print('c=%+d x=%-5g |Riem|_u: closed form %.10e  direct %.10e' % (sg, x, abs(k)*np.sqrt(P(wr2, wt2)), M.rho_u(Rm, U)))
# C2 and kappa_adm from the closed forms (point evaluation on the swept range) versus the RK4 integration
import tail_rigorous as T
from mpmath import iv
for sg in (1, -1):
    m = T.MODELS[sg]
    for x in (2, 5, 20, 1000):
        u = 1.0/x; eps = min(0.1, 0.42/np.sqrt(x)); k8eta, C2, kad, d, le = M.run(float(sg), x, eps, m=400)
        rlo, rhi = M.RMIN, None
        rs = np.linspace(rlo, 1 + (1 - rlo) if sg > 0 else 1.02, 2001)
        def ev(fn, rr): return float(fn(iv.mpf(u), iv.mpf(rr), T.S, iv.mpf(sg)).mid)
        g = max(abs(ev(m['gss'], rr)) for rr in rs[::20])
        N0 = 1 + sg*u
        print('c=%+d x=%-5g C2: closed form (on a slightly wider range) %.4e   RK4 %.4e' % (sg, x, g*N0**2/(24*u**2)*u, C2))
