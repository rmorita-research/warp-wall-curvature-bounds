# Check T(U,U,U,U) from derive_T.py against the finite-difference second derivative of G(gdot,gdot) along the RK4 geodesic
# of verify/r39/moving_tail.py (comoving lapse N = 1 + c/r moving with speed v).
import os, sys, pickle, numpy as np, sympy as sp, itertools as it
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(here, '..', '..'); os.chdir(root)
sys.path.insert(0, os.path.join(root, 'verify', 'r39'))
import moving_tail as M
T, Gf = pickle.load(open('verify/r40/T.pkl', 'rb'))
syms = sorted({s for e in T.values() for s in e.free_symbols}, key=lambda s: s.name)
keys = list(T); Tl = sp.lambdify(syms, [T[k] for k in keys], 'numpy')
xi, y, z, c, v, t = sp.symbols('xi y z c v t', real=True)
Nexpr = 1 + c/sp.sqrt((xi - v*t)**2 + y**2 + z**2)
X4 = [t, xi, y, z]
jl = {}
for s in syms:
    idx = s.name[2:] if s.name != 'N0' else ''
    e = Nexpr
    for ch in idx: e = sp.diff(e, X4['txyz'.index(ch)])
    jl[s] = sp.lambdify((xi, y, z, c, v), e.subs(t, 0), 'numpy')
def Tval(P, cc, vv, U):
    vals = [jl[s](P[0], P[1], P[2], cc, vv) for s in syms]
    comp = dict(zip(keys, Tl(*vals)))
    return sum(comp[k]*U[k[0]]*U[k[1]]*U[k[2]]*U[k[3]] for k in keys)
for cc, vv, where in [(1., 2., 'equator'), (-1., 2., 'equator'), (1., 0.5, 'front'), (-1., 5., 'front')]:
    x = 5.; r = x*abs(cc); z0 = np.arctanh(0.25)
    n = {'front': np.array([1., 0, 0]), 'equator': np.array([0., 1, 0])}[where]
    e = n if cc > 0 else (np.array([0., 0, 1.]) if where == 'equator' else np.array([0., 0, 1.]))
    P = r*n; U = np.r_[np.cosh(z0), np.sinh(z0)*e]
    # finite difference along the geodesic
    m = 400; h = 1e-3*r
    def Gt(sg, k):
        N = 1 + cc/np.linalg.norm(P); Y = np.r_[0., P, U[0]/N, U[1:]]
        out = []
        for j in range(k+1):
            Pc, Nk, _, Gk, _ = M.fields(Y[:4], cc, vv); out.append(np.r_[Nk*Y[4], Y[5:8]] @ Gk @ np.r_[Nk*Y[4], Y[5:8]])
            k1 = M.rhs(Y, cc, vv); k2 = M.rhs(Y+sg*h/2*k1, cc, vv); k3 = M.rhs(Y+sg*h/2*k2, cc, vv); k4 = M.rhs(Y+sg*h*k3, cc, vv); Y = Y + sg*h/6*(k1+2*k2+2*k3+k4)
        return out
    gp = Gt(1, 2); gm = Gt(-1, 2)
    fd = (gp[1] - 2*gp[0] + gm[1])/h**2
    print('c=%+g v=%g %s  T(U,U,U,U)=%.8e  finite diff=%.8e' % (cc, vv, where, Tval(P, cc, vv, U), fd))
