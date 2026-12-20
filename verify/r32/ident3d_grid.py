"""Proposition (longitudinal pressure identity), Sec. S1 of the Supplemental Material:
   int N^2 (-G_xx) d^3x = (3/4) v^2 int |grad_perp f|^2 d^3x + int (N_y^2 + N_z^2) d^3x
for non-symmetric f and N (N - 1 decaying like a Gaussian, so no boundary term).
G_xx from the independent SymPy curvature (curvature/RG.pkl), exact derivatives of f and N,
trapezoidal quadrature on a 3D grid.  Paper: agreement to five digits."""
import sys; sys.path.insert(0, 'numerics')
from lam import *          # Gl (Einstein tensor in the Eulerian frame), jets, sympy symbols x, y, z
def check(fexpr, Nexpr, v, L=5.0, n=96):
    jf, jN = jets(fexpr), jets(Nexpr)
    g = np.linspace(-L, L, n); h = g[1]-g[0]
    X, Y, Z = np.meshgrid(g, g, g, indexing='ij'); X, Y, Z = X.ravel(), Y.ravel(), Z.ravel()
    lhs = rhs = 0.0
    for s in range(0, len(X), 20000):
        sl = slice(s, s+20000)
        a = [np.broadcast_to(np.asarray(t, float), X[sl].shape) for t in jf(X[sl], Y[sl], Z[sl])]
        b = [np.broadcast_to(np.asarray(t, float), X[sl].shape) for t in jN(X[sl], Y[sl], Z[sl])]
        args = [b[0], a[0], np.full_like(a[0], v), *a[1:4], *a[4:10], *b[1:4], *b[4:10]]
        G = Gl(*args); Gxx = np.broadcast_to(np.asarray(G[1][1], float), a[0].shape)
        lhs += np.sum(b[0]**2*(-Gxx))*h**3
        rhs += np.sum(0.75*v**2*(a[2]**2+a[3]**2) + b[2]**2 + b[3]**2)*h**3
    return lhs, rhs
sm = lambda s: (1+sp.tanh(s))/2
for k, (A, B, C, amp, v) in enumerate([(1.0, 1.2, 0.8, 1.0, 2.0), (1.3, 0.9, 1.1, 2.0, 0.5), (0.8, 1.0, 1.4, 0.5, 5.0)]):
    Re = sp.sqrt((x/A)**2 + (y/B)**2 + (z/C)**2)
    f = sm((1.5 - Re)/0.5) * (1 + sp.Rational(1, 5)*sp.sin(x + 2*y))/sp.Rational(6, 5)          # non-symmetric shape
    N = 1 + amp*sp.exp(-((x-0.3)**2 + (y-0.3)**2 + (z+0.2)**2)/sp.Float(1.2))  # off-centre lapse
    l, r = check(f, N, v)
    print('case %d: lhs = %.7f  rhs = %.7f  rel. diff = %.1e' % (k, l, r, abs(l/r-1)))
