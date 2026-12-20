# Review 34, item S3: continuous maximization over points (x, y) and observers for the ripple ak=4
# of Table III, started at the doubled-grid witness of verify/r51/witnesses.py.
import sys, os, warnings
warnings.filterwarnings('ignore')
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import axis_inside as A   # functions only (its table is printed only when run as a script)
from scipy.optimize import minimize
fe = A.Fp(A.r + 4/8*A.sp.sin(8*A.x)); Ne = A.sp.Integer(1)
def ratio(p):
    G, rho = A.GR(fe, Ne, 2, p[0], abs(p[1])); return A.sup(G)/rho
p0 = [-0.10625, 1.4376015625]
print('ripple ak=4: start (%.6f, %.6f) ratio %.6f (grid value 0.05229084, doubled grid 0.05466960)' % (*p0, ratio(p0)))
res = minimize(lambda p: -ratio(p), p0, method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-9, maxiter=400))
print('continuous maximum %.6f at (%.6f, %.6f): %+.2f%% over the 257 x 129 grid value' % (-res.fun, *res.x, 100*(-res.fun/0.05229084 - 1)))
