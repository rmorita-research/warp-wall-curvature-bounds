# Review 31, items 2 and 4 (remarks "Edges of the wall" after Theorem 1).
# Spherical shell, cosine-squared profile phi' = 2cos^2(pi tau), W=1, R=100, v=2, f = phi((R-r)/W).
# (a) Direction dependence at constant lapse: approaching the outer edge on the axis of motion
#     (normal = e_x) the observer supremum of the ratio tends to 0, on the equator to 0.03286.
# (b) Finite depth d = 1e-3 W below the inner edge, on the equator: N(p)=1 with
#     grad N = 0, Hess N = 1e-4 I gives about 0.0329, whereas Hess N = 0 and
#     d_y ln N = 1/r - phi"/(W phi') (about 2000/W), which makes G_{nx} vanish, gives < 5e-4.
import sys, os, warnings
warnings.filterwarnings('ignore')
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', '..', 'numerics')); os.chdir(os.path.join(here, '..', '..'))
from lam import *
W, R, v = 1, 100, 2
r = sp.sqrt(x**2 + y**2 + z**2)
tau = (R - r)/W
f = sp.Rational(1, 2) + tau + sp.sin(2*sp.pi*tau)/(2*sp.pi)
one = lambda X, Y, N=sp.Integer(1): analyze(f, N, v, np.array([[X]]), np.array([[Y]]))['eta_tilde']
print('(a) outer edge, constant lapse')
for d in (1e-1, 3e-2, 1e-2):
    print('   depth %.0e: axis of motion %.3e   equator %.6f' % (d, one(R + W/2 - d, 0.), one(0., R + W/2 - d)))
y0 = R - W/2 + 1e-3
pt = {x: 0, y: y0, z: 0}
g = float((sp.diff(f, y, 2)/sp.diff(f, y)).subs(pt)) + 1/y0
print('(b) inner edge, depth 1e-3 W, equator; d_y ln N needed for G_nx = 0: %.6f' % g)
print('   grad N = 0, Hess N = 1e-4 I : %.6f' % one(0., y0, 1 + sp.Float(0.5e-4)*(x**2 + (y - y0)**2 + z**2)))
print('   Hess N = 0, d_y ln N = above: %.3e' % one(0., y0, 1 + g*(y - y0)))
print('   N = 1                       : %.6f' % one(0., y0))
