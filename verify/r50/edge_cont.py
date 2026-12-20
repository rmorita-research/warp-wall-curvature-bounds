# Review 32, items S1 and S5 (remark "Edges of the wall" after Theorem 1).
# Same configuration as verify/r49/edge_depth.py (spherical shell, cosine-squared profile,
# W=1, R=100, v=2, N=1), but the observer supremum is maximized continuously over the
# direction e (unit sphere, starts include +-e_x, +-e_y, +-e_z and 400 Fibonacci points) and
# the rapidity zeta in [0, 4], instead of the fixed 400-direction / 200-rapidity grid of lam.py.
# The finite-depth examples of verify/r49/edge_depth.py are repeated at the end.
# Also: planar wall f = phi(-x/W) on its inner edge, where Corollary 2 gives 1/(2 K_8).
import sys, os, warnings
warnings.filterwarnings('ignore')
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', '..', 'numerics')); os.chdir(os.path.join(here, '..', '..'))
from lam import *
from scipy.optimize import minimize
W, R, v = 1, 100, 2
K8 = 3125/27
def GR(fexpr, Nexpr, X, Y, Z=0.):
    jf = jets(fexpr); jN = jets(Nexpr)
    a = [float(t) for t in jf(X, Y, Z)]; b = [float(t) for t in jN(X, Y, Z)]
    args = [b[0], a[0], v, *a[1:4], *a[4:10], *b[1:4], *b[4:10]]
    Rm = np.array(Rl(*args), dtype=float); G = np.array(Gl(*args), dtype=float)
    return G, np.sqrt((Rm**2).sum())
def val(G, e, zz):
    e = e/np.linalg.norm(e); c, s = np.cosh(zz), np.sinh(zz)
    return (-(c*c*G[0, 0]) + 2*c*s*abs(G[0, 1:] @ e) - s*s*(e @ G[1:, 1:] @ e))*np.exp(-8*zz)
def sup(G):
    starts = list(DIRS) + [np.eye(3)[i]*sg for i in range(3) for sg in (1, -1)]
    Zg = np.linspace(0, 4, 4001)
    best = (max(-G[0, 0], 0), None, 0.)
    cand = []
    for e in starts:
        vals = [val(G, e, zz) for zz in Zg[::20]]
        cand.append((max(vals), e, Zg[::20][int(np.argmax(vals))]))
    cand.sort(key=lambda t: -t[0])
    for _, e, z0 in cand[:12]:
        th, ph = np.arccos(np.clip(e[2], -1, 1)), np.arctan2(e[1], e[0])
        F = lambda p: -val(G, np.array([np.sin(p[0])*np.cos(p[1]), np.sin(p[0])*np.sin(p[1]), np.cos(p[0])]), abs(p[2]))
        r_ = minimize(F, [th, ph, z0], method='Nelder-Mead', options=dict(xatol=1e-12, fatol=1e-16, maxiter=20000))
        if -r_.fun > best[0]:
            p = r_.x; best = (-r_.fun, np.array([np.sin(p[0])*np.cos(p[1]), np.sin(p[0])*np.sin(p[1]), np.cos(p[0])]), abs(p[2]))
    return best
def show(lbl, fexpr, Nexpr, X, Y):
    G, rho = GR(fexpr, Nexpr, X, Y)
    s, e, zz = sup(G)
    ed = 'zeta=0' if e is None else 'e=(%+.3f,%+.3f,%+.3f) zeta=%.4f' % (*e, zz)
    print('   %-34s ratio %.6e   [%s]' % (lbl, s/rho, ed))
    return s/rho
r = sp.sqrt(x**2 + y**2 + z**2)
tau = (R - r)/W
f = sp.Rational(1, 2) + tau + sp.sin(2*sp.pi*tau)/(2*sp.pi)
one = sp.Integer(1)
zs = np.linspace(1e-4, 3, 300001)
emax = (np.exp(-8*zs)*np.sinh(2*zs)).max()
print('closed forms: max e^{-8z} sinh2z/(2 sqrt2) = %.6f, /2 = %.6f, 1/(2K8) = %.6e' % (emax/(2*2**0.5), emax/2, 1/(2*K8)))
print('spherical shell, N=1, continuous maximization')
for d in (1e-1, 3e-2, 1e-2, 1e-3):
    print(' depth %.0e' % d)
    show('outer edge, axis of motion', f, one, R + W/2 - d, 0.)
    show('outer edge, equator', f, one, 0., R + W/2 - d)
    show('inner edge, axis of motion', f, one, R - W/2 + d, 0.)
    show('inner edge, equator', f, one, 0., R - W/2 + d)
print('planar wall f = phi(-x/W), N=1 (normal = e_x)')
fp = sp.Rational(1, 2) - x/W + sp.sin(-2*sp.pi*x/W)/(2*sp.pi)
for d in (1e-1, 1e-2, 1e-3):
    show('inner edge depth %.0e' % d, fp, one, -W/2 + d, 0.)
    show('outer edge depth %.0e' % d, fp, one, W/2 - d, 0.)
print('finite depth d = 1e-3 W below the inner edge, equator (cf. verify/r49/edge_depth.py)')
y0 = R - W/2 + 1e-3
g = float((sp.diff(f, y, 2)/sp.diff(f, y)).subs({x: 0, y: y0, z: 0})) + 1/y0
print('   d_y ln N = 1/r - phi\'\'/(W phi\') = %.6f' % g)
show('grad N = 0, Hess N = 1e-4 I', f, 1 + sp.Float(0.5e-4)*(x**2 + (y - y0)**2 + z**2), 0., y0)
show('Hess N = 0, d_y ln N as above', f, 1 + g*(y - y0), 0., y0)
show('N = 1', f, one, 0., y0)
print('inner edge on the axis of motion, depth 1e-4 W: dependence on v, R/W and constant N')
for vv in (0.5, 2, 10):
    v = vv
    for RR in (10, 100, 1000):
        rr_ = sp.sqrt(x**2 + y**2 + z**2); tt = (RR - rr_)/W
        ff = sp.Rational(1, 2) + tt + sp.sin(2*sp.pi*tt)/(2*sp.pi)
        for NN in (1, 50):
            show('v=%g R/W=%g N=%g' % (vv, RR, NN), ff, sp.Integer(NN), RR - W/2 + 1e-4, 0.)
