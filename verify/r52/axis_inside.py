# Review 34, item S4 (review 35: even lapse, points labelled by the actual x): points on the axis of symmetry inside the bubble, for the 21 configurations
# of Table III (definitions as in numerics/runs.py, numerics/more.py and verify/r51/conv_all.py).
# On the axis of motion inside the bubble, E = V^2[(1-f) f_rr - f_r^2] is quadratic in the
# exponentially small 1-f, while G_nx = V f_rho rho is linear in it, so for unit lapse the ratio
# tends to max_z e^{-8z} sinh(2z)/2 = 0.04648.  Observer supremum maximized continuously over
# directions and rapidities (as in verify/r50/edge_cont.py).
import sys, os, warnings
warnings.filterwarnings('ignore')
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', '..', 'numerics')); os.chdir(os.path.join(here, '..', '..'))
from lam import *
from scipy.optimize import minimize
def GR(fexpr, Nexpr, v, X, Y):
    jf = jets(fexpr); jN = jets(Nexpr)
    a = [float(t) for t in jf(X, Y, 0.)]; b = [float(t) for t in jN(X, Y, 0.)]
    args = [b[0], a[0], v, *a[1:4], *a[4:10], *b[1:4], *b[4:10]]
    return np.array(Gl(*args), dtype=float), np.sqrt((np.array(Rl(*args), dtype=float)**2).sum())
def val(G, e, zz):
    e = e/np.linalg.norm(e); c, s = np.cosh(zz), np.sinh(zz)
    return (-(c*c*G[0, 0]) + 2*c*s*abs(G[0, 1:] @ e) - s*s*(e @ G[1:, 1:] @ e))*np.exp(-8*zz)
def sup(G):
    starts = list(DIRS) + [np.eye(3)[i]*sg for i in range(3) for sg in (1, -1)]
    Zg = np.linspace(0, 4, 201)
    best = max(-G[0, 0], 0)
    cand = sorted(((max(val(G, e, zz) for zz in Zg), e, Zg[int(np.argmax([val(G, e, zz) for zz in Zg]))]) for e in starts), key=lambda t: -t[0])
    for _, e, z0 in cand[:8]:
        th, ph = np.arccos(np.clip(e[2], -1, 1)), np.arctan2(e[1], e[0])
        F = lambda p: -val(G, np.array([np.sin(p[0])*np.cos(p[1]), np.sin(p[0])*np.sin(p[1]), np.cos(p[0])]), abs(p[2]))
        r_ = minimize(F, [th, ph, z0], method='Nelder-Mead', options=dict(xatol=1e-12, fatol=1e-18, maxiter=20000))
        best = max(best, -r_.fun)
    return best
r = sp.sqrt(x**2 + y**2 + z**2)
Fp = lambda u, sig=8: (sp.tanh(sig*(u + 1)) - sp.tanh(sig*(u - 1)))/(2*sp.tanh(sig))
bump = lambda A: 1 + A*(sp.exp(-(r - 1)**2/sp.Float(0.09)) + sp.exp(-(r + 1)**2/sp.Float(0.09)))   # even lapse of Fig. 1 (review 35)
cfg = {}
for v in (0.1, 0.5, 1, 2, 5, 10): cfg['alc v=%g' % v] = (Fp(r), sp.Integer(1), v, 1)
for ak in (2, 4, 8): cfg['ripple ak=%g' % ak] = (Fp(r + ak/8*sp.sin(8*x)), sp.Integer(1), 2, 1)
for n in (4, 16): cfg['steps n=%d' % n] = (sum(Fp(r/sp.Float(R0), 16) for R0 in np.linspace(0.7, 1.3, n))/n, sp.Integer(1), 2, 1)
for a in (0.25, 0.05): cfg['oblate a=%g' % a] = (Fp(sp.sqrt((x/a)**2 + y**2 + z**2)), sp.Integer(1), 2, a)
for A in (1, 3, 10, 30, 100, 300): cfg['lapse A=%g v=2' % A] = (Fp(r), bump(A), 2, 1)
for vv in (0.5, 5): cfg['lapse A=100 v=%g' % vv] = (Fp(r), bump(100), vv, 1)
zs = np.linspace(1e-5, 3, 300001)
if __name__ == '__main__':
    print('closed form max e^{-8z} sinh(2z)/2 = %.6f' % ((np.exp(-8*zs)*np.sinh(2*zs)).max()/2))
    print('points (x, y, z) = (s*a_x, 1e-4, 0) with a_x = 1 except for the oblate walls (a_x = a); s = -0.5, -0.0625, 0.3')
    print('%-18s %s' % ('config', '  '.join('s=%+.4f' % s for s in (-0.5, -0.0625, 0.3))) + '   (ratio = sup_u e^{-8z}(-G(u,u)) / |Riem|_E)')
    import json
    old = json.load(open('numerics/runs.json')); old.update(json.load(open('numerics/more.json')))
    alias = {'lapse A=1 v=2': 'lapse A=1', 'lapse A=10 v=2': 'lapse A=10', 'lapse A=30 v=2': 'lapse A=30', 'lapse A=100 v=2': 'lapse A=100'}
    for k, (fe, Ne, v, a) in cfg.items():
        out = []
        for xs in (-0.5, -0.0625, 0.3):
            G, rho = GR(fe, Ne, v, xs*a, 1e-4)
            out.append(sup(G)/rho)
            if xs == -0.0625: rel = rho/old[alias.get(k, k)]['rhomax']
        print('%-18s %s   |Riem|_E/max(grid) at s=-0.0625: %.1e' % (k, '  '.join('%11.6f' % o for o in out), rel), flush=True)
