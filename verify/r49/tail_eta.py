# Review 31, item 1: the Table III profile F is not compactly supported (F ~ e^{-16 r}).
# Far from the wall the Gaussian lapse bump is negligible, and the pointwise ratio of
# Eq. (7) approaches the edge value 0.03286 at points whose wall normal is transverse
# to the motion.  This script evaluates eta at such points with the same curvature
# code as numerics/lam.py, using the cancellation-free form
#   F = cosh^2(8) / [cosh(8(r+1)) cosh(8(r-1))].
# It also prints the frozen-diamond size tau_E^2 * |Riem|_E there (huge: the diamond
# condition fails, so no bound on ell_min follows from these points).
# The unit-lapse shapes of Table III are included (ripple, steps, oblate in the same cancellation-free form).
import sys, os, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'numerics'))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from lam import *
r = sp.sqrt(x**2 + y**2 + z**2)
F = sp.cosh(8)**2/(sp.cosh(8*(r + 1))*sp.cosh(8*(r - 1)))
bump = lambda A: 1 + A*sp.exp(-(r - 1)**2/sp.Float(0.09))
cfg = [('lapse A=%g v=2' % A, bump(A), 2) for A in (1, 3, 10, 30, 100, 300)]
cfg += [('lapse A=100 v=0.5', bump(100), 0.5), ('lapse A=100 v=5', bump(100), 5)]
Fr = lambda u: sp.cosh(8)**2/(sp.cosh(8*(u + 1))*sp.cosh(8*(u - 1)))
shapes = [('alc v=0.1', F, sp.Integer(1), 0.1), ('alc v=2', F, sp.Integer(1), 2), ('alc v=10', F, sp.Integer(1), 10),
          ('ripple 8a=8', Fr(r + sp.sin(8*x)), sp.Integer(1), 2),
          ('steps n=16', sum(sp.cosh(16)**2/(sp.cosh(16*(r/sp.Float(R0) + 1))*sp.cosh(16*(r/sp.Float(R0) - 1))) for R0 in np.linspace(0.7, 1.3, 16))/16, sp.Integer(1), 2),
          ('oblate a=0.05', Fr(sp.sqrt((x/sp.Float(0.05))**2 + y**2 + z**2)), sp.Integer(1), 2)]
pts = {'y=2.5': (0., 2.5), 'y=3': (0., 3.), 'y=4': (0., 4.), 'y=40': (0., 40.), 'x=3 (along motion)': (3., 0.)}
out = {}
for name, fexpr, Nexpr, v in [(a, F, b, c) for a, b, c in cfg] + shapes:
    row = {}
    for lab, (px, py) in pts.items():
        X = np.array([[px]]); Y = np.array([[py]])
        try:
            d = analyze(fexpr, Nexpr, v, X, Y)
            row[lab] = dict(eta=float(d['eta_tilde']), rho=float(d['rhomax']))
        except ValueError:   # curvature underflows to 0 in binary64 (e.g. oblate wall at x=3)
            row[lab] = dict(eta=float('nan'), rho=0.0)
    out[name] = row
    print(name, {k: (round(w['eta'], 6), '%.3e' % w['rho']) for k, w in row.items()}, flush=True)
json.dump(out, open('verify/r49/tail_eta.json', 'w'), indent=1)
