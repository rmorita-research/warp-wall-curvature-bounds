# Review 33, items 4 and 5: single points that exceed the tabulated sample maxima of Table III.
# (a) ripple a k = 4 (f = F(r + 0.5 sin 8x), v = 2) at the point of the doubled grid (-0.10625, 1.4376015625, 0):
#     the observer sample maximum there (400 directions, both signs, rapidities 0.01..2 as in numerics/lam.py);
# (b) Eulerian ratio -G_nn/|Riem|_E at (-0.8965, 1.6, 0) for the ripple a k = 8 (Table III: 0.0255 on the grid),
#     and the Eulerian sample maximum of the ripple a k = 4 at the point of (a).
import sys, os, warnings
warnings.filterwarnings('ignore')
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', '..', 'numerics')); os.chdir(os.path.join(here, '..', '..'))
from lam import *
r = sp.sqrt(x**2 + y**2 + z**2)
F = lambda u, sig=8: (sp.tanh(sig*(u + 1)) - sp.tanh(sig*(u - 1)))/(2*sp.tanh(sig))
for lbl, ak, px, py in [('ripple ak=4 at (-0.10625, 1.4376015625)', 4, -0.10625, 1.4376015625),
                        ('ripple ak=8 at (-0.8965, 1.6)', 8, -0.8965, 1.6)]:
    d = analyze(F(r + ak/8*sp.sin(8*x)), sp.Integer(1), 2, np.array([[px]]), np.array([[py]]))
    print('%-42s observer sample max %.9f   Eulerian %.8f   |Riem|_E %.5f' % (lbl, d['eta_tilde'], d['eul_sup'], d['rhomax']))
