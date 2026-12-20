# Review 33, items 2 and 3: on the axis of motion of a spherical wall (N = 1) the only Einstein components are
# G_yy = G_zz = E = v^2[(1-f) f_rr - f_r^2] and G_nx = B = v f_r / r (G_nn = G_xx = 0), so the observer supremum is
# max over a, zeta of e^{-8 zeta}[|B| a sinh 2zeta - E (1-a^2) sinh^2 zeta] / |Riem|_E. Its value depends on which of
# E and B dominates and on the sign of E: E < 0 dominant -> 1/(2K_8), E > 0 dominant -> 0, B dominant -> 0.04648.
# Checked here with the curvature code of numerics/lam.py on 2-jets f = f0 + f1 (r - r0) + f2 (r - r0)^2 / 2 at
# (r0, 0, 0), r0 = 100, v = 2, with the continuous observer maximization of verify/r50/edge_cont.py.
import sys, os, warnings
warnings.filterwarnings('ignore')
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', '..', 'numerics')); os.chdir(os.path.join(here, '..', '..'))
src = open('verify/r50/edge_cont.py').read().split("r = sp.sqrt")[0].replace("__file__", "'verify/r50/edge_cont.py'")
exec(src)
r0, v = 100.0, 2
rr = sp.sqrt(x**2 + y**2 + z**2) - r0
K8 = 3125/27
print('1/(2K8) = %.6e   max e^{-8z} sinh2z / 2 = 0.046476' % (1/(2*K8)))
cases = [('outer edge, f_rr > 0 (E > 0 dominant)', 1e-8, -1e-4, 1.0),
         ('outer edge, f_rr < 0 (E < 0 dominant)', 1e-8, -1e-4, -1.0),
         ('inner edge, cos^2-like (B dominant)', 1 - 1e-8, -1e-4, 1e-3),
         ('inner edge, (1-f) f_rr > 0 dominant', 1 - 1e-8, -1e-6, 1e4),
         ('inner edge, (1-f) f_rr < 0 dominant', 1 - 1e-8, -1e-6, -1e4)]
for lbl, f0, f1, f2 in cases:
    fe = sp.Float(f0) + sp.Float(f1)*rr + sp.Float(f2)*rr**2/2
    E = v**2*((1 - f0)*f2 - f1**2); B = v*f1/r0
    print(' %-40s E=%+.2e B=%+.2e' % (lbl, E, B), end='')
    show('', fe, sp.Integer(1), r0, 0.)
