# Round 27: tests of the null-ray propagation of nvar27.py with varying fields.
# (i) static linear lapse N = 1 + g x (v = 0): the optical metric |dxi|^2/N^2 is a scaled hyperbolic metric, so the
#     arrival time from a is T(q) = (1/g) arccosh(1 + g^2 |q-a|^2 / (2 (1+g a_x)(1+g q_x)));  front points at time t must
#     have T = t - t_a.
# (ii) the shift: for a unit-lapse row with flow < 1 the arrival time is the Randers distance with
#     F(xi, y) = [sqrt(beta^2 y_x^2 + (N^2-beta^2)|y|^2) + beta y_x]/(N^2 - beta^2);  for front points q the ray time must
#     equal the minimum of int F over paths from a to q: a family of perturbed paths (straight + sin modes) must not be
#     faster, and the minimum over the family must approach the ray time.
import sys, os, json, numpy as np, sympy as sp
from scipy.optimize import minimize
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]]
import nvar27 as M
import diamond24 as D
x, y, z = D.x, D.y, D.z
# (i)
g = 3.0
fl = M.Fields(sp.Integer(0), 1 + g*x, 0.0)
S = dict(fl=fl, v=0.0)
a = np.array([0.05, -0.02, 0.01]); ta, tb = 0.0, 0.06
Fa, nerr = M.null_fronts(S, a, ta, tb, 800, 120)
worst = 0
for j in (20, 60, 120):
    q = Fa[j]; T = np.arccosh(1 + g*g*((q - a)**2).sum(1)/(2*(1 + g*a[0])*(1 + g*q[:, 0])))/g
    worst = max(worst, np.abs(T - (ta + j*(tb - ta)/120)).max()/(tb - ta))
print('(i) linear lapse g=%g: max |T_exact - t| / Dt over 800 rays and 3 times = %.2e (null error %.0e)' % (g, worst, nerr))
# (ii)
J = json.load(open(sys.argv[2]))
for name in ('alc v=0.5', 'ripple ak=4', 'lapse A=100 v=2'):
    S = M.setup(name, J); tau = M.EPS*S['lE']
    a, b, ta, tb = M.endpoints(S, tau)
    nd, nt = 200, 100
    Fa, _ = M.null_fronts(S, a, ta, tb, nd, nt)
    fl, v = S['fl'], S['v']
    gl, wl = np.polynomial.legendre.leggauss(24); sl = (gl + 1)/2; wl = wl/2
    def Ftime(path_pts, path_der):
        f, _, N, _ = fl(path_pts); beta = v*(1 - f); yx = path_der[:, 0]; y2 = (path_der**2).sum(1)
        return ((np.sqrt(beta**2*yx**2 + (N**2 - beta**2)*y2) + beta*yx)/(N**2 - beta**2)) @ wl
    worst_gain, worst_gap = 0.0, 0.0
    rng = np.random.default_rng(0)
    for j in (50, 100):
        for k in rng.choice(nd, 8, replace=False):
            q = Fa[j, k]; tray = j*(tb - ta)/nt
            def T_of(c):
                c = c.reshape(3, 3)               # three sine modes per component
                P = a[None] + sl[:, None]*(q - a)[None] + sum(np.sin((m + 1)*np.pi*sl)[:, None]*c[m][None] for m in range(3))
                dP = (q - a)[None] + sum(((m + 1)*np.pi*np.cos((m + 1)*np.pi*sl))[:, None]*c[m][None] for m in range(3))
                return Ftime(P, dP)
            T0 = T_of(np.zeros(9))
            res = minimize(T_of, np.zeros(9), method='Nelder-Mead', options={'xatol': 1e-12, 'fatol': 1e-16, 'maxiter': 20000, 'maxfev': 40000})
            worst_gain = max(worst_gain, (tray - res.fun)/tray)        # > 0 would mean a path faster than the ray
            worst_gap = max(worst_gap, abs(res.fun - tray)/tray)
    print('(ii) %-16s flow=%.2f: max (t_ray - T_min_family)/t_ray = %.2e (a positive value would contradict minimality), max |T_min - t_ray|/t_ray = %.2e'
          % (name, v*(1 - float(fl(S['p'][None])[0][0]))/float(fl(S['p'][None])[2][0]), worst_gain, worst_gap), flush=True)
