"""Theorem 2 (spherical f, unit lapse), numerical check with the conventions of the theorems:
at the point of steepest descent of f (an inflection point of the falling wall), at several polar angles,
eta~(p) = sup over observers of e^{-8 zeta} eta (400 directions x 200 rapidities, numerics/lam.py), and the
resulting bound on the curvature radius there, Lambda_pt(p) = eps^-2 sqrt(8 pi K / eta~(p)) (eps = 0.1).
27 profiles x 5 speeds; the theorem guarantees Lambda_pt <= 8.3e3 at every such point."""
import sys; sys.path.insert(0, 'numerics')
from lam import *
r = sp.sqrt(x**2 + y**2 + z**2)
rng = np.random.default_rng(0); profs = []
for _ in range(25):
    r0 = rng.uniform(1.5, 20); w = 10**rng.uniform(-1.5, 0.7)
    profs.append(('tanh r0=%.2f w=%.3f' % (r0, w), (1 - sp.tanh((r - r0)/w))/2))
for R in [3., 30.]:
    profs.append(('log R=%g' % R, (1 - sp.tanh((sp.log(r) - 0.5*np.log(R))/(0.3*np.log(R))))/2))
worst = (0, None)
for name, fe in profs:
    fr = sp.lambdify(x, sp.diff(fe.subs({y: 0, z: 0}), x), 'numpy')
    rr = np.linspace(1.0, 60.0, 200001); rs = rr[np.argmax(np.abs(fr(rr)))]
    th = np.radians([0, 30, 60, 90]); X = np.array([rs*np.cos(th)]); Y = np.array([rs*np.sin(th) + 1e-9])
    for v in [0.05, 0.3, 1.0, 2.0, 10.0]:
        for i in range(len(th)):
            e = analyze(fe, sp.Integer(1), v, X[:, i:i+1], Y[:, i:i+1])['eta_tilde']
            lam = LAM0/np.sqrt(e)
            if lam > worst[0]: worst = (lam, '%s v=%g theta=%d' % (name, v, round(np.degrees(th[i]))))
print('worst Lambda_pt at inflection points = %.1f  (%s); Theorem 2 bound 8.3e3' % worst)
