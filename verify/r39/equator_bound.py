# Corollary 5(a), numerical (not certified): equatorial evaluation point (perpendicular to the direction of motion),
# correct comoving geodesic (verify/r39/moving_tail.py). For each (c sign, v, x) take eps = min(0.1, 0.42/sqrt x) if it
# passes the sampled checks, otherwise bisect a factor s below this cap 9 times and keep the lower end that passes (a lower
# approximation to the largest passing eps; C2 is the sampled two-sided maximum over interior points). The checks: r_min >= r(p)/1.06 (segment stays in r > R1 at r(p) = 1.06 R1),
# eps <= 0.108 kappa_adm, and C2 eps^2/38 <= 0.049 eta0. Report ell_E = eps^-2 sqrt(8 pi K/(eta0 - C2 eps^2/38)) / x.
# Observer: tanh zeta = 1/4, outward for c>0; for c<0 along e_x (as in moving_tail.py) by default, or along e_z
# (the observer of the proof, verify/r40) with the argument 'ez'. C2 is the two-sided value. Logs: equator_bound_ex.log,
# equator_bound_ez.log (review 38: the largest ell_E/[(1+v^2) max(8.0e3, 700x)] on this grid is about 0.97, not 0.94).
import os, sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moving_tail as M
K = 459/(112*np.pi**2)
OBS = sys.argv[1] if len(sys.argv) > 1 else 'ex'
def ok(c, v, x, eps):
    e = (0., 0., 1.) if (OBS == 'ez' and c < 0) else None
    k8, rm, ka, C2, rel, t0 = M.run(c, v, x, 'equator', eps, m=200, e=e)
    eta0 = k8/M.K8
    good = rm >= 1/1.06 and eps <= 0.108*ka and rel <= 0.049
    return good, eta0, C2
def best(args):
    c, v, x = args
    e0 = min(0.1, 0.42/np.sqrt(x)); lo, hi = 0.0, 1.0
    if ok(c, v, x, e0)[0]: lo = 1.0
    else:
        for _ in range(9):
            mid = (lo+hi)/2
            if ok(c, v, x, e0*mid)[0]: lo = mid
            else: hi = mid
    eps = e0*lo; g, eta0, C2 = ok(c, v, x, eps)
    ell = eps**-2*np.sqrt(8*np.pi*K/(eta0 - C2*eps**2/38))
    return c, v, x, lo, ell, ell/x
if __name__ == '__main__':
    jobs = [(c, v, x) for c in (1., -1.) for v in (0.1, 0.5, 1., 2., 5., 10.) for x in (2., 20., 1e3, 1e4)]
    worst = 0.0
    with Pool(8) as P:
        for c, v, x, s, ell, lx in P.imap(best, jobs):
            rat = ell/((1+v*v)*max(8.0e3, 700*x)); worst = max(worst, rat)
            print('c=%+g v=%-4g x=%-6g eps factor=%.4f  ell_E=%.4g  ell/x=%.4g  ell/(x max(1,v^2))=%.4g  ell/[(1+v^2)max(8e3,700x)]=%.4f' % (c, v, x, s, ell, lx, lx/max(1, v*v), rat), flush=True)
    print('observer for c<0: %s; largest ell_E/[(1+v^2) max(8.0e3, 700x)] = %.4f' % (OBS, worst))
