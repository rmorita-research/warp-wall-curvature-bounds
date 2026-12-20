# Review 9 (ISSUE-03): the x -> infinity limit of Corollary 5 (monopole tail N = 1 + c/r), in closed form.
# For x = r/|c| -> infinity: N -> 1, |grad N| r -> 0, so (in units of r) the geodesic tends to the straight line
# p + tau*sinh(zeta)*e and the curvature to its linearization R_{0i0j} = d_i d_j N = c d_i d_j (1/r) (exact for a static
# lapse up to the factor 1/N). All quantities below are evaluated in this limit with r(p) = 1, c = +-1/x, and the
# scale-invariant combinations (tau0/r, C2*eps^2, ell_E/(x lP)) are independent of x.
# Review 31 (item 6): prints both the one-sided C2 of Definition 1 and the two-sided |G''| bound used before.
# Compares with the full geodesic integration of verify/r35/monopole.py at large x.
import os, sys, numpy as np
SQ8PIK = np.sqrt(8*np.pi*459/(112*np.pi**2))   # sqrt(8 pi K) with K of Eq. (4) (review 33: was the rounded 3.2305)
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, '..', 'r35'))
sys.argv = ['x']; import monopole as M
z = np.arctanh(0.25); s, ch = np.sinh(z), np.cosh(z); K8 = 3125/27
def riem_norm_boosted(xv, c, U):
    N, gN, Gm, Rm = M.fields(xv, c); return M.rho_u(Rm, U), np.sqrt((Rm**2).sum()), Gm
def limit(sign):
    c = sign*1e-12; e = np.array([1., 0, 0]) if sign > 0 else np.array([0., 1, 0]); p = np.array([1., 0, 0])
    U = np.r_[ch, s*e]; x = 1/abs(c); eps = 0.42/np.sqrt(x)
    rho_u, rhoE, Gm = riem_norm_boosted(p, c, U)
    ellu, ellE = rho_u**-0.5, rhoE**-0.5; tau0 = eps*ellu
    # closed form of G(u,u) on the straight line: G = -sinh^2(zeta) e.Hess N.e  (Hess N = c(3nn-1)/r^3, N -> 1)
    def Gline(t):
        y = p + t*s*e; r = np.linalg.norm(y); n = y/r; return -s**2*(e@(c*(3*np.outer(n, n)-np.eye(3))/r**3)@e)
    ts = np.linspace(-tau0, tau0, 4001); h = ts[1]-ts[0]; g = np.array([Gline(t) for t in ts])
    g2 = (g[2:]-2*g[1:-1]+g[:-2])/h**2
    C2abs = np.abs(g2).max()*ellE**4            # two-sided |G''| (a conservative upper bound on C2)
    C2 = max(g2.max(), 0.0)*ellE**4             # one-sided C2 of Definition 1 (review 31, item 6)
    kap = min(riem_norm_boosted(p+t*s*e, c, U)[0]**-0.5 for t in np.linspace(-tau0, tau0, 401))/ellu
    rmin = min(np.linalg.norm(p+t*s*e) for t in ts)
    eta0 = -(U@Gm@U)/rhoE*np.exp(-8*z)
    bound = SQ8PIK/eps**2/np.sqrt(eta0-C2*eps**2/38)
    bound_abs = SQ8PIK/eps**2/np.sqrt(eta0-C2abs*eps**2/38)
    return dict(tau0_over_r=tau0, rmin_over_r=rmin, kappa_adm=kap, C2eps2=C2*eps**2, C2abs_eps2=C2abs*eps**2, C2term=C2*eps**2/38/eta0, K8eta0=K8*eta0, bound_over_x=bound/x, bound_abs_over_x=bound_abs/x)
if __name__ == '__main__':
    for sg in (1, -1):
        L = limit(sg); print('c%s0 limit: ' % ('>' if sg > 0 else '<') + '  '.join('%s=%.5f' % kv for kv in L.items()))
        for x in (1e4, 1e6):
            k8eta, C2, kad, d, le = M.run(float(sg), x, 0.42/np.sqrt(x), m=400); eps = 0.42/np.sqrt(x); eta0 = k8eta/K8
            b = SQ8PIK/eps**2/np.sqrt(eta0-C2*eps**2/38)
            print('   full geodesic x=%.0e: rmin/r=%.5f kappa=%.5f C2eps2=%.5f bound/x=%.3f' % (x, M.RMIN, kad, C2*eps**2, b/x))
