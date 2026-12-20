# Review 24, N1(b)/N4: curvature in the causal diamonds of the sampling segments of Corollary 5(a), per box.
# Same flat-space estimate as verify/r41/diamond_estimate.py (radius cosh(zeta_M)*tau0*N_max/N_min, iterated), units
# r(p) = 1, c = sigma*u, |Riem|_E = 2 sqrt6 |c| / (N r^3). Prints the factor max_D |Riem|_E / |Riem|_E(p) and the
# scale-invariant quantity tau0^2 max_D |Riem|_E (compare eps_D^2 = 0.02 of the diamond condition of Sec. II).
# The diamond condition is imposed on the pairs used for ell_min, not on these segments (see the text after Cor. 5).
import sys, os, pickle, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'r41'))
_argv = sys.argv; sys.argv = [_argv[0]]
from diamond_estimate import _SafeUnpickler      # allow-list unpickler (prints the r41 summary on import)
sys.argv = _argv
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'r40', 'result_10.pkl')
with open(path, 'rb') as fh: d = _SafeUnpickler(fh).load()
def rmin(t, zM, U, sg, lapse=True):
    rin = 0.9
    for _ in range(60):
        Ns = [1 + sg*uu/rr for uu in (U[0], U[1]) for rr in (rin, 1.0, 2 - rin)]
        rin = 1 - t*np.cosh(zM)*(max(Ns)/min(Ns) if lapse else 1.0)
    return rin
fac, q, qE, qE2, u0 = [], [], [], [], []
for (U, V, sg, t0, r) in d:
    zM = r['zM']
    # tau_E = eps*ell_E = t0*ell_E/ell_u, ell_E/ell_u = (B0/(2 sqrt6))^{1/2} for the observer of Cor. 5(a) (sinh^2 z = 1/15)
    B0 = np.sqrt(8*(4/225 + 4/15 + 3)) if sg > 0 else np.sqrt(8*(10/225 + 10/15 + 3)); tE = t0*np.sqrt(B0/(2*np.sqrt(6)))
    z0 = np.arcsinh(np.sqrt(1/15))
    res = []
    for (t, rin) in ((t0, rmin(t0, zM, U, sg)), (tE, rmin(tE, z0, U, sg, lapse=False)), (tE, rmin(tE, zM, U, sg))):
        best_f, best_q = 0.0, 0.0
        for uu in np.linspace(U[0], U[1], 11):
            if uu == 0: uu = 1e-12
            Rp = 2*np.sqrt(6)*uu/(1 + sg*uu)
            RD = max(2*np.sqrt(6)*uu/((1 + sg*uu/rr)*rr**3) for rr in np.linspace(rin, 1, 41))
            best_f = max(best_f, RD/Rp); best_q = max(best_q, t**2*RD)
        res.append((best_f, best_q))
    fac.append(res[0][0]); q.append(res[0][1]); qE.append(res[1][1]); qE2.append(res[2][1]); u0.append(U[0])
fac, q, qE, qE2, u0 = map(np.array, (fac, q, qE, qE2, u0))
print('boxes: %d; factor > 2 in %d boxes, max factor %.3f' % (len(fac), (fac > 2).sum(), fac.max()))
print('boxes containing u = 0: factor %.3f - %.3f' % (fac[u0 == 0].min(), fac[u0 == 0].max()))
print('tau0^2 max_D|Riem|_E: max %.4f (eps_D^2 = 0.02), exceeds 0.02 in %d boxes; at boxes containing u = 0 it is %.2e (-> 0 as u -> 0)'
      % (q.max(), (q > 0.02).sum(), q[u0 == 0].max()))
print('with tau_E = eps*ell_E as in the condition: radius cosh(zeta)*tau_E: max %.4f, above 0.02 in %d boxes, u=0 boxes %.2e;'
      ' radius of r41 (cosh zeta_M tau_E N_max/N_min): max %.4f, above 0.02 in %d boxes, u=0 boxes %.2e'
      % (qE.max(), (qE > 0.02).sum(), qE[u0 == 0].max(), qE2.max(), (qE2 > 0.02).sum(), qE2[u0 == 0].max()))
