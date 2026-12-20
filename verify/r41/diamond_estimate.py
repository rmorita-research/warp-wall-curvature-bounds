# Review 21, N1: flat-space estimate of the causal diamond of the sampling segments of Corollary 5(a).
# Uses the stored tau0 and zeta_M of the 1120 boxes (verify/r40/result_10.pkl). Units r(p)=1, c=sigma*u.
# The diamond lies within cosh(zeta_M)*tau0*(N_max/N_min) of p, where N is the coordinate speed of light;
# the motion of the lapse along e_x only increases the distance from the centre of equatorial points.
# This is an estimate (not interval arithmetic). Usage: python diamond_estimate.py [path/to/result_10.pkl]
import sys, os, pickle, numpy as np

class _SafeUnpickler(pickle.Unpickler):
    # only numpy scalars/dtypes and builtins are allowed (the stored result holds tuples, floats, dicts)
    ALLOWED = {('numpy', 'dtype'), ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar'),
               ('numpy', 'float64'), ('numpy', 'ndarray'), ('numpy.core.multiarray', '_reconstruct'),
               ('numpy._core.multiarray', '_reconstruct')}
    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError('disallowed global %s.%s' % (module, name))

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'r40', 'result_10.pkl')
with open(path, 'rb') as fh:
    d = _SafeUnpickler(fh).load()
worst, tmax, zmax = 1.0, 0.0, 0.0
for (U, V, sg, t0, r) in d:
    u = U[1]; zM = r['zM']; tmax = max(tmax, t0); zmax = max(zmax, zM)
    rin = 0.9
    for _ in range(60):
        rout = 2 - rin
        Ns = [1 + sg*uu/rr for uu in (U[0], U[1]) for rr in (rin, 1.0, rout)]
        ext = t0*np.cosh(zM)*max(Ns)/min(Ns)
        rin = 1 - ext
    worst = min(worst, rin)
print('max tau0/r(p) = %.4f, max zeta_M = %.4f' % (tmax, zmax))
print('smallest radius of the causal diamonds (estimate): %.4f r(p)  -> exterior if r(p) >= %.3f R1' % (worst, 1/worst))
