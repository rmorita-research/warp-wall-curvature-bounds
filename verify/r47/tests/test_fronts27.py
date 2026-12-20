# Sanity test of the true-diamond construction of nvar27.py (null fronts, convex hulls, corner 2-sphere): for constant N
# and beta the true causal diamond coincides with the flat image (drift beta/N).  Compare support functions
# h(n) = max_{q in region} n.q of the two regions (cones + corners vs. dense flat image).
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.argv = [sys.argv[0], sys.argv[1]]
import nvar27 as M
import diamond24 as D
from scipy.spatial import ConvexHull

class ConstFields:
    def __init__(self, f0, N0, v): self.f0, self.N0, self.v = f0, N0, v
    def __call__(self, Q):
        Q = np.atleast_2d(Q); n = len(Q)
        return np.full(n, self.f0), np.zeros((n, 3)), np.full(n, self.N0), np.zeros((n, 3))
    def speed(self, Q):
        f, _, N, _ = self(Q); return N + self.v*(1 - f)

for (f0, N0, v, z0, e) in [(0.3, 2.0, 2.0, 0.4, np.array([0.6, 0.8, 0.0])), (0.0, 1.0, 2.0, 0.25, np.array([0, 0, 1.0])), (0.5, 50.0, 2.0, 0.25, np.array([1.0, 0, 0])), (0.37, 1.0, 2.0, 0.9, np.array([0.0, 0.6, 0.8]))]:
    S = dict(fl=ConstFields(f0, N0, v), v=v, p=np.array([0.1, 0.9, 0.0]), U=np.r_[np.cosh(z0), np.sinh(z0)*e])
    tau = 0.02
    a, b, ta, tb = M.endpoints(S, tau)
    beta = v*(1 - f0); drift = beta/N0
    nd, nt = 2000, 100
    Fa, _ = M.null_fronts(S, a, ta, tb, nd, nt); Fb, _ = M.null_fronts(S, b, tb, ta, nd, nt)
    HA = {j: ConvexHull(Fa[j]) for j in range(1, nt + 1)}; HB = {j: ConvexHull(Fb[j]) for j in range(1, nt + 1)}
    pts = []
    for j in range(1, nt):
        A_, B_ = Fa[j], Fb[nt - j]
        pts += [A_[M.hull_g(HB[nt - j], A_) >= 0], B_[M.hull_g(HA[j], B_) >= 0]]
    CA, _ = M.corners(Fa, HB, lambda j: nt - j); CB, _ = M.corners(Fb, HA, lambda j: nt - j)
    P0 = np.vstack(pts); P1 = np.vstack(pts + [CA, CB, np.vstack([a, b])])
    Q2, _ = D.diamond_points(S['p'], tau, z0, e, drift, nsurf=8000, ns=61, nint=200000)
    nn = D.fib(800); h0 = (P0 @ nn.T).max(0); h1 = (P1 @ nn.T).max(0); h2 = (Q2 @ nn.T).max(0)
    # corner consistency: distance between the two corner sets
    dAB = np.array([np.min(np.linalg.norm(CB - q, axis=1)) for q in CA[::10]]).max()
    print('f0=%.2f N0=%g v=%g zeta=%.2f: support diff without corners %.2e tau, with corners %.2e tau (true-img signed: min %.1e max %.1e); corner sets %d/%d, A-to-B distance %.1e tau'
          % (f0, N0, v, z0, np.abs(h0 - h2).max()/tau, np.abs(h1 - h2).max()/tau, (h1 - h2).min()/tau, (h1 - h2).max()/tau, len(CA), len(CB), dAB/tau), flush=True)
