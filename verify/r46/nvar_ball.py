# Review 26, N5: the variation of the coordinate speed of light N at the lapse-bump pairs of Table III.
# Review 27, N2/N3: R is the smallest fixed point; E lies in B_R; denser sampling of E with local refinement.
# A ball containing the causal diamond of the sampling segment. In the comoving coordinates the metric
#     ds^2 = -N^2 dt^2 + (dxi + beta dt)^2 + dy^2 + dz^2,  beta = v(1-f) >= 0,
# is t-independent, and a future-directed causal curve has |dxi/dt + beta e_x| <= N, so |dxi/dt| <= S = N + beta.
# Let a, b be the end points of the segment (geodesic of proper half-length tau) and Dt = t_b - t_a. If every causal
# curve from a to b stays in the ball B_R(p), each point q on it has |q-a| + |b-q| <= S_R Dt (S_R = max of N + beta on
# B_R), so |q - m| <= S_R Dt/2 with m = (a+b)/2. A curve leaving B_R would have, at its first exit q1 and last
# re-entry q2, R - |a-p| + R - |b-p| <= |q1-a| + |b-q2| <= S_R Dt; hence for R > (|a-p| + |b-p| + S_R Dt)/2 no causal
# curve leaves B_R and the diamond J+(a) ∩ J-(b) lies in B_R. We take the smallest such R (fixed point) and report
# max_{B_R} |Riem|_E / |Riem|_E(p) (condition: <= 2 at eps = 0.1), for tau = tau0 = eps*ell_u and tau = tau_E = eps*ell_E.
# Inside B_R the diamond lies in the ellipsoid E = {|q-a| + |q-b| <= S_R Dt} (foci a, b; E lies in B_R, since
# |q-p| <= (|q-a| + |a-p| + |q-b| + |b-p|)/2 <= R); we also report the maximum over E (sampled in 3D with local
# refinement and mapped to the meridian half-plane), and the eps at which the maximum over E ∩ B_R
# meets the scale-invariant condition tau^2 max |Riem|_E <= 0.02 (bisection, tau = eps*ell_u).
# The configurations are axisymmetric about the x axis, so max over the ball = max over its meridian disk.
import sys, os, json
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(here, '..', '..')
src = open(os.path.join(root, 'verify', 'r45', 'table_pairs.py')).read().split('def run(')[0]
exec(compile(src, 'table_pairs_prefix', 'exec'))          # fields, grid, ball_pts, maxrho, norm_u, jets (from lam)
from scipy.integrate import solve_ivp
r = sp.sqrt(x**2 + y**2 + z**2)
F = lambda u_, sig=8: (sp.tanh(sig*(u_ + 1)) - sp.tanh(sig*(u_ - 1)))/(2*sp.tanh(sig))
bump = lambda A: 1 + A*sp.exp(-(r - 1)**2/sp.Float(0.09))
def endpoints(jf, jN, v, p, zz, e, tau):
    R0, _, a, b = fields(jf, jN, v, p[None]); U = np.r_[np.cosh(zz), np.sinh(zz)*e]
    N0, f0 = b[0][0], a[0][0]; pt = -N0*U[0] + v*(1 - f0)*U[1]; out = []
    for sg in (1, -1):
        ptl = sg*pt
        def rhs(_, Y):
            P_ = Y[None, :3]; aa = [np.asarray(t_, float).ravel()[0] for t_ in jf(*P_.T)]; bb = [np.asarray(t_, float).ravel()[0] for t_ in jN(*P_.T)]
            f, gf, N, gN = aa[0], np.array(aa[1:4]), bb[0], np.array(bb[1:4]); beta = v*(1 - f); A = ptl - beta*Y[3]
            return np.r_[beta*A/N**2 + Y[3], Y[4], Y[5], -(A*Y[3]*(-v*gf)/N**2 + A*A*gN/N**3), -A/N**2]
        sol = solve_ivp(rhs, (0, tau), np.r_[p, sg*U[1:], 0.], method='DOP853', rtol=1e-11, atol=1e-13)
        out.append((sol.y[:3, -1], sol.y[6, -1]))      # position, coordinate time (negative on the past branch)
    (pa, ta), (pb, tb) = sorted(out, key=lambda o: o[1])
    return pa, pb, tb - ta
SPH = fib(1000)
def ell_raw(p, pa, pb, Aax, R, S_=None):
    m = (pa + pb)/2; c = np.linalg.norm(pb - pa)/2; u = (pb - pa)/(2*c); Bax = np.sqrt(max(Aax**2 - c**2, 0.))
    w1 = np.cross(u, [0, 0, 1.]); w1 /= np.linalg.norm(w1); w2 = np.cross(u, w1)
    if S_ is None: S_ = np.concatenate([[[0, 0, 0]]] + [s_*SPH for s_ in np.linspace(0.05, 1, 20)])
    Q = m + np.outer(S_[:, 0]*Aax, u) + np.outer(S_[:, 1]*Bax, w1) + np.outer(S_[:, 2]*Bax, w2)
    keep = np.linalg.norm(Q - p, axis=1) <= R
    return Q[keep], S_[keep]
def merid(Q): return np.c_[Q[:, 0], np.hypot(Q[:, 1], Q[:, 2]), np.zeros(len(Q))]
def rho_at(jf, jN, v, Q):
    R_, _, _, _ = fields(jf, jN, v, merid(Q)); return np.sqrt((R_**2).sum((0, 1, 2, 3)))
def ell_max(jf, jN, v, p, pa, pb, Aax, R):
    # 20001 points (20 shells x 1000 directions + centre), then three rounds of local refinement around the best point
    # in the unit-ball parameter of the ellipsoid (radius 0.1, 0.03, 0.01; 2000 points each, kept inside the ellipsoid)
    Q, S_ = ell_raw(p, pa, pb, Aax, R); rr = rho_at(jf, jN, v, Q); k = rr.argmax(); best, sb = rr[k], S_[k]
    rng = np.random.default_rng(0)
    for h in (0.1, 0.03, 0.01):
        L = sb + h*rng.uniform(-1, 1, (2000, 3)); L = L[np.linalg.norm(L, axis=1) <= 1]
        if len(L) == 0: continue
        Q, S2 = ell_raw(p, pa, pb, Aax, R, L)
        if len(Q) == 0: continue
        rr = rho_at(jf, jN, v, Q); k = rr.argmax()
        if rr[k] > best: best, sb = rr[k], S2[k]
    return best
def SN(jf, jN, v, Q):
    _, _, a, b = fields(jf, jN, v, Q); return (b[0] + v*(1 - a[0])).max()
res = json.load(open(os.path.join(root, 'verify', 'r45', 'table_pairs.json')))
for name, A, v in [('lapse A=%g v=2' % A, A, 2) for A in (1, 3, 10, 30, 100, 300)] + [('lapse A=100 v=0.5', 100, 0.5), ('lapse A=100 v=5', 100, 5)]:
    jf = jets(F(r)); jN = jets(bump(A)); p = np.array(res[name]['p'] + [0.])
    _, d = grid(jf, jN, v, np.array([[p[0]]]), np.array([[p[1]]]))
    zz, e, rho = d['z'][0], d['e'][0], d['rho'][0]
    R0, _, _, _ = fields(jf, jN, v, p[None]); U = np.r_[np.cosh(zz), np.sinh(zz)*e]; lu = norm_u(R0[..., 0], U)**-0.5
    row = []
    for tau in (EPS*lu, EPS*rho**-0.5):
        pa, pb, Dt = endpoints(jf, jN, v, p, zz, e, tau); da, db = np.linalg.norm(pa - p), np.linalg.norm(pb - p)
        R = (da + db)/2 + 1e-12
        for _ in range(60):
            S = SN(jf, jN, v, ball_pts(p, R)); Rn = (da + db + S*Dt)/2*(1 + 1e-9)
            if abs(Rn - R) < 1e-12: break
            R = Rn
        fac = maxrho(jf, jN, v, [ball_pts(p, R)])[0]/rho; face = ell_max(jf, jN, v, p, pa, pb, S*Dt/2, R)/rho
        row.append((R/(np.cosh(zz)*EPS*rho**-0.5), fac, face))
    bN = fields(jf, jN, v, p[None])[3]; gl = np.linalg.norm([float(np.ravel(t_)[0]) for t_ in bN[1:4]])/float(np.ravel(bN[0])[0])
    def fac_eps(eps):
        tau = eps*lu; pa, pb, Dt = endpoints(jf, jN, v, p, zz, e, tau); da, db = np.linalg.norm(pa - p), np.linalg.norm(pb - p); R = (da + db)/2
        for _ in range(60):
            S = SN(jf, jN, v, ball_pts(p, R)); Rn = (da + db + S*Dt)/2*(1 + 1e-9)
            if abs(Rn - R) < 1e-12: break
            R = Rn
        return tau**2*ell_max(jf, jN, v, p, pa, pb, S*Dt/2, R)
    lo, hi = 0.02, 0.1
    if fac_eps(hi) <= EPSD2: lo = hi
    else:
        for _ in range(14):
            mid = (lo + hi)/2
            if fac_eps(mid) <= EPSD2: lo = mid
            else: hi = mid
    print('%-18s |grad ln N|=%.2f  tau0: R/R_ball=%.3f ball %.3f ellipsoid %.3f   tau_E: R/R_ball=%.3f ball %.3f ellipsoid %.3f   eps(ellipsoid, tau0)=%.4f'
          % (name, gl, *row[0], *row[1], lo), flush=True)
