# Review 7 issue 1: share delta of the lapse-weighted curvature on points where C2 > Cbar (Corollary "Regular part"),
# for thin spherical shells with unit lapse, in the planar-wall approximation (W/R -> 0): f = F(s/W), s = n.(x-vt,y,z),
# n uniform over the sphere (weight sin(theta), theta = angle(n, e_x)). At each point all observers with
# tanh(zeta) in {0, 1/8, 1/4} and 30 boost directions; geodesics integrated over |tau| <= tau0 = eps*ell_u(p).
# C2(p) = max over observers and segment of (d^2 G(gdot,gdot)/dtau^2)_+ * ell_E(p)^4 (as defined in Sec. II: only the lower
# bound d^2(-G)/dtau^2 >= -C2 ell_E^-4 is used). An earlier version used |d^2 G/dtau^2|; both shares are printed.
import os, sys, numpy as np, sympy as sp, pickle
here = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.join(here, '..', '..'))
R, G = pickle.load(open('curvature/RG.pkl', 'rb'))
names = ['N0','f0','v','p_x','p_y','p_z','h_xx','h_xy','h_xz','h_yy','h_yz','h_zz','q_x','q_y','q_z','m_xx','m_xy','m_xz','m_yy','m_yz','m_zz']
sy = [sp.Symbol(n, positive=True) if n in ('N0','f0') else sp.Symbol(n, real=True) for n in names]
def vec(exprs):
    fs = [[sp.lambdify(sy, e, 'numpy') for e in row] for row in exprs]
    def call(*a):
        sh = np.broadcast(*a).shape
        return np.array([[np.broadcast_to(np.asarray(f(*a), float), sh) for f in row] for row in fs])
    return call
Gv = vec(G.tolist()); Rflat = sp.Array(R).reshape(16, 16).tolist(); Rv = vec(Rflat)
# ---------------- profiles: phi' on [-1/2,1/2], unit integral --------------------------------------------------
TT = np.linspace(-0.5, 0.5, 2000001); dT = TT[1]-TT[0]
def make(dphi):
    d1 = dphi(TT); d1 /= d1.sum()*dT
    d2 = np.gradient(d1, dT); F = 1 - np.cumsum(d1)*dT; F -= F[-1]; F /= F[0]
    return F, d1, d2
def bump(a):
    def g(t):
        u = 1 - 4*t*t; out = np.zeros_like(t); m = u > 0; out[m] = np.exp(-a/u[m]); return out
    return g
def mollified_cos2(mu):
    # phi' = 2cos^2(pi t) on |t|<=1/2 convolved with the standard bump of width mu, rescaled to |t|<=1/2
    def g(t):
        s = t*(1+mu); base = lambda x: np.where(np.abs(x) <= 0.5, 2*np.cos(np.pi*x)**2, 0.)
        k = np.linspace(-mu/2, mu/2, 201)[1:-1]; wk = np.exp(-1/(1-(2*k/mu)**2)); wk /= wk.sum()
        return sum(w*base(s-kk) for kk, w in zip(k, wk))
    return g
PROF = {'bump1': bump(1.0), 'bump0.3': bump(0.3), 'cos2_mu0.01': mollified_cos2(0.01)}
# ---------------- geometry -------------------------------------------------------------------------------------
def jets(tau, n, v, P):
    F, d1, d2 = P; tau = np.asarray(tau, float)
    f = np.interp(tau, TT, F, left=1.0, right=0.0); p = np.interp(tau, TT, d1, left=0., right=0.); h = np.interp(tau, TT, d2, left=0., right=0.)
    return f, -p, -h            # grad f = -phi' n, Hess f = -phi'' n n
def curv(tau, n, v, P):
    f, a, b = jets(tau, n, v, P)
    vals = [1.0, np.maximum(f, 1e-300), v, a*n[0], a*n[1], a*n[2], b*n[0]*n[0], b*n[0]*n[1], b*n[0]*n[2], b*n[1]*n[1], b*n[1]*n[2], b*n[2]*n[2]] + [0.0]*9
    return Gv(*vals), Rv(*vals)
def christ_apply(f, df, n4, v, u):
    # metric g_tt = -1+v^2 f^2, g_tx = -v f; d_c g_ab = (dg_ab/df) df n4_c ; returns Gamma^a_bc u^b u^c (vectorized)
    B = u.shape[1]; dg = np.zeros((4, 4, B)); dg[0, 0] = 2*v*v*f; dg[0, 1] = dg[1, 0] = -v
    gi = np.zeros((4, 4, B)); gi[0, 0] = -1; gi[0, 1] = gi[1, 0] = -v*f; gi[1, 1] = 1-v*v*f*f; gi[2, 2] = gi[3, 3] = 1
    dc = df*n4[:, None]                              # (4,B): d_c f
    un = (n4[:, None]*u).sum(0)*df                   # u^c d_c f
    t1 = np.einsum('dbB,bB->dB', dg, u)*un           # d_c g_db u^b u^c (twice, symmetric)
    t2 = np.einsum('bcB,bB,cB->B', dg, u, u)*dc      # d_d g_bc u^b u^c
    return 0.5*np.einsum('adB,dB->aB', gi, 2*t1 - t2)
def to_frame(f, v, u): return np.array([u[0], u[1]-v*f*u[0], u[2], u[3]])
def from_frame(f, v, U): return np.array([U[0], U[1]+v*f*U[0], U[2], U[3]])
def boostL(U):
    g = U[0]; b = U[1:]/U[0]; B = np.eye(4); bb = b@b
    B[0, 0] = g; B[0, 1:] = g*b; B[1:, 0] = g*b
    if bb > 0: B[1:, 1:] += (g-1)*np.outer(b, b)/bb
    return B
i_ = np.arange(30)+0.5; ph = np.arccos(1-2*i_/30); th = np.pi*(1+5**0.5)*i_
DIRS = np.stack([np.cos(th)*np.sin(ph), np.sin(th)*np.sin(ph), np.cos(ph)], 1)
OBS = [np.array([1., 0, 0, 0])] + [np.r_[np.cosh(z), np.sinh(z)*e] for z in (np.arctanh(1/8), np.arctanh(1/4)) for e in DIRS]
OBS = np.array(OBS).T                                  # (4, B)
def C2_at(tau, n, v, P, eps=0.1, m=100):
    Gm, Rm = curv(np.array(tau), n, v, P); Rm = Rm.reshape(4, 4, 4, 4); rhoE = np.sqrt((Rm**2).sum())
    if rhoE == 0: return 0., np.inf, np.inf
    ellE = rhoE**-0.5
    ellu = np.array([np.sqrt((np.einsum('pa,qb,rc,sd,pqrs->abcd', *(boostL(OBS[:, k]),)*4, Rm)**2).sum())**-0.5 for k in range(OBS.shape[1])])
    tau0 = eps*ellu; h = tau0/m; n4 = np.array([-v*n[0], n[0], n[1], n[2]])
    f0 = jets(np.array(tau), n, v, P)[0]
    best = 0.; bestp = 0.
    for sg in (1, -1):
        X = np.zeros((4, OBS.shape[1])); X[1:] = (tau*n)[:, None]; u = from_frame(f0, v, sg*OBS)
        Gs = []
        for k in range(m+1):
            s = n4@X; f, a, b = jets(s, n, v, P)
            vals = [1.0, np.maximum(f, 1e-300), v, a*n[0], a*n[1], a*n[2], b*n[0]*n[0], b*n[0]*n[1], b*n[0]*n[2], b*n[1]*n[1], b*n[1]*n[2], b*n[2]*n[2]] + [0.0]*9
            Gk = Gv(*vals); U = to_frame(f, v, u); Gs.append(np.einsum('aB,abB,bB->B', U, Gk, U))
            if k == m: break
            def rhs(X, u):
                s = n4@X; f, a, _ = jets(s, n, v, P); return u, -christ_apply(f, a, n4, v, u)
            k1 = rhs(X, u); k2 = rhs(X+h/2*k1[0], u+h/2*k1[1]); k3 = rhs(X+h/2*k2[0], u+h/2*k2[1]); k4 = rhs(X+h*k3[0], u+h*k3[1])
            X = X + h/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]); u = u + h/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
        Gs = np.array(Gs); dd = (Gs[2:]-2*Gs[1:-1]+Gs[:-2])/h**2
        best = max(best, np.abs(dd).max()); bestp = max(bestp, max(dd.max(), 0.))
    return rhoE, bestp*ellE**4, best*ellE**4
def share(prof, v, nt=100, nth=8, eps=0.1):
    P = make(PROF[prof]); u = np.linspace(-1, 1, nt); taus = 0.5*np.sign(u)*np.abs(u)**0.5*0.9999  # denser near edges
    taus = np.unique(np.r_[taus, np.linspace(-0.4999, 0.4999, nt)])
    ths = (np.arange(nth)+0.5)*np.pi/nth
    W, C, CA = [], [], []
    for t in ths:
        n = np.array([np.cos(t), np.sin(t), 0.])
        for k, tau in enumerate(taus):
            rho, c2, c2a = C2_at(tau, n, v, P, eps)
            dtau = (taus[min(k+1, len(taus)-1)] - taus[max(k-1, 0)])/2
            W.append(rho*np.sin(t)*dtau); C.append(c2); CA.append(c2a)
    W, C, CA = np.array(W), np.array(C), np.array(CA); tot = W.sum()
    return {cb: W[C > cb].sum()/tot for cb in (0.7, 2, 5, 20)}, np.percentile(C[W > 0], [50, 90, 99]), {cb: W[CA > cb].sum()/tot for cb in (0.7, 2, 5, 20)}
if __name__ == '__main__':
    profs = sys.argv[1].split(',') if len(sys.argv) > 1 else list(PROF)
    vs = [float(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [0.5, 2]
    for pr in profs:
        for v in vs:
            sh, pc, sha = share(pr, v)
            print('%-12s v=%-4g  delta(C2>Cbar): ' % (pr, v) + '  '.join('Cbar=%g: %.2e' % kv for kv in sh.items()) + '   C2 percentiles(50,90,99) %s' % np.array2string(pc, precision=3)
                  + '   [two-sided |G\'\'|: ' + '  '.join('%.2e' % x for x in sha.values()) + ']', flush=True)
