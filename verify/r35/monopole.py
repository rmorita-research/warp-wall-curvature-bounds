# Review 7 issues 1/4: regularity of the lapse tail N = 1 + c/r (f = 0 there).
# At a tail point p at radius r, the best observer (tanh zeta = 1/4, radial boost for c>0, tangential for c<0)
# has e^{-8 zeta} eta = 1/(sqrt6 K8) (c>0) or 1/(2 sqrt6 K8) (c<0) exactly. We integrate its geodesic over
# |tau| <= tau0 = eps*ell_u(p) and compute C2 = max|d^2 G(gdot,gdot)/dtau^2| * ell_E(p)^4 and the admissibility ratio
# kappa_adm, plus the reach of the sampling segment relative to r (max coordinate displacement / r).
import os, numpy as np, sympy as sp, pickle
here = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.join(here, '..', '..'))
R, G = pickle.load(open('curvature/RG.pkl', 'rb'))
names = ['N0','f0','v','p_x','p_y','p_z','h_xx','h_xy','h_xz','h_yy','h_yz','h_zz','q_x','q_y','q_z','m_xx','m_xy','m_xz','m_yy','m_yz','m_zz']
sy = [sp.Symbol(n, positive=True) if n in ('N0','f0') else sp.Symbol(n, real=True) for n in names]
Rl = sp.lambdify(sy, sp.Array(R).tolist(), 'numpy'); Gl = sp.lambdify(sy, G.tolist(), 'numpy')
K8 = 3125/27
def fields(x, c):
    r = np.linalg.norm(x); n = x/r; N = 1 + c/r; gN = -c/r**2*n; HN = c/r**3*(3*np.outer(n, n) - np.eye(3))
    vals = dict(N0=N, f0=1e-300, v=0.0, p_x=0, p_y=0, p_z=0, h_xx=0, h_xy=0, h_xz=0, h_yy=0, h_yz=0, h_zz=0,
                q_x=gN[0], q_y=gN[1], q_z=gN[2], m_xx=HN[0,0], m_xy=HN[0,1], m_xz=HN[0,2], m_yy=HN[1,1], m_yz=HN[1,2], m_zz=HN[2,2])
    a = [vals[k] for k in names]
    return N, gN, np.array(Gl(*a), float), np.array(Rl(*a), float)
def rhs(Y, c):
    t, x, ut, u = Y[0], Y[1:4], Y[4], Y[5:8]
    N, gN = fields(x, c)[:2]
    return np.r_[ut, u, -2*(gN@u)/N*ut, -N*gN*ut**2]
def boost(U):
    g = U[0]; b = U[1:]/U[0]; B = np.eye(4); bb = b@b
    B[0,0] = g; B[0,1:] = g*b; B[1:,0] = g*b
    if bb > 0: B[1:,1:] += (g-1)*np.outer(b, b)/bb
    return B
def rho_u(Rm, U):
    L = boost(U); return np.sqrt((np.einsum('pa,qb,rc,sd,pqrs->abcd', L, L, L, L, Rm)**2).sum())
def run(c, r, eps, m=400):
    z = np.arctanh(0.25); x0 = np.array([r, 0., 0.]); e = np.array([1., 0, 0]) if c > 0 else np.array([0., 1, 0])
    N, gN, Gm, Rm = fields(x0, c); U = np.r_[np.cosh(z), np.sinh(z)*e]
    eta = -(U@Gm@U)/np.sqrt((Rm**2).sum())*np.exp(-8*z)
    ellE = np.sqrt((Rm**2).sum())**-0.5; ellu = rho_u(Rm, U)**-0.5; tau0 = eps*ellu; h = tau0/m
    Gs, ells, disp, rmin = {}, [], 0., np.inf
    for sg in (1, -1):
        Y = np.r_[0., x0, U[0]/N, sg*U[1:]]
        for k in range(m+1):
            Nk, _, Gk, Rk = fields(Y[1:4], c); Uk = np.r_[Nk*Y[4], Y[5:8]]
            Gs[sg*k] = Uk@Gk@Uk; ells.append(rho_u(Rk, Uk)**-0.5); disp = max(disp, np.linalg.norm(Y[1:4]-x0)); rmin = min(rmin, np.linalg.norm(Y[1:4]))
            if k < m:
                k1 = rhs(Y, c); k2 = rhs(Y+h/2*k1, c); k3 = rhs(Y+h/2*k2, c); k4 = rhs(Y+h*k3, c); Y = Y + h/6*(k1+2*k2+2*k3+k4)
    ks = np.arange(-m, m+1); g = np.array([Gs[k] for k in ks])
    d2 = (g[2:] - 2*g[1:-1] + g[:-2])/h**2
    global RMIN; RMIN = rmin/r
    return eta*K8, np.abs(d2).max()*ellE**4, min(ells)/ellu, disp/r, ellE/r
def scan_basic():
    print('target K8*eta: c>0 %.5f  c<0 %.5f' % (1/6**0.5, 1/(2*6**0.5)))
    for c in (1., -1.):
        for x in (2, 5, 20, 100, 1000):
            for eps in (0.1, 0.01):
                k8eta, C2, kad, d, le = run(c, x*abs(c), eps)
                print('c=%+g r/|c|=%-5g eps=%-5g K8*e^-8z*eta=%.5f  C2=%.3e  kappa_adm=%.5f  reach/r=%.3e  ell_E/r=%.3g' % (c, x, eps, k8eta, C2, kad, d, le), flush=True)

def scan_scaled():
    # epsilon chosen so that the segment stays within ~5% of r: eps = min(0.1, 0.42/sqrt(x)), x = r/|c|
    print('scaled eps: x, eps, K8*eta, C2, C2*eps^2/38 / eta0, kappa_adm, reach/r, ell bound/(x lP)')
    for c in (1., -1.):
        for x in (1.2, 2, 3, 5, 10, 20, 50, 100, 1e3, 1e4):
            eps = min(0.1, 0.42/np.sqrt(x)); k8eta, C2, kad, d, le = run(c, x*abs(c), eps)
            eta0 = k8eta/K8; red = C2*eps**2/38/eta0
            bound = 3.2305/eps**2/np.sqrt(eta0-C2*eps**2/38)   # sqrt(8 pi K) = 3.2305 (Lambda = 323.05/sqrt(eta) at eps=0.1)
            print('c=%+g x=%-7g eps=%.4f  %.5f  C2=%.3e  %.2e  kappa=%.4f  reach=%.3f  bound/x=%.1f' % (c, x, eps, k8eta, C2, red, kad, d, bound/x), flush=True)

def scan_dense():
    # dense log grid x in [2, 1e6]; bound on ell_E(p) in units of lP, and r_min/r along the segment
    print('dense: worst bound/max(8.0e3, 450x), min r_min/r, min kappa_adm, max C2 eps^2/38/eta0')
    for c in (1., -1.):
        worst = (0, None); rm = 1; km = 1; cm = 0
        for x in np.r_[np.geomspace(2, 1e4, 161), 3e4, 1e5, 1e6]:
            eps = min(0.1, 0.42/np.sqrt(x)); k8eta, C2, kad, d, le = run(c, x*abs(c), eps, m=200)
            eta0 = k8eta/K8; b = 3.2305/eps**2/np.sqrt(eta0-C2*eps**2/38)
            q = b/max(8.0e3, 450*x); worst = max(worst, (q, x)); rm = min(rm, RMIN); km = min(km, kad); cm = max(cm, C2*eps**2/38/eta0)
        print('c=%+g  worst ratio %.4f at x=%.4g   min r_min/r %.4f   min kappa_adm %.4f   max C2-term %.2e' % (c, worst[0], worst[1], rm, km, cm), flush=True)
if __name__ == '__main__':
    import sys
    if 'dense' in sys.argv: scan_dense(); sys.exit()
    if 'scaled' not in sys.argv: scan_basic()
    scan_scaled()
