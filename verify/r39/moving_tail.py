# Review 13 (ChatGPT Dots): in the lapse tail N = 1 + c/r of Corollary 5 the lapse moves with the bubble:
# outside the wall (f = 0) the metric is ds^2 = -N(x - v t, y, z)^2 dt^2 + dx^2 + dy^2 + dz^2, not a static monopole.
# Pointwise curvature is the same as for the static lapse (zero extrinsic curvature), but the sampling geodesic
# drifts through the lapse profile at about -v cosh(zeta) e_x. We integrate the correct geodesic for the observer of
# Corollary 5 at several evaluation points and report r_min/r0, kappa_adm and C2 (definitions as in verify/r35/monopole.py).
# Exploratory search, not part of the proof (the proof of Corollary 5(a) is verify/r40): the exterior formula
# N = 1 + c/r is continued formally along the whole segment (a segment may reach r < R_1; e.g. c>0, v=5, x=20 gives
# r_min/r0 = 0.163 in front and 0.091 behind), and the printed C2 is the two-sided max of l_E^4 |d^2 G/dtau^2|,
# an upper bound on the one-sided C2 of the paper.
import os, sys, numpy as np, sympy as sp, pickle
here = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.join(here, '..', '..'))
R, G = pickle.load(open('curvature/RG.pkl', 'rb'))
names = ['N0','f0','v','p_x','p_y','p_z','h_xx','h_xy','h_xz','h_yy','h_yz','h_zz','q_x','q_y','q_z','m_xx','m_xy','m_xz','m_yy','m_yz','m_zz']
sy = [sp.Symbol(n, positive=True) if n in ('N0','f0') else sp.Symbol(n, real=True) for n in names]
Rl = sp.lambdify(sy, sp.Array(R).tolist(), 'numpy'); Gl = sp.lambdify(sy, G.tolist(), 'numpy')
K8 = 3125/27
def lapse(P, c):
    r = np.linalg.norm(P); n = P/r
    return 1 + c/r, -c/r**2*n, c/r**3*(3*np.outer(n, n) - np.eye(3))
def fields(X, c, v):
    P = np.array([X[1]-v*X[0], X[2], X[3]]); N, gN, HN = lapse(P, c)
    vals = dict(N0=N, f0=1e-300, v=v, p_x=0, p_y=0, p_z=0, h_xx=0, h_xy=0, h_xz=0, h_yy=0, h_yz=0, h_zz=0,
                q_x=gN[0], q_y=gN[1], q_z=gN[2], m_xx=HN[0,0], m_xy=HN[0,1], m_xz=HN[0,2], m_yy=HN[1,1], m_yz=HN[1,2], m_zz=HN[2,2])
    a = [vals[k] for k in names]
    return P, N, gN, np.array(Gl(*a), float), np.array(Rl(*a), float)
def rhs(Y, c, v):
    X, ut, u = Y[:4], Y[4], Y[5:8]
    P, N, gN = fields(X, c, v)[:3]; dtN = -v*gN[0]
    return np.r_[ut, u, -2*(gN@u)/N*ut - dtN/N*ut**2, -N*gN*ut**2]
def boost(U):
    g = U[0]; b = U[1:]/U[0]; B = np.eye(4); bb = b@b
    B[0,0] = g; B[0,1:] = g*b; B[1:,0] = g*b
    if bb > 0: B[1:,1:] += (g-1)*np.outer(b, b)/bb
    return B
def rho_u(Rm, U):
    L = boost(U); return np.sqrt((np.einsum('pa,qb,rc,sd,pqrs->abcd', L, L, L, L, Rm)**2).sum())
def run(c, v, x, where, eps, m=300, e=None):
    r = x*abs(c); z = np.arctanh(0.25)
    n = {'front': np.array([1., 0, 0]), 'back': np.array([-1., 0, 0]), 'equator': np.array([0., 1, 0])}[where]
    x0 = r*n
    if e is not None: e = np.asarray(e, float)   # optional observer direction (equator_bound.py ez)
    elif c > 0: e = n
    else: e = np.array([0., 0, 1.]) if where != 'equator' else np.array([1., 0, 0])
    _, N, gN, Gm, Rm = fields(np.r_[0., x0], c, v); U = np.r_[np.cosh(z), np.sinh(z)*e]
    eta = -(U@Gm@U)/np.sqrt((Rm**2).sum())*np.exp(-8*z)
    ellE = np.sqrt((Rm**2).sum())**-0.5; ellu = rho_u(Rm, U)**-0.5; tau0 = eps*ellu; h = tau0/m
    Gs, ells, rmin = {}, [], np.inf
    for sg in (1, -1):
        Y = np.r_[0., x0, U[0]/N, U[1:]]; hh = sg*h
        for k in range(m+1):
            P, Nk, _, Gk, Rk = fields(Y[:4], c, v); Uk = np.r_[Nk*Y[4], Y[5:8]]
            Gs[sg*k] = Uk@Gk@Uk; ells.append(rho_u(Rk, Uk)**-0.5); rmin = min(rmin, np.linalg.norm(P))
            if k < m:
                k1 = rhs(Y, c, v); k2 = rhs(Y+hh/2*k1, c, v); k3 = rhs(Y+hh/2*k2, c, v); k4 = rhs(Y+hh*k3, c, v); Y = Y + hh/6*(k1+2*k2+2*k3+k4)
    g = np.array([Gs[k] for k in range(-m, m+1)])
    d2 = (g[2:] - 2*g[1:-1] + g[:-2])/h**2
    C2 = np.abs(d2).max()*ellE**4
    return eta*K8, rmin/r, min(ells)/ellu, C2, C2*eps**2/38/eta, tau0/r
if __name__ == '__main__':
    print('static-model values (v=0) must reproduce verify/r35-r36: c>0 x=1e4 r_min/r=0.952, kappa=0.929')
    for c in (1., -1.):
        for where in ('front', 'equator', 'back'):
            for v in (0., 0.5, 2., 5.):
                for x in (2., 20., 1e3, 1e4):
                    eps = min(0.1, 0.42/np.sqrt(x))
                    k8, rm, ka, C2, rel, t0 = run(c, v, x, where, eps)
                    print('c=%+g %-7s v=%-4g x=%-6g eps=%.4f K8eta=%.4f rmin/r=%.4f kappa=%.4f C2=%.3e C2eps2/38/eta=%.3e tau0/r=%.4f'
                          % (c, where, v, x, eps, k8, rm, ka, C2, rel, t0), flush=True)
