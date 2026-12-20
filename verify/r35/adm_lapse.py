# Review 7 issue 5: admissibility ratio kappa_adm along the sampling geodesic for a configuration with a lapse:
# spherical Alcubierre tanh wall (sigma*R=8, R=1) + even lapse bump N = 1 + A[e^{-(r-1)^2/.09}+e^{-(r+1)^2/.09}],
# at the maximizing pair (p,u) of e^{-8 zeta}(-G(u,u))/|Riem|_E (boosted observers included).
# Metric ds^2 = -N^2 dt^2 + (dx - v f dt)^2 + dy^2 + dz^2 in comoving coordinates (f,N depend on x-vt,y,z).
# ell along the geodesic is computed in the frame of the geodesic's own velocity.
import sys, os, numpy as np, sympy as sp, pickle
here = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.join(here, '..', '..'))
R, G = pickle.load(open('curvature/RG.pkl', 'rb'))
names = ['N0','f0','v','p_x','p_y','p_z','h_xx','h_xy','h_xz','h_yy','h_yz','h_zz','q_x','q_y','q_z','m_xx','m_xy','m_xz','m_yy','m_yz','m_zz']
sy = [sp.Symbol(n, positive=True) if n in ('N0','f0') else sp.Symbol(n, real=True) for n in names]
Rl = sp.lambdify(sy, sp.Array(R).tolist(), 'numpy'); Gl = sp.lambdify(sy, G.tolist(), 'numpy')
T = np.tanh; S2 = lambda a: 1/np.cosh(a)**2
s = 8.0; R0 = 1.0; w2 = 0.09
def prof(r):
    D = 2*T(s*R0)
    return ((T(s*(r+R0))-T(s*(r-R0)))/D, s*(S2(s*(r+R0))-S2(s*(r-R0)))/D,
            s*s*(-2*T(s*(r+R0))*S2(s*(r+R0))+2*T(s*(r-R0))*S2(s*(r-R0)))/D)
def lapse(r, A):
    g1 = np.exp(-(r-1)**2/w2); g2 = np.exp(-(r+1)**2/w2)
    return (1+A*(g1+g2), A*(-2*(r-1)/w2*g1 - 2*(r+1)/w2*g2),
            A*((4*(r-1)**2/w2**2-2/w2)*g1 + (4*(r+1)**2/w2**2-2/w2)*g2))
def radial(P, fn):
    r = max(np.linalg.norm(P), 1e-9); n = P/r; a, b, c = fn(r)
    return a, b*n, c*np.outer(n, n) + b/r*(np.eye(3)-np.outer(n, n))
def fields(X, v, A):
    t, x, y, z = X; P = np.array([x-v*t, y, z])
    f, gf, Hf = radial(P, prof); N, gN, HN = radial(P, lambda r: lapse(r, A))
    vals = dict(N0=N, f0=f, v=v)
    for i, c in enumerate('xyz'):
        vals['p_'+c] = gf[i]; vals['q_'+c] = gN[i]
    for i, j, c in [(0,0,'xx'),(0,1,'xy'),(0,2,'xz'),(1,1,'yy'),(1,2,'yz'),(2,2,'zz')]:
        vals['h_'+c] = Hf[i, j]; vals['m_'+c] = HN[i, j]
    a = [vals[k] for k in names]
    return f, N, np.array(Gl(*a), float), np.array(Rl(*a), float)
def metric(X, v, A):
    t, x, y, z = X; r = np.linalg.norm([x-v*t, y, z]); f = prof(r)[0]; N = lapse(r, A)[0]; b = v*f
    g = np.diag([-N*N+b*b, 1, 1, 1]); g[0, 1] = g[1, 0] = -b; return g
def christ(X, v, A, h=1e-5):
    gi = np.linalg.inv(metric(X, v, A)); dg = np.zeros((4, 4, 4))
    for c in range(4):
        e = np.zeros(4); e[c] = h; dg[:, :, c] = (metric(X+e, v, A)-metric(X-e, v, A))/(2*h)
    return 0.5*(np.einsum('ad,dbc->abc', gi, dg)+np.einsum('ad,dcb->abc', gi, dg)-np.einsum('ad,bcd->abc', gi, dg))
# orthonormal frame: e0 = (1/N)(d_t + v f d_x), e_i = d_i
def frame_u(X, U, v, A):
    f, N = fields(X, v, A)[:2]; return np.array([U[0]/N, U[1]+v*f*U[0]/N, U[2], U[3]])
def to_frame(X, u, v, A):
    f, N = fields(X, v, A)[:2]; return np.array([N*u[0], u[1]-v*f*u[0], u[2], u[3]])
def geod(X0, u0, tau, n, v, A):
    def F(Y):
        return np.r_[Y[4:], -np.einsum('abc,b,c->a', christ(Y[:4], v, A), Y[4:], Y[4:])]
    Y = np.r_[X0, u0]; h = tau/n; out = [Y.copy()]
    for _ in range(n):
        k1 = F(Y); k2 = F(Y+h/2*k1); k3 = F(Y+h/2*k2); k4 = F(Y+h*k3); Y = Y+h/6*(k1+2*k2+2*k3+k4); out.append(Y.copy())
    return out
def boost(U):
    g = U[0]; b = U[1:]/U[0]; B = np.eye(4); bb = b @ b
    B[0, 0] = g; B[0, 1:] = g*b; B[1:, 0] = g*b
    if bb > 0: B[1:, 1:] += (g-1)*np.outer(b, b)/bb
    return B
def rho_frame(Rm, U):
    L = boost(U); return np.sqrt((np.einsum('pa,qb,rc,sd,pqrs->abcd', L, L, L, L, Rm)**2).sum())
i = np.arange(200)+0.5; ph = np.arccos(1-2*i/200); th = np.pi*(1+5**0.5)*i
DIRS = np.stack([np.cos(th)*np.sin(ph), np.sin(th)*np.sin(ph), np.cos(ph)], 1)
def best_at(X0, v, A):
    _, _, Gm, Rm = fields(X0, v, A); Rn = np.sqrt((Rm**2).sum())
    best = (-Gm[0, 0]/Rn, 0.0, np.array([1., 0, 0]))
    Gne = DIRS @ Gm[0, 1:]; Gee = np.einsum('ei,ij,ej->e', DIRS, Gm[1:, 1:], DIRS)
    for z in np.linspace(0.01, 1.5, 150):
        c, sh = np.cosh(z), np.sinh(z)
        val = (-(c*c*Gm[0, 0])-2*c*sh*Gne-sh*sh*Gee)*np.exp(-8*z)/Rn
        k = np.argmax(val)
        if val[k] > best[0]: best = (val[k], z, DIRS[k])
    return best
def run(v, A, eps=0.1, m=200):
    best = None
    for r in np.linspace(0.4, 1.6, 121):
        for t in np.linspace(0, np.pi, 13):
            X0 = np.array([0., r*np.cos(t), r*np.sin(t), 0.])
            b = best_at(X0, v, A)
            if best is None or b[0] > best[0][0]: best = (b, X0)
    (eta, z, e), X0 = best
    U = np.r_[np.cosh(z), np.sinh(z)*e]; u0 = frame_u(X0, U, v, A)
    ell_u = rho_frame(fields(X0, v, A)[3], U)**-0.5; tau0 = eps*ell_u
    ells = []; d2max = 0.; d2pos = 0.; h = tau0/m
    for sg in (1, -1):
        Gs = []
        for Y in geod(X0, sg*u0, tau0, m, v, A):
            _, _, Gk, Rk = fields(Y[:4], v, A)
            Uf = to_frame(Y[:4], sg*Y[4:], v, A); Uf = Uf/np.sqrt(Uf[0]**2-Uf[1:]@Uf[1:])
            ells.append(rho_frame(Rk, Uf)**-0.5); Gs.append(Uf@Gk@Uf)
        Gs = np.array(Gs); dd = (Gs[2:]-2*Gs[1:-1]+Gs[:-2])/h**2
        d2max = max(d2max, np.abs(dd).max()); d2pos = max(d2pos, max(dd.max(), 0.))
    # C2 as defined (Sec. II): only the lower bound d^2(-G)/dtau^2 >= -C2 ell_E^-4 is used, i.e. C2 = max(G'')_+ ell_E^4,
    # with G = G(gdot,gdot). An earlier version reported the two-sided max|G''| ell_E^4 (printed here as |G''|max).
    Rn = np.sqrt((fields(X0, v, A)[3]**2).sum()); C2 = d2pos/Rn**2; C2abs = d2max/Rn**2
    return eta, z, X0[1:3], min(ells)/ell_u, C2, C2abs
if __name__ == '__main__':
    for v, A in [(2, 0), (2, 100), (0.5, 100), (5, 100)]:
        eta, z, p, k, C2, C2abs = run(v, A)
        print('v=%g A=%g  max e^-8z eta=%.4f  tanh(zeta)=%.3f  p=(%.3f,%.3f)  kappa_adm=%.6f  C2=%.3g  (two-sided |G\'\'|max ell_E^4=%.3g)' % (v, A, eta, np.tanh(z), p[0], p[1], k, C2, C2abs), flush=True)
