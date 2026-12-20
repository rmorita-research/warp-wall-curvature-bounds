# Review 37 (section G, reviewer's argument): exponential tails versus Assumption 1 over all admissible segments.
# Profile F of Table III (sigma=8, R=1, F ~ e^{-16 (r-1)}), unit lapse, comoving metric. Observer at p=(0,b,0) with
# Eulerian momentum P(0)=(-P0,0,0); half-length T = m^{-2/5}, m = F(b) (the amplitude at p; the argument uses e^{-16 b},
# which differs by a constant factor). The geodesic of the comoving metric
#   dQ/dtau = P - v(1-f) gamma e_x,  dP/dtau = -v gamma P_x grad f      (N = 1)
# is integrated together with I = int -G(u,u) g^2 dtau (g^2 = (1-tau^2/T^2)^8, G from curvature/RG.pkl) and the
# largest Eulerian |Riem|_E and the largest |Riem| in the frame of the geodesic (the admissibility norm) along the segment. Prints T^3 I (must stay bounded under Eq. (5) with the source equation,
# grows like m^{-1/5} sqrt(b) by the argument), T^2 max|Riem|_E (-> 0: admissible for b large), and the transverse drift.
import os, sys, pickle, numpy as np, sympy as sp
from scipy.integrate import solve_ivp
here = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.join(here, '..', '..'))
R, G = pickle.load(open('curvature/RG.pkl', 'rb'))
names = ['N0','f0','v','p_x','p_y','p_z','h_xx','h_xy','h_xz','h_yy','h_yz','h_zz','q_x','q_y','q_z','m_xx','m_xy','m_xz','m_yy','m_yz','m_zz']
sy = [sp.Symbol(n, positive=True) if n in ('N0','f0') else sp.Symbol(n, real=True) for n in names]
Rl = sp.lambdify(sy, sp.Array(R).tolist(), 'numpy'); Gl = sp.lambdify(sy, G.tolist(), 'numpy')
lc = lambda x: np.logaddexp(x, -x) - np.log(2)          # log cosh, stable
def jet(Q):
    r = np.linalg.norm(Q); n = Q/r
    lF = 2*lc(8.) - lc(8*(r+1)) - lc(8*(r-1)); F = np.exp(lF)
    th = lambda x: np.tanh(np.clip(x, -50, 50)); se2 = lambda x: np.exp(-2*lc(np.clip(x, -300, 300)))
    L1 = -8*th(8*(r+1)) - 8*th(8*(r-1)); L2 = -64*se2(8*(r+1)) - 64*se2(8*(r-1))
    F1, F2 = F*L1, F*(L1**2 + L2)
    return F, F1*n, F2*np.outer(n, n) + F1/r*(np.eye(3) - np.outer(n, n))
def GR(Q, v):
    F, g, H = jet(Q)
    a = [1., max(F, 1e-300), v, *g, H[0,0], H[0,1], H[0,2], H[1,1], H[1,2], H[2,2]] + [0.]*9
    return np.array(Gl(*a), float), np.array(Rl(*a), float)
def boost(U):
    g = U[0]; b = U[1:]/U[0]; B = np.eye(4); bb = b@b
    B[0,0] = g; B[0,1:] = g*b; B[1:,0] = g*b
    if bb > 0: B[1:,1:] += (g-1)*np.outer(b, b)/bb
    return B
def riem_u(Rm, U):          # |Riem| in the frame of the geodesic's velocity U (the admissibility norm of Assumption 1)
    L = boost(U); return np.sqrt((np.einsum('pa,qb,rc,sd,pqrs->abcd', L, L, L, L, Rm)**2).sum())
def run(b, v=2., P0=0.5):
    # state: xi, (y-b)/s, z/s, P_x, P_y/s1, P_z/s1, J = int -G g^2 / m, with s = m T^2, s1 = m T (the bootstrap scales),
    # so that every component is O(1) and the tolerances act on all of them (review 39, S4)
    m = jet(np.array([0., b, 0.]))[0]; T = m**-0.4; s, s1 = m*T**2, m*T
    def unpack(Y): return np.array([Y[0], b + s*Y[1], s*Y[2]]), np.array([Y[3], s1*Y[4], s1*Y[5]])
    def rhs(tau, Y):
        Q, P = unpack(Y); F, g, _ = jet(Q); gam = np.sqrt(1 + P@P)
        Gm, _ = GR(Q, v); u = np.r_[gam, P]; dP = -v*gam*P[0]*g; dQ = P - v*(1-F)*gam*np.array([1., 0, 0])
        return np.r_[dQ[0], dQ[1]/s, dQ[2]/s, dP[0], dP[1]/s1, dP[2]/s1, -(u@Gm@u)*(1 - tau**2/T**2)**8/m]
    J = 0.; drift = 0.; rE = 0.; ru = 0.
    for sg in (1, -1):
        sol = solve_ivp(rhs, (0, sg*T), np.r_[0., 0., 0., -P0, 0., 0., 0.], method='DOP853', rtol=1e-11, atol=1e-13,
                        first_step=1e-3)
        # review 40, item 11: abort unless the integration succeeded, reached the end point and stayed finite
        if not sol.success or abs(sol.t[-1] - sg*T) > 1e-9*T or not np.all(np.isfinite(sol.y)):
            raise SystemExit('b = %g, side %+d: integration failed (%s, t_end = %r of %r)' % (b, sg, sol.message, sol.t[-1], sg*T))
        J += sg*sol.y[6, -1]; drift = max(drift, s*np.abs(sol.y[1]).max(), s*np.abs(sol.y[2]).max())
        for k in range(sol.y.shape[1]):
            Q, P = unpack(sol.y[:, k]); _, Rm = GR(Q, v)
            rE = max(rE, np.sqrt((Rm**2).sum())); ru = max(ru, riem_u(Rm, np.r_[np.sqrt(1 + P@P), P]))
    I = J*m
    return m, T, I, T**3*I, T**2*rE, T**2*ru, drift
if __name__ == '__main__':
    print('admissible for eps0 = 0.108 when T^2 max|Riem|_u <= eps0^2 = %.5f' % 0.108**2)
    print('b      m          T          int -G g^2   T^3*int    T^2max|Riem|_E T^2max|Riem|_u  drift     ratio T^3*int/(m^(-1/5)sqrt b)')
    for b in (3., 4., 5., 6., 8., 10.):
        m, T, I, TI, TrE, Tru, dr = run(b)
        print('%-5g %.3e %.3e %.4e %.4e %.3e %.3e %.2e %.4f' % (b, m, T, I, TI, TrE, Tru, dr, TI/(m**-0.2*np.sqrt(b))), flush=True)
    # large-b limit of the ratio (sqrt(b) scaling of the Gaussian core): gamma0*256*sqrt(2 pi/16)/(1/2 + 2 gamma0)
    g0 = np.sqrt(1 + 0.25)
    print('limit of the ratio as b -> infinity: %.4f' % (g0*256*np.sqrt(2*np.pi/16)/(0.5 + 2*g0)))
    print('all integrations succeeded and reached both end points with finite values')
