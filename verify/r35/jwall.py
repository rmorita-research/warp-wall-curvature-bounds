# J_wall = int |Riem|_E d^3x for the spherical shell f = F((r-R)/W), phi' = 2cos^2(pi tau), unit lapse (exact curvature).
import os, numpy as np, sympy as sp, pickle, sys
here = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.join(here, '..', '..'))
R, G = pickle.load(open('curvature/RG.pkl', 'rb'))
names = ['N0','f0','v','p_x','p_y','p_z','h_xx','h_xy','h_xz','h_yy','h_yz','h_zz','q_x','q_y','q_z','m_xx','m_xy','m_xz','m_yy','m_yz','m_zz']
sy = [sp.Symbol(n, positive=True) if n in ('N0','f0') else sp.Symbol(n, real=True) for n in names]
Rl = sp.lambdify(sy, sp.Array(R).tolist(), 'numpy')
def J(v, W, R0=1.0, nt=200, nc=96):
    tg, tw = np.polynomial.legendre.leggauss(nt); tg /= 2; tw /= 2; cg, cw = np.polynomial.legendre.leggauss(nc); tot = 0
    for t, wt in zip(tg, tw):
        r = R0 + W*t; F = 0.5 - t - np.sin(2*np.pi*t)/(2*np.pi); d1 = 2*np.cos(np.pi*t)**2; d2 = -2*np.pi*np.sin(2*np.pi*t)
        for c, wc in zip(cg, cw):
            n = np.array([c, np.sqrt(1-c*c), 0.]); g = -d1/W*n; H = -d2/W**2*np.outer(n, n) - d1/(W*r)*(np.eye(3)-np.outer(n, n))
            a = [1.0, max(F, 1e-300), v, *g, H[0,0], H[0,1], H[0,2], H[1,1], H[1,2], H[2,2]] + [0.0]*9
            tot += W*wt*r*r*2*np.pi*wc*np.sqrt((np.array(Rl(*a), float)**2).sum())
    return tot
for v in (0.5, 2): print('v=%g W/R=0.1: J_wall/R = %.1f' % (v, J(v, 0.1)))
