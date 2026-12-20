# Review 5 item 1 / review 6 issue 1: curvature radius along the sampling segment.
# At the maximizing pair (p,u) of e^{-8 zeta} eta (spherical Alcubierre tanh walls, N=1) integrate the geodesic and
# compute ell along it in the frame of the geodesic's own velocity, ell_gdot(gamma(tau)) = |Riem|_{gdot}^{-1/2}.
#  (a) kappa_fixed = min_{|tau|<=tau0} ell_gdot/ell_u(p) with tau0 = eps*ell_u(p)        (at tau=0 the ratio is 1)
#  (b) kappa_sc: self-consistent sampling time tau0 = eps*min_{|tau|<=tau0} ell_gdot, kappa_sc = tau0/(eps*ell_u(p))
import sys, os, numpy as np
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..')); os.chdir(os.path.join(here, '..', '..'))
import sampled as S
i = np.arange(400) + 0.5; _ph = np.arccos(1 - 2*i/400); _th = np.pi*(1 + 5**0.5)*i
DIRS = np.stack([np.cos(_th)*np.sin(_ph), np.sin(_th)*np.sin(_ph), np.cos(_ph)], 1)
def boost(U):            # pure boost taking (1,0,0,0) to U (orthonormal frame components)
    g = U[0]; b = U[1:]/U[0]; B = np.eye(4); bb = b @ b
    B[0, 0] = g; B[0, 1:] = g*b; B[1:, 0] = g*b
    if bb > 0: B[1:, 1:] += (g - 1)*np.outer(b, b)/bb
    return B
def rho_frame(Rm, U):
    L = boost(U); return np.sqrt((np.einsum('pa,qb,rc,sd,pqrs->abcd', L, L, L, L, Rm)**2).sum())
def best_at(X0, v, s, R0=1.0):
    _, Gm, Rm = S.fields(X0, v, R0, s); Rn = np.sqrt((Rm**2).sum())
    best = (-Gm[0, 0]/Rn, 0.0, np.array([1., 0, 0]))
    Gne = DIRS @ Gm[0, 1:]; Gee = np.einsum('ei,ij,ej->e', DIRS, Gm[1:, 1:], DIRS)
    for z in np.linspace(0.01, 2, 200):
        c, sh = np.cosh(z), np.sinh(z)
        val = (-(c*c*Gm[0, 0]) - 2*c*sh*Gne - sh*sh*Gee)*np.exp(-8*z)/Rn
        k = np.argmax(val)
        if val[k] > best[0]: best = (val[k], z, DIRS[k])
    return best, Rn
def ell_along(X0, u0, tau0, v, s, R0, m=200):
    out = []
    for sgn in (1, -1):
        for k, Y in enumerate(S.geod(X0, sgn*u0, tau0, m, v, R0, s)):
            _, _, Rm = S.fields(Y[:4], v, R0, s); U = S.to_frame(Y[:4], sgn*Y[4:], v, R0, s)
            out.append((k*tau0/m, rho_frame(Rm, U)**-0.5))
    return out
def run(v, s, R0=1.0, eps=0.1):
    best = None
    for r in np.linspace(0.6, 1.4, 161):
        for th in np.linspace(0, np.pi, 13):
            X0 = np.array([0., r*np.cos(th), r*np.sin(th), 0.])
            b, Rn = best_at(X0, v, s, R0)
            if best is None or b[0] > best[0][0]: best = (b, Rn, X0)
    (eta, z, e), Rn, X0 = best
    U = np.r_[np.cosh(z), np.sinh(z)*e]; u0 = S.frame_u(X0, U, v, R0, s)
    _, _, Rm = S.fields(X0, v, R0, s); ell_u = rho_frame(Rm, U)**-0.5
    tau0 = eps*ell_u
    k_fixed = min(l for _, l in ell_along(X0, u0, tau0, v, s, R0))/ell_u
    t = tau0                                   # fixed point tau = eps * min ell on |tau'|<=tau
    for _ in range(60):
        tn = eps*min(l for _, l in ell_along(X0, u0, t, v, s, R0, m=100))
        if abs(tn - t) < 1e-6*t: break
        t = 0.5*(t + tn)
    return eta, z, k_fixed, t/tau0
if __name__ == '__main__':
    for v in [0.5, 2, 5]:
        for s in [2, 8, 32]:
            eta, z, kf, ksc = run(v, s)
            print('v=%g sigma*R=%g  max e^-8z eta=%.4f (zeta=%.2f)  kappa_fixed=%.6f  kappa_selfconsistent=%.6f' % (v, s, eta, z, kf, ksc), flush=True)
