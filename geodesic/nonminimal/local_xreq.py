"""[v2: own derivation, replaces the Fewster-Osterbrink-form used in v1]
Classical massless scalar, xi in (0,1/4], T_ab = dphi dphi - 1/2 g (dphi)^2 + xi(G_ab + g box - nabla nabla)phi^2,
box phi = xi R phi, signature -+++.  Along a timelike geodesic (u.u=-1), x = 8 pi xi phi^2:
  G_uu (1-x) = 8pi[(1/2+2xi)phidot^2 + (1/2-2xi)|grad_perp phi|^2 - xi (phi^2)'' - 2 xi^2 R phi^2]
=> int G_uu (1-x) f^2 >= - int x [c f'^2 + 2 xi R f^2],  c = 8 xi/(1+4 xi)   (complete the square)
With x <= x_m < 1:  x_m >= x_req = (A - P)/(A + D), A=int(-G_uu)_+ f^2, P=int(G_uu)_+ f^2, D=int[c f'^2+2xi R f^2]_+.
(x_req < 1 always: the bound says how close to the critical value 8 pi xi phi^2 = 1 the field must come.)
OLD DOC (v1, superseded):
Minimum field amplitude x = 8*pi*G*xi*phi_max^2 demanded by the classical Fewster–Osterbrink
inequality (gr-qc/0612064 Thm 2.1, exact in curved spacetime, 0<=xi<=1/4):
  int rho f^2 >= -2 xi int [f'^2 + 1/2 G_uu f^2 - xi R f^2] phi^2 ; moving the G_uu term left
  (x(tau)=8 pi xi phi^2 <= x_m):  int G_uu f^2 + x_m int (G_uu)_+ f^2 >= -2 x_m int (f'^2 - xi R f^2)_+
=> x_m >= x_req = max int(-G_uu) f^2 / (int (G_uu)_+ f^2 + 2 int (f'^2 - xi R f^2)_+)  (scale invariant).
usage: python local_xreq.py v sigma xi"""
import sys, json, os
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ftlkit import metrics, geodesics, curvature, pipeline
v, sig, xi = map(float, sys.argv[1:4]); RTERM = float(sys.argv[5]) if len(sys.argv)>5 else 1.0
g = metrics.alcubierre(v=v, R=1.0, sigma=sig)
dt = float(sys.argv[4]) if len(sys.argv)>4 else 0.004; nst = int(16.0/dt); GMAX = 10.0
@jax.jit
def obs(X0, v3):
    U0 = geodesics.flat_frame_u0(v3)
    X, U = geodesics.integrate(g, X0, U0, dt, nst, 1)
    def q(x, u):
        c = curvature(g, x); return u @ c.einstein @ u, jnp.trace(jnp.linalg.solve(c.g, c.einstein)) * -1.0
    Guu, R = jax.vmap(q)(X, U)   # R = -G^a_a in 4D
    return Guu, R, jnp.max(U[:, 0])
tau = np.arange(nst) * dt
best = (0, None)
vels = [[a, b, 0] for a in (-0.9, -0.6, -0.3, 0, 0.3, 0.6, 0.9) for b in (0, 0.4, 0.8) if a*a+b*b < 0.95]
for vv in vels:
    for y0 in np.linspace(0, 1.6, 9):
        Guu, R, gmax = map(np.asarray, obs(jnp.array([0., 3.0, y0, 0.]), jnp.array(vv, float)))
        if gmax > GMAX: continue  # horizon-blueshifted observers are not resolved
        neg = -Guu
        if neg.max() <= 0: continue
        for s in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4):
            for c in np.linspace(s, tau[-1] - s, 300):
                m = np.abs(tau - c) < s
                if m.sum() < 8: continue
                xx = (tau[m] - c) / s
                f = np.cos(np.pi * xx / 2); fp = -np.pi / (2 * s) * np.sin(np.pi * xx / 2)
                A = np.trapezoid(np.maximum(-Guu[m], 0) * f**2, dx=dt); P = np.trapezoid(np.maximum(Guu[m], 0) * f**2, dx=dt)
                D = np.trapezoid(np.maximum(8 * xi / (1 + 4 * xi) * fp**2 + RTERM * 2 * xi * R[m] * f**2, 0), dx=dt)
                val = (A - P) / (A + D)
                if val > best[0]:
                    best = (val, dict(v3=vv, y0=float(y0), s=float(s), c=float(c), A=float(A), P=float(P), D=float(D)))
print(f"v={v} sigma={sig} xi={xi} Rterm={RTERM}: x_req = {best[0]:.4g} (dt={dt}, observers with u^t<={GMAX})  at {best[1]}")
json.dump(dict(v=v, sigma=sig, xi=xi, rterm=RTERM, x_req=best[0], at=best[1]), open(f"xreq_v{v}_s{sig}_xi{xi}_r{RTERM}.json", "w"))
