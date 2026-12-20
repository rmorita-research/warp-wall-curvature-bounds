# Localized Theorem 1 (any sign of c): with a radial cutoff chi (=1 on B_R, linear to 0 on [R,2R]),
# the boundary terms become  b1 = int chi s_x = -int grad_perp chi . grad_perp N,
#                            b2 = int chi d_x Phi = -int N_x d_x chi   (Phi = N_x where f is constant).
# Check that b1 -> -(8 pi/3) c and b2 -> -(4 pi/3) c as R grows, for N = 1 + c*h(r)/r with a smooth core
# and an extra quadrupole term that decays faster.
import numpy as np
def run(c, R, q=0.0, n=241):
    L = 2*R; g = np.linspace(-L, L, n); h = g[1]-g[0]
    X, Y, Z = np.meshgrid(g, g, g, indexing='ij'); r = np.sqrt(X*X+Y*Y+Z*Z)
    N = 1 + c/np.sqrt(r*r+1) + q*(3*Z*Z - r*r)/(r*r+1)**2.5
    Nx, Ny, Nz = np.gradient(N, h, edge_order=2)
    chi_r = np.where(r < R, 0.0, np.where(r < 2*R, -1.0/R, 0.0))    # chi'(r)
    rr = np.maximum(r, 1e-12)
    cx, cy, cz = chi_r*X/rr, chi_r*Y/rr, chi_r*Z/rr
    b1 = -(cy*Ny + cz*Nz).sum()*h**3; b2 = -(Nx*cx).sum()*h**3
    return b1, b2
for c in (1.0, -1.0):
    for R in (5, 10, 20):
        b1, b2 = run(c, R, q=0.5)
        print('c=%+.0f R=%3d  b1=%.4f (-(8pi/3)c=%.4f)  b2=%.4f (-(4pi/3)c=%.4f)' % (c, R, b1, -8*np.pi/3*c, b2, -4*np.pi/3*c))
