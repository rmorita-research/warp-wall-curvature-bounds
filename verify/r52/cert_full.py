"""Full-space evaluation of the configuration-wise certificate, Eq. (certificate):
    eta_tilde >= [ (3/4) v^2 ||grad_perp f||^2 + ||grad_perp N||^2 ] / ( K_8 * int N^2 |Riem|_E d^3x ).
All shapes below are axisymmetric about the x axis, so the integrals reduce to (x, s) with
s = sqrt(y^2+z^2) and d^3x = 2 pi s ds dx (midpoint rule).  At (x, s, 0): f_y = f_s, f_z = 0,
f_yy = f_ss, f_zz = f_s/s, f_xy = f_xs, f_xz = f_yz = 0 (same for N).  |Riem|_E is the Frobenius
norm of the Eulerian frame components (Lemma 2), invariant under rotations about x.
Shapes as in the earlier 64^3-box evaluation: f = (1+tanh((1.5-rho_e)/W))/2,
rho_e = sqrt((x/a_x)^2 + (s/a_s)^2), v = 2.  The box extends to rho_e = 1.5+18*max(W,...)
so the whole wall is included (the earlier box |x_i|<3.93 cut the oblate and prolate walls).
Usage: see __main__ (grid step = W/h_factor, default 40; box padding; form even|raw)
"""
import sys, numpy as np, sympy as sp

K8 = 3125/27
H_F = 1/(18.63*K8)
v = 2.0

x, s = sp.symbols('x s', real=True)

def jet(expr):
    d = {}
    d['f'] = sp.lambdify((x, s), expr, 'numpy')
    d['x'] = sp.lambdify((x, s), sp.diff(expr, x), 'numpy')
    d['s'] = sp.lambdify((x, s), sp.diff(expr, s), 'numpy')
    d['xx'] = sp.lambdify((x, s), sp.diff(expr, x, 2), 'numpy')
    d['xs'] = sp.lambdify((x, s), sp.diff(expr, x, s), 'numpy')
    d['ss'] = sp.lambdify((x, s), sp.diff(expr, s, 2), 'numpy')
    return d

def ev(d, X, S):
    out = {}
    for k, fn in d.items():
        val = fn(X, S)
        out[k] = np.broadcast_to(np.asarray(val, dtype=float), X.shape).copy()
    return out

def riem_norm(F, Nj, S):
    """Frobenius norm of the frame Riemann tensor from Lemma 2 (index 0=n,1=x,2=y,3=z), vectorized."""
    n = S.size
    w = 1 - F['f']; Nv = Nj['f']; V = v/Nv
    p = [F['x'], F['s'], np.zeros(n)]
    h = np.zeros((3, 3, n)); h[0, 0] = F['xx']; h[0, 1] = h[1, 0] = F['xs']; h[1, 1] = F['ss']; h[2, 2] = F['s']/S
    q = [Nj['x']/Nv, Nj['s']/Nv, np.zeros(n)]
    M = np.zeros((3, 3, n)); M[0, 0] = Nj['xx']/Nv; M[0, 1] = M[1, 0] = Nj['xs']/Nv; M[1, 1] = Nj['ss']/Nv; M[2, 2] = Nj['s']/(S*Nv)
    comps = []   # (value, multiplicity in the full sum over abcd)
    fx = p[0]; Nx = q[0]; pp = p[1]**2 + p[2]**2
    comps.append((M[0, 0] + V**2*(w*h[0, 0] - fx**2 + 0.25*pp) - V**2*w*fx*Nx, 4))  # R_0101
    for a in (1, 2):
        comps.append((M[0, a] + V**2/2*(w*h[0, a] - 2*fx*p[a] - w*p[a]*Nx), 8))       # R_010a
        comps.append((V/2*(h[0, a] + (p[a]*Nx - 2*fx*q[a])), 8))                      # R_011a
        for b in (1, 2):
            if b >= a:
                m = 4 if a == b else 8
                comps.append((M[a, b] - 0.75*V**2*p[a]*p[b], m))                    # R_0a0b
                comps.append((-0.25*V**2*p[a]*p[b], m))                             # R_1a1b
            comps.append((V/2*(h[a, b] - p[a]*q[b]), 8))                            # R_0a1b
    comps.append((-V/2*(p[1]*q[2] - p[2]*q[1]), 8))                                 # R_0123
    # R_0a1b with a!=b contains R_0213 and R_0312 (cyclic identity: R_0123+R_0231+R_0312=0) -> counted above
    tot = sum(m*c**2 for c, m in comps)
    return np.sqrt(tot)

def cert(name, fexpr, Nexpr, Lx, Ls, hstep, chunk=400):
    F = jet(fexpr); Nj = jet(Nexpr)
    nx = int(np.ceil(2*Lx/hstep)); ns = int(np.ceil(Ls/hstep))
    hx = 2*Lx/nx; hs = Ls/ns
    xs = -Lx + (np.arange(nx) + 0.5)*hx
    ss = (np.arange(ns) + 0.5)*hs
    num_f = num_N = den = 0.0
    for i0 in range(0, nx, chunk):
        X, S = np.meshgrid(xs[i0:i0+chunk], ss, indexing='ij')
        X = X.ravel(); S = S.ravel()
        Fv = ev(F, X, S); Nv = ev(Nj, X, S)
        wgt = 2*np.pi*S*hx*hs
        num_f += np.sum(wgt*Fv['s']**2)
        num_N += np.sum(wgt*Nv['s']**2)
        den += np.sum(wgt*Nv['f']**2*riem_norm(Fv, Nv, S))
    b = (0.75*v**2*num_f + num_N)/(K8*den)
    Lam = 15000.9*np.sqrt(H_F/b)
    print(f'{name:22s} grid {nx}x{ns}  bound={b:.4e}  Lambda<={Lam:.4g}', flush=True)
    return b

if __name__ == '__main__':
    # Usage: python cert_full.py [h_factor] [pad] [form]
    #   form 'even' (default, review 35): f = [tanh((R+rho_e)/W) + tanh((R-rho_e)/W)]/2 and the even lapse
    #   N = 1 + A[exp(-(r-R)^2/(0.4R)^2) + exp(-(r+R)^2/(0.4R)^2)], both even in rho_e (r), hence smooth at the centre;
    #   f is cut off (C^2) between rho_e = R+18W and R+19W so that grad f has compact support;
    #   form 'raw': the earlier f = (1+tanh((R-rho_e)/W))/2 and the single-term lapse, which are not C^1 at the
    #   origin (F'(0) != 0): the curvature diverges there like 1/rho_e although the integrals converge.
    fac = float(sys.argv[1]) if len(sys.argv) > 1 else 40.0
    pad = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
    form = sys.argv[3] if len(sys.argv) > 3 else 'even'
    print(f'step W/{fac:g}, box to rho_e = R + {pad:g} W (lapse: R + {pad:g}*0.6), form {form}')
    R = sp.Rational(3, 2)
    def cut(q, W):   # C^2 cutoff P(t) = 1 - 10t^3 + 15t^4 - 6t^5, t = (q - R - 18W)/W clipped to [0,1] (compact support of grad f)
        t = sp.Piecewise((0, q < R + 18*W), (1, q > R + 19*W), ((q - R - 18*W)/W, True))
        return 1 - 10*t**3 + 15*t**4 - 6*t**5
    if form == 'even':
        prof = lambda q, W: (sp.tanh((R + q)/W) + sp.tanh((R - q)/W))/2*cut(q, W)
        lapse = lambda A, rr: 1 + A*(sp.exp(-((rr - R)/(sp.Rational(2, 5)*R))**2) + sp.exp(-((rr + R)/(sp.Rational(2, 5)*R))**2))
    else:
        prof = lambda q, W: (1 + sp.tanh((R - q)/W))/2
        lapse = lambda A, rr: 1 + A*sp.exp(-((rr - R)/(sp.Rational(2, 5)*R))**2)
    r = sp.sqrt(x**2 + s**2)
    one = sp.Integer(1)
    res = {}
    for W in (0.2, 0.4, 0.8):
        Ws = sp.nsimplify(W); e = 1.5 + pad*W
        res[f'sphere W={W}'] = cert(f'sphere W={W} (W/R={W/1.5:.3f})', prof(r, Ws), one, e, e, W/fac)
    for a in (2, 4):
        W = 0.4; Ws = sp.nsimplify(W); e = 1.5 + pad*W
        res[f'prolate a={a}'] = cert(f'prolate a={a}', prof(sp.sqrt((x/a)**2 + s**2), Ws), one, a*e, e, W/fac)
        res[f'oblate a={a}'] = cert(f'oblate a={a}', prof(sp.sqrt(x**2 + (s/a)**2), Ws), one, e, a*e, W/fac)
    for A in (3, 30):
        W = 0.4; Ws = sp.nsimplify(W); e = 1.5 + pad*0.6
        res[f'lapse A={A}'] = cert(f'sphere+lapse A={A}', prof(r, Ws), lapse(A, r), e, e, W/fac)
    lo = min(res.values())
    print(f'weakest: {min(res, key=res.get)}  bound={lo:.5e}  Lambda<={15000.9*np.sqrt(H_F/lo):.6g} (from the unrounded value)')
