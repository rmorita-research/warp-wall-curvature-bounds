# Review 12 item 4: computer-assisted proof of part (a) of Corollary 5 (monopole tail N = 1 + c/r) for ALL x = r/|c| >= 2,
# including x -> infinity, with interval arithmetic (mpmath.iv, outward rounding).
#
# Units: |c| = 1 after scaling, r(p) = 1 (so lengths are in units of r(p)); u = 1/x in [0, 1/2]; sigma = sign c.
# N(rho) = 1 + sigma*u/rho. Observer at p: tanh(zeta) = 1/4 (sinh^2 = S = 1/15), radial (c>0) or tangential (c<0).
# Static, spherically symmetric metric: E = N^2 dt/dtau and L = r^2 dphi/dtau are conserved, so along the geodesic
#   (drho/ds)^2 = V(rho) = E^2/N^2 - 1 - [c<0] S/rho^2,   w_r^2 = V,  w_t^2 = [c<0] S/rho^2,
# where w is the velocity in the static orthonormal frame. For a harmonic static lapse G_ij = -d_i d_j N / N, G_0a = 0,
# Hess N = (c/r^3) diag(2,-1,-1) (radial, tangential), so G(gdot,gdot) = u * ghat(rho) with ghat = -sigma(2V - w_t^2)/(N rho^3),
# and d^2G/ds^2 = u*(ghat'' V + ghat' V'/2) (chain rule with rho'' = V'/2). The Riemann norm in the frame of gdot is
# |Riem| = |k| sqrt(P(w_r,w_t)), k = sigma u/(N rho^3), P = 8(4wr^4 - 4wr^2wt^2 + 4wr^2 + 10wt^4 + 10wt^2 + 3) (derive_P.py),
# and in the static frame |Riem|_E = 2 sqrt6 |k|.
# Quantities checked on every box of u (see Corollary 5 and Lemma 1 of the paper):
#   (i)   rho_min > 1/1.06          (segment stays in r > R_1 when r(p) >= 1.06 R_1)
#   (ii)  kappa_adm >= eps/0.108    (admissible for eps_0 >= 0.108)
#   (iii) the size of C2 eps^2/(38 eta0) (reported; it enters (iv))
#   (iv)  ell_E(p) <= max(8.0e3, 452.8 x) lP  (with x <= 1.06 T this gives max(8.0e3, 480 T))
# with eps = min(0.1, 0.42 sqrt(u)), q = eps^2/u = min(0.01/u, 0.1764), s0 = tau0/r(p) = sqrt(q N0) P0^(-1/4).
from fractions import Fraction
from decimal import Decimal
import sys, sympy as sp
from mpmath import iv, mp
iv.dps = 30
uS, rS, SS, sgS = sp.symbols('u rho S sg', real=True)
NS = 1 + sgS*uS/rS
N0S = 1 + sgS*uS
E2 = N0S**2*(1 + SS)
def model(sg):
    V = E2/NS**2 - 1 - (SS/rS**2 if sg < 0 else 0)
    wt2 = SS/rS**2 if sg < 0 else sp.Integer(0)
    gh = -sgS*(2*V - wt2)/(NS*rS**3)
    gss = sp.diff(gh, rS, 2)*V + sp.diff(gh, rS)*sp.diff(V, rS)/2
    P = 8*(4*V**2 - 4*V*wt2 + 4*V + 10*wt2**2 + 10*wt2 + 3)
    kabs_ratio = NS*rS**3/N0S          # |k0|/|k(rho)|
    def f(e):
        rats = [r for r in e.atoms(sp.Rational) if not r.is_Integer and r.q not in (1, 2, 4, 8)]
        assert not rats, rats      # only dyadic rationals (exact in floating point)
        return sp.lambdify((uS, rS, SS, sgS), e, modules=[{}])
    return dict(V=f(V), gss=f(gss), P=f(P), kr=f(kabs_ratio))
ONE = iv.mpf(1); S = ONE/15
K8 = iv.mpf(3125)/27
sqrt8piK = iv.sqrt(iv.mpf(8)*459/(112*iv.pi))
def I(a, b): return iv.mpf([a, b])
import math
import numpy as np
from mpmath import mpf
def hi(z):
    """binary64 upper bound of the interval z (outward rounding)"""
    x = z.b if hasattr(z, 'b') else z; f = float(x)
    return f if mpf(f) >= x else float(np.nextafter(f, np.inf))
def lo(z):
    """binary64 lower bound of the interval z (outward rounding)"""
    x = z.a if hasattr(z, 'a') else z; f = float(x)
    return f if mpf(f) <= x else float(np.nextafter(f, -np.inf))
def ceil_dec(x, d):   # exact decimal upper bound of the binary64 number x (printed as a string)
    q = math.ceil(Fraction(x)*10**d); return str(Decimal(q).scaleb(-d))
def floor_dec(x, d):  # exact decimal lower bound of the binary64 number x (printed as a string)
    q = math.floor(Fraction(x)*10**d); return str(Decimal(q).scaleb(-d))
def check_box(sg, ua, ub, nr=40):
    m = MODELS[sg]; u = I(ua, ub); sgi = iv.mpf(sg)
    eta0 = 1/(iv.sqrt(6)*K8) if sg > 0 else 1/(2*iv.sqrt(6)*K8)
    # q = eps^2/u on this box (boxes are split at u = 1/17.64)
    if ub <= 1/17.64: q = iv.mpf(1764)/10000; eps = iv.mpf(42)/100*iv.sqrt(u)
    elif ua >= 1/17.64: q = iv.mpf(1)/100/u; eps = iv.mpf(1)/10
    else: raise ValueError('split box')
    N0 = 1 + sgi*u
    # exact value at rho = 1: V(1) = S (c>0) or 0 (c<0)
    P0 = 8*(4*S**2 + 4*S + 3) if sg > 0 else 8*(10*S**2 + 10*S + 3)
    s0 = iv.sqrt(q*N0)/iv.sqrt(iv.sqrt(P0))
    s0hi = hi(s0)
    # ---- enclosure of the rho-range swept for |s| <= s0
    if sg > 0:
        # monotone radial motion with speed sqrt(V) > 0 on each side; march until the lower bound of the travel time exceeds s0
        def march(direction, h=2e-3):
            # t is a rigorous lower bound (interval arithmetic) on the time needed to sweep [r, 1] (or [1, r])
            r, t = 1.0, iv.mpf(0)
            while lo(t) < s0hi:
                a, b = (r - h, r) if direction < 0 else (r, r + h)
                Vi = m['V'](u, I(a, b), S, sgi)
                if lo(Vi) <= 0: return None
                t = iv.mpf(lo(t + (iv.mpf(b) - iv.mpf(a))/iv.mpf(hi(iv.sqrt(Vi)))))
                r = a if direction < 0 else b
            return r
        rlo = march(-1); rhi = march(+1)
        if rlo is None or rhi is None: return False, 'V<=0'
    else:
        # turning point at rho = 1: bootstrap |rho - 1| <= s0 * sup_I sqrt(V+)
        d = 0.1
        for _ in range(8):
            sup = 0.0
            ed = [1 - d + 2*d*j/nr for j in range(nr + 1)]
            ed[0] = lo(iv.mpf(1) - d); ed[-1] = hi(iv.mpf(1) + d)     # outward ends; interior points shared exactly
            for j in range(nr):
                Vi = m['V'](u, I(ed[j], ed[j+1]), S, sgi); sup = max(sup, max(hi(Vi), 0.0))
            dn = hi(iv.mpf(s0hi)*iv.sqrt(iv.mpf(sup))) if sup > 0 else 0.0
            if dn > d: return False, 'bootstrap failed'
            if dn > 0.999*d: break
            d = dn*1.0000001 + 1e-15
        rlo, rhi = lo(iv.mpf(1) - d), hi(iv.mpf(1) + d)
    if not rlo > hi(ONE/iv.mpf('1.06')): return False, 'rho_min %.5f' % rlo
    # ---- kappa_adm and C2 on the swept range
    kap = 9.0; gmax = 0.0
    er = [rlo + (rhi - rlo)*j/nr for j in range(nr + 1)]; er[0] = rlo; er[-1] = rhi
    for j in range(nr):
        R = I(er[j], er[j+1])
        P = m['P'](u, R, S, sgi); kr = m['kr'](u, R, S, sgi)
        k = iv.sqrt(kr)*iv.sqrt(iv.sqrt(P0/P))
        kap = min(kap, lo(k))
        gmax = max(gmax, hi(abs(m['gss'](u, R, S, sgi))))
    term = iv.mpf(gmax)*N0**2*q/(24*38*eta0)
    Bu = sqrt8piK/(q*iv.sqrt(eta0*(1 - term)))          # = ell_E(p) * u
    ok_k = kap >= hi(eps/(iv.mpf(108)/1000))
    ok_t = hi(term) <= lo(iv.mpf(49)/1000)          # stated bound C2 eps^2/38 <= 0.049 eta0 (also guarantees 1 - term > 0)
    lim = lo(iv.mpf(max(lo(iv.mpf(8000)*ua), lo(iv.mpf('452.8')))))
    ok_B = hi(Bu) <= lim
    return ok_k and ok_t and ok_B, (rlo, kap, hi(term), hi(Bu), lim)
MODELS = {1: model(1), -1: model(-1)}
def refine(args):
    sg, a, b = args
    stack = [(a, b)]; out = dict(rmin=9, kap=9, term=0, ratio=0, n=0, bad=[])
    while stack:
        a, b = stack.pop()
        ok, info = check_box(sg, a, b)
        if not ok:
            if b - a < 1e-5: out['bad'].append((a, b, info)); continue
            c = (a + b)/2; stack += [(a, c), (c, b)]; continue
        rlo, kap, term, Bu, lim = info; out['n'] += 1
        out.setdefault('boxes', []).append((a, b, rlo, kap, term, Bu/lim))
        out['rmin'] = min(out['rmin'], rlo); out['kap'] = min(out['kap'], kap)
        out['term'] = max(out['term'], term); out['ratio'] = max(out['ratio'], hi(iv.mpf(Bu)/lim))
    return out
if __name__ == '__main__':
    import multiprocessing as mpc
    sgs = [int(a) for a in sys.argv[1:] if a in ('1', '-1')] or [1, -1]
    us = sorted(set([0.0, 1/17.64, 0.5] + [0.5*k/80 for k in range(81)]))
    allok = True
    with mpc.Pool(8) as pool:
        for sg in sgs:
            res = pool.map(refine, [(sg, a, b) for a, b in zip(us[:-1], us[1:])])
            bad = sum((r['bad'] for r in res), [])
            allok &= not bad
            print('c%s0: %d boxes, all verified: %s;  rho_min >= %s, kappa_adm >= %s, C2 eps^2/(38 eta0) <= %s, ell_E/max(8.0e3,452.8x) <= %s'
                  % ('>' if sg > 0 else '<', sum(r['n'] for r in res), 'YES' if not bad else 'NO (%d)' % len(bad),
                     floor_dec(min(r['rmin'] for r in res), 5), floor_dec(min(r['kap'] for r in res), 5), ceil_dec(max(r['term'] for r in res), 5), ceil_dec(max(r['ratio'] for r in res), 5)), flush=True)
            for bb in bad[:5]: print('   failed box', bb)
            if '-v' in sys.argv:
                for r in res:
                    for (a_, b_, rl, kp, tm, rt) in r.get('boxes', []):
                        print('  box c%s0 u=[%r,%r] rho_min>=%r kappa>=%r C2eps2/(38eta0)<=%r ell/max(..)<=%r'
                              % ('>' if sg > 0 else '<', a_, b_, rl, kp, tm, rt))
    sys.exit(0 if allok else 1)
