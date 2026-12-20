# Review 5, item 10: a certified bound C_s <= 3.339 without unverified quadrature.
# F(lam) = <|s_e|>_{e in S^2},  s_e = sum_i lam_i (1 - e_i^2),  |lam| = 1;  C_s = 1/min F.
# (1) azimuthal average in closed form; (2) polar integral (u = cos theta, uniform measure) by a lower
#     Lipschitz sum: G(u) is L-Lipschitz with L = sqrt6 + (2/pi) sqrt2, so F >= midpoint sum - L/M;
# (3) F is sqrt2-Lipschitz in lam (chordal distance), so a cell of radius r around lam is certified if
#     F_low(lam) - sqrt2 r >= target; otherwise it is split (adaptive).  Rounding errors of the double-precision
#     sums (M = 1e5 terms) are below 1e-10 and are covered by a margin of 1e-8.
import numpy as np, sys
M = 100000; L = np.sqrt(6) + 2/np.pi*np.sqrt(2)
u = -1 + (np.arange(M) + 0.5)*2/M
def F_low(lams):                       # lams: (k,3)
    l1, l2, l3 = lams[:, 0:1], lams[:, 1:2], lams[:, 2:3]
    a = (l1+l2+l3) - l3*u**2 - (1-u**2)*(l1+l2)/2
    b = np.abs((1-u**2)*(l1-l2)/2)
    # stable form: for |a|<b, <|a+b cos2phi|> = (2/pi) b [t arcsin t + sqrt((1-t)(1+t))], t = a/b; the bracket is a
    # well-conditioned function of t (derivative arcsin t is bounded), so rounding errors stay at a few ulp.
    bb = np.where(b > 0, b, 1.0); t = np.clip(a/bb, -1, 1)
    r = np.where(np.abs(a) >= b, np.abs(a), 2/np.pi*bb*(t*np.arcsin(t) + np.sqrt((1 - t)*(1 + t))))
    return r.mean(1) - L/M - 1e-8
target = 1/3.339
# fundamental domain: lam1 >= lam2 >= lam3 and lam1+lam2+lam3 >= 0 (F invariant under permutations and lam -> -lam).
# Cover it by cells of an icosphere-free product grid in spherical coordinates around the axis (1,1,1)/sqrt3.
def frame():
    e3 = np.ones(3)/np.sqrt(3); e1 = np.array([1, -1, 0])/np.sqrt(2); e2 = np.cross(e3, e1); return e1, e2, e3
e1, e2, e3 = frame()
def pts(th, ph): return (np.sin(th)[:, None]*(np.cos(ph)[:, None]*e1 + np.sin(ph)[:, None]*e2) + np.cos(th)[:, None]*e3)
# lam1>=lam2>=lam3 is a 60-degree wedge in ph; sum>=0 is th<=pi/2. Cells: (th0,dth,ph0,dph), radius bound
def cells0(n):
    th = np.linspace(0, np.pi/2, n+1); out = []
    for i in range(n):
        m = max(1, int(np.ceil(n*np.sin(th[i+1])*(np.pi/3)/(np.pi/2))))
        ph = np.linspace(-np.pi/6-1e-12, np.pi/6+1e-12, m+1)   # wedge around e1 direction
        for j in range(m): out.append((th[i], th[i+1]-th[i], ph[j], ph[j+1]-ph[j]))
    return out
def radius(c):   # chordal radius of a (th,ph) cell around its centre: <= half the diagonal in arc length
    th0, dth, ph0, dph = c; return 0.5*(dth + np.sin(th0+dth)*dph) + 1e-15   # path: theta then phi
# check that the wedge is the right one
todo = cells0(200); done = 0; worst = 9; maxdepth = 0; depth = {id(c): 0 for c in todo}
level = 0
while todo:
    C = np.array(todo); cth = C[:, 0]+C[:, 1]/2; cph = C[:, 2]+C[:, 3]/2
    P = pts(cth, cph)
    P = np.sort(P, axis=1)[:, ::-1]      # the order is irrelevant for F up to symmetry, sort for safety
    Fl = np.concatenate([F_low(P[k:k+32]) for k in range(0, len(P), 32)])
    R = np.array([radius(c) for c in todo])
    cert = Fl - np.sqrt(2)*R
    ok = cert >= target; done += ok.sum(); worst = min(worst, cert[ok].min() if ok.any() else 9)
    new = []
    for c, good in zip(todo, ok):
        if not good:
            th0, dth, ph0, dph = c
            for a in (0, 1):
                for b in (0, 1):
                    new.append((th0+a*dth/2, dth/2, ph0+b*dph/2, dph/2))
    level += 1
    print('level %d: %d cells certified, %d split, min F_low on certified cells %.6f' % (level, ok.sum(), len(new)//4, Fl[ok].min() if ok.any() else np.nan), flush=True)
    todo = new
    if level > 12: print('FAIL'); sys.exit(1)
print('all %d cells certified: min F >= %.5f  =>  C_s <= %.4f  PASS' % (done, target, 1/target))
