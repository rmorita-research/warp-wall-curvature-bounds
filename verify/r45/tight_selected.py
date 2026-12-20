# Review 25, N5: for the pairs selected in table_pairs.json, the largest eps at which the tighter condition eps_D =
# 0.11 holds on both the ball and the drift image (eps^2 * factor(eps) <= 0.0121), by bisection, and the factor (0.1/eps)^2.
import os, sys, json
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, 'table_pairs.py')).read().split("for c in cfg:")[0]
__file__ = os.path.join(here, 'table_pairs.py'); sys.argv = [sys.argv[0]]; exec(src)
sel = json.load(open(os.path.join(here, 'table_pairs.json')))
for name, fexpr, Nexpr, v, xs_ in cfg:
    s_ = sel[name]; jf = jets(fexpr); jN = jets(Nexpr)
    i = np.argmin(abs(xs_ - s_['p'][0])); ys = np.linspace(0.002, 1.6, 129); j = np.argmin(abs(ys - s_['p'][1]))
    Xg, Yg = np.meshgrid(xs_[i:i+1], ys[j:j+1]); P, d = grid(jf, jN, v, Xg, Yg)
    beta = v*(1 - d['f'][0])
    def fac(eps):
        tauE = eps*d['rho'][0]**-0.5
        return maxrho(jf, jN, v, [ball_pts(P[0], np.cosh(d['z'][0])*tauE), image_pts(P[0], d['z'][0], d['e'][0], tauE, beta, d['N'][0])]).max()/d['rho'][0]
    if 0.01*fac(0.1) <= 0.0121: lo = 0.1
    else:
        lo, hi = 0.02, 0.1
        for _ in range(30):
            mid = 0.5*(lo + hi)
            if mid**2*fac(mid) <= 0.0121: lo = mid
            else: hi = mid
    print('%-18s p=(%.4f,%.4f) eta=%.5f  eps_D=0.11: eps=%.4f  Lambda x%.2f' % (name, *P[0, :2], d['eta'][0], lo, (0.1/lo)**2), flush=True)
