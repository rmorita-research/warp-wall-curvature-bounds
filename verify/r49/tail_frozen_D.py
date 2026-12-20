# Review 31, item 10: the frozen-metric set D of the diamond condition for the 1120 boxes of
# Corollary 5(a) (moving lapse, verify/r40/recheck_v10.log), with D exactly as defined in Sec. II:
# the ball of radius cosh(zeta)*tau around p together with the comoving image of the flat diamond,
# which drifts only along e_x, so its distance from the origin is never below that of the ball.
# Units r(p)=1, p on the equator (y=1), |c|=u; |Riem|_E = 2 sqrt6 u / (r^2 (r +- u)) decreases with r,
# so max_D tau^2 |Riem|_E is attained at r_min = 1 - cosh(zeta)*tau and at the upper end of the u-range.
# tau_E = eps*ell_E(p) = tau0*sqrt(B0/(2 sqrt6)); zeta = artanh(1/4) (the observer of Corollary 5).
import re, sys, os, math
here = os.path.dirname(os.path.abspath(__file__))
log = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, '..', 'r40', 'recheck_v10.log')
ch = math.cosh(math.atanh(0.25)); s6 = 2*math.sqrt(6)
B0 = {'c+': math.sqrt(8*(4/225 + 4/15 + 3)), 'c-': math.sqrt(8*(10/225 + 10/15 + 3))}
pat = re.compile(r'^PASS (c[+-]) u=\[([^,]+),([^\]]+)\] v=\[[^\]]+\] tau0=(\S+)')
res = {}
n = 0
for line in open(log):
    m = pat.match(line)
    if not m: continue
    n += 1
    sg, ulo, uhi, t0 = m.group(1), float(m.group(2)), float(m.group(3)), float(m.group(4))
    for lab, tau in (('tau0', t0), ('tauE', t0*math.sqrt(B0[sg]/s6))):
        r = 1 - ch*tau
        q = tau**2*s6*uhi/(r*r*(r + (uhi if sg == 'c+' else -uhi)))
        d = res.setdefault(lab, dict(rmin=9, qmax=0, over=0))
        d['rmin'] = min(d['rmin'], r); d['qmax'] = max(d['qmax'], q); d['over'] += q > 0.02
print('boxes', n)
for lab, d in res.items():
    print('%s: min radius of D %.6f, max tau^2 max_D|Riem|_E %.8f, boxes above 0.02: %d' % (lab, d['rmin'], d['qmax'], d['over']))
