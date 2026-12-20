# Review 26, N11: the pairs selected by verify/r44/table_diamond.py (diamond condition on the ball only) for the oblate
# wall with axis ratio 20 and the ripple with 8a = 4, evaluated with the checks of verify/r45/table_pairs.py: factor on
# the ball and on the comoving image of the flat diamond (drift), flow speed v(1-f)/N, kappa_adm and C2 of the segment.
# Sec. S5 of the Supplemental Material quotes the image factors 2.48, 2.57 and kappa_adm = 0.67, 0.64 from this script.
import sys, os, json
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(here, '..', '..')
src = open(os.path.join(root, 'verify', 'r45', 'table_pairs.py')).read().split('def run(')[0]
exec(compile(src, 'table_pairs_prefix', 'exec'))
r = sp.sqrt(x**2 + y**2 + z**2)
F = lambda u_, sig=8: (sp.tanh(sig*(u_ + 1)) - sp.tanh(sig*(u_ - 1)))/(2*sp.tanh(sig))
r44 = json.load(open(os.path.join(root, 'verify', 'r44', 'table_diamond.json')))
for name, fe, a_ in (('oblate a=0.05', F(sp.sqrt((x/0.05)**2 + y**2 + z**2)), 0.05), ('ripple ak=4', F(r + sp.Rational(4, 8)*sp.sin(8*x)), 1)):
    p = r44[name]['p_pass']; jf = jets(fe); jN = jets(sp.Integer(1)); v = 2
    xs = np.linspace(-1.6, 1.6, 257)*a_; ys = np.linspace(0.002, 1.6, 129)
    i = np.argmin(abs(xs - p[0])); j = np.argmin(abs(ys - p[1])); X, Y = np.meshgrid(xs[i:i+1], ys[j:j+1]); P, d = grid(jf, jN, v, X, Y)
    tauE = EPS*d['rho'][0]**-0.5; beta = v*(1 - d['f'][0])
    fb, fi = maxrho(jf, jN, v, [ball_pts(P[0], np.cosh(d['z'][0])*tauE), image_pts(P[0], d['z'][0], d['e'][0], tauE, beta, d['N'][0])])/d['rho'][0]
    sg = segment(jf, jN, v, P[0], d['z'][0], d['e'][0])
    print('%-14s r44 pair p=(%.4f,%.4f) eta=%.5f ball=%.3f image=%.3f flow=%.2f kappa_adm=%.4f (eps_0 >= %.3f) C2=%.3g (two-sided %.3g)'
          % (name, *P[0, :2], d['eta'][0], fb, fi, beta/d['N'][0], sg['kappa'], EPS/sg['kappa'], sg['C2'], sg['C2abs']), flush=True)
