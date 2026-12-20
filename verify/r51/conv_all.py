# Review 33, item 4: grid doubling (513 x 257, y from 0.001 instead of 257 x 129, y from 0.002) for all
# 21 configurations of Table III, with the same code (numerics/lam.py) and definitions as numerics/runs.py
# and numerics/more.py; prints the sample maxima eta_hat and eul (Eulerian) on both grids and the change.
# Usage (from the code-release root): python verify/r51/conv_all.py [name ...]   (writes verify/r51/conv_all.json)
# Review 34: environment GRID=g257off (half-cell shift) or GRID=g769 (tripled grid), with OUT for the output file.
import sys, os, json, time
sys.path.insert(0, 'numerics')
from lam import *
r = sp.sqrt(x**2 + y**2 + z**2)
F = lambda u, sig=8: (sp.tanh(sig*(u + 1)) - sp.tanh(sig*(u - 1)))/(2*sp.tanh(sig))
# Review 35: BUMP=even uses the even lapse of Fig. 1 and verify/r48 (smooth at the origin); default single term,
# which gives identical values on the 257 x 129 grid of Table III.
if os.environ.get('BUMP') == 'even':
    bump = lambda A: 1 + A*(sp.exp(-(r - 1)**2/sp.Float(0.09)) + sp.exp(-(r + 1)**2/sp.Float(0.09)))
else:
    bump = lambda A: 1 + A*sp.exp(-(r - 1)**2/sp.Float(0.09))
cfg = {}
for v in (0.1, 0.5, 1, 2, 5, 10): cfg['alc v=%g' % v] = (F(r), sp.Integer(1), v, 1)
for ak in (2, 4, 8): cfg['ripple ak=%g' % ak] = (F(r + ak/8*sp.sin(8*x)), sp.Integer(1), 2, 1)
for n in (4, 16): cfg['steps n=%d' % n] = (sum(F(r/sp.Float(R0), 16) for R0 in np.linspace(0.7, 1.3, n))/n, sp.Integer(1), 2, 1)
for a in (0.25, 0.05): cfg['oblate a=%g' % a] = (F(sp.sqrt((x/a)**2 + y**2 + z**2)), sp.Integer(1), 2, a)
for A in (1, 3, 10, 30, 100, 300): cfg['lapse A=%g v=2' % A] = (F(r), bump(A), 2, 1)
for v in (0.5, 5): cfg['lapse A=100 v=%g' % v] = (F(r), bump(100), v, 1)
old = json.load(open('numerics/runs.json')); old.update(json.load(open('numerics/more.json')))
alias = {'alc v=2': 'alc v=2', 'lapse A=1 v=2': 'lapse A=1', 'lapse A=10 v=2': 'lapse A=10', 'lapse A=30 v=2': 'lapse A=30', 'lapse A=100 v=2': 'lapse A=100'}
names = sys.argv[1:] or list(cfg)
outp = os.environ.get('OUT', 'verify/r51/conv_all.json')
GRID = os.environ.get('GRID', 'g513')
def grid(a):
    # g513: doubled grid (default, review 33); g769: tripled grid containing the 257 x 129 points;
    # g257off: the 256 x 128 cell centres of the 257 x 129 grid (half-cell shift, review 34)
    if GRID == 'g513': return np.linspace(-1.6*a, 1.6*a, 513), np.linspace(0.001, 1.6, 257)
    if GRID == 'g769': return np.linspace(-1.6*a, 1.6*a, 769), np.linspace(0.002, 1.6, 385)
    if GRID == 'g257off':
        gx = np.linspace(-1.6*a, 1.6*a, 257); gy = np.linspace(0.002, 1.6, 129)
        return (gx[1:] + gx[:-1])/2, (gy[1:] + gy[:-1])/2
    raise SystemExit('unknown GRID ' + GRID)
res = json.load(open(outp)) if os.path.exists(outp) else {}
for k in names:
    fe, Ne, v, a = cfg[k]
    X, Y = np.meshgrid(*grid(a))
    t = time.time(); d = analyze(fe, Ne, v, X, Y)
    o = old[alias.get(k, k)]
    res[k] = dict(eta_old=o['eta_tilde'], eta_new=float(d['eta_tilde']), eul_old=o['eul_sup'], eul_new=float(d['eul_sup']))
    res[k]['change_%'] = 100*(res[k]['eta_new']/res[k]['eta_old'] - 1)
    res[k]['eul_change_%'] = 100*(res[k]['eul_new']/res[k]['eul_old'] - 1)
    print('%-18s eta %.8f -> %.8f (%+.4f%%)   eul %.6f -> %.6f (%+.3f%%)   [%.0f s]' % (k, res[k]['eta_old'], res[k]['eta_new'], res[k]['change_%'], res[k]['eul_old'], res[k]['eul_new'], res[k]['eul_change_%'], time.time() - t), flush=True)
    json.dump(res, open(outp, 'w'), indent=1)
