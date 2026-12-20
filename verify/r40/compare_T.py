# Compare a freshly derived T.pkl (python verify/r40/derive_T.py verify/r40/T_regen.pkl) with the bundled verify/r40/T.pkl.
# Exit code 0 only if every component agrees exactly (difference expands to zero).
import sys, pickle, sympy as sp
new = pickle.load(open(sys.argv[1], 'rb')); old = pickle.load(open(sys.argv[2] if len(sys.argv) > 2 else 'verify/r40/T.pkl', 'rb'))
def flat(o):
    if isinstance(o, dict): return [(k, x) for k in sorted(o, key=str) for x in flat(o[k])]
    if isinstance(o, (list, tuple)): return [x for e in o for x in flat(e)]
    if hasattr(o, 'tolist') and not isinstance(o, sp.Basic): return flat(o.tolist())
    return [o]
a, b = flat(new), flat(old)
ok = len(a) == len(b)
bad = 0
if ok:
    for x, y in zip(a, b):
        if isinstance(x, tuple): x, y = x[1], y[1]
        if sp.expand(sp.sympify(x) - sp.sympify(y)) != 0: bad += 1
print('entries', len(a), len(b), 'mismatches', bad, 'AGREE' if ok and bad == 0 else 'DIFFER')
sys.exit(0 if ok and bad == 0 else 1)
