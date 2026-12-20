# Compare a freshly derived P.pkl (python verify/r38/derive_P.py verify/r38/P_regen.pkl) with the bundled verify/r38/P.pkl
# and with the closed form hard-coded in tail_rigorous.py (P = 8(4wr^4 - 4wr^2wt^2 + 4wr^2 + 10wt^4 + 10wt^2 + 3)).
# Exit code 0 only if all three agree exactly.
import sys, pickle, sympy as sp
wr, wt = sp.symbols('wr wt', real=True)
new = pickle.load(open(sys.argv[1], 'rb')); old = pickle.load(open(sys.argv[2] if len(sys.argv) > 2 else 'verify/r38/P.pkl', 'rb'))
closed = 8*(4*wr**4 - 4*wr**2*wt**2 + 4*wr**2 + 10*wt**4 + 10*wt**2 + 3)
a, b = sp.expand(new - old) == 0, sp.expand(new - closed) == 0
print('derived = bundled:', a, ' derived = closed form in tail_rigorous.py:', b)
sys.exit(0 if a and b else 1)
