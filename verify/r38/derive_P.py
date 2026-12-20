# Closed form of |Riem|_U^2 / k^2 for a static pure-lapse Riemann tensor with electric part E = k diag(2,-1,-1)
# (radial, tangential, tangential) seen by an observer with spatial velocity w = (wr, wt, 0) in the static frame.
import sympy as sp, itertools, pickle, os
wr, wt = sp.symbols('wr wt', real=True)
g = sp.sqrt(1 + wr**2 + wt**2)
w = [wr, wt, 0]
L = sp.zeros(4)  # columns: new basis vectors e'_a in old components
L[0, 0] = g
for i in range(3):
    L[i+1, 0] = w[i]; L[0, i+1] = w[i]
    for j in range(3):
        L[i+1, j+1] = (1 if i == j else 0) + w[i]*w[j]/(1 + g)
E = sp.diag(2, -1, -1)
R = {}
def Rc(p, q, r, s):
    # nonzero components: R_{0i0j}=E_ij and those related by antisymmetry
    if p == 0 and r == 0 and q > 0 and s > 0: return E[q-1, s-1]
    if q == 0 and s == 0 and p > 0 and r > 0: return E[p-1, r-1]
    if p == 0 and s == 0 and q > 0 and r > 0: return -E[q-1, r-1]
    if q == 0 and r == 0 and p > 0 and s > 0: return -E[p-1, s-1]
    return 0
nz = [(p, q, r, s) for p, q, r, s in itertools.product(range(4), repeat=4) if Rc(p, q, r, s) != 0]
tot = 0
for a, b, c, d in itertools.product(range(4), repeat=4):
    comp = sum(L[p, a]*L[q, b]*L[r, c]*L[s, d]*Rc(p, q, r, s) for p, q, r, s in nz)
    tot += comp**2
G2 = sp.Symbol('G2', positive=True)
P = sp.simplify(sp.expand(tot).subs(sp.sqrt(1 + wr**2 + wt**2), sp.sqrt(G2)))
P = sp.simplify(sp.expand(P).subs(G2, 1 + wr**2 + wt**2))
print('P(wr,wt) =', sp.factor(P))
print('check static: P(0,0) =', P.subs({wr: 0, wt: 0}), '(expected 4*|E|_F^2 = 24)')
import sys
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'P.pkl')
pickle.dump(P, open(out, 'wb'))
