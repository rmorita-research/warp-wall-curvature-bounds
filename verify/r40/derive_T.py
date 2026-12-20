# Corollary 5(a), moving lapse: covariant Hessian of the Einstein tensor, T_{ab|cd} = (nabla_c nabla_d G)_{ab},
# for ds^2 = -N^2 dt^2 + dx^2 + dy^2 + dz^2 with N = N(t,x,y,z) arbitrary, in the Eulerian orthonormal frame
# (e_0 = d_t/N, e_i = d_i), as polynomials in the 4D jets of N up to order 4 divided by powers of N.
# Along a geodesic gamma, d^2/dtau^2 G(gdot,gdot) = T(gdot,gdot,gdot,gdot) exactly.
import sympy as sp, pickle, itertools as it
X = sp.symbols('t x y z'); Nf = sp.Function('N')(*X)
g = sp.diag(-Nf**2, 1, 1, 1); gi = g.inv()
Gam = [[[sp.simplify(sum(gi[a, d]*(sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d])) for d in range(4))/2)
         for c in range(4)] for b in range(4)] for a in range(4)]
def Riem(a, b, c, d):  # R^a_{bcd}
    return (sp.diff(Gam[a][d][b], X[c]) - sp.diff(Gam[a][c][b], X[d])
            + sum(Gam[a][c][e]*Gam[e][d][b] - Gam[a][d][e]*Gam[e][c][b] for e in range(4)))
Ric = sp.Matrix(4, 4, lambda b, d: sp.simplify(sum(Riem(a, b, a, d) for a in range(4))))
Rs = sp.simplify(sum(gi[a, b]*Ric[a, b] for a in range(4) for b in range(4)))
G = sp.simplify(Ric - Rs*g/2)
# first covariant derivative D1[c][a][b] = nabla_c G_ab
D1 = [[[sp.diff(G[a, b], X[c]) - sum(Gam[e][c][a]*G[e, b] + Gam[e][c][b]*G[a, e] for e in range(4))
        for b in range(4)] for a in range(4)] for c in range(4)]
# second: nabla_d nabla_c G_ab  (index order a,b,c,d; we contract with U^a U^b U^c U^d so ordering of c,d is irrelevant)
def D2(a, b, c, d):
    return (sp.diff(D1[c][a][b], X[d]) - sum(Gam[e][d][c]*D1[e][a][b] + Gam[e][d][a]*D1[c][e][b] + Gam[e][d][b]*D1[c][a][e] for e in range(4)))
# frame: e_0 = (1/N) d_t
fac = [1/Nf, 1, 1, 1]
# jets
jet = {}
names = {}
for k in range(0, 5):
    for idx in it.combinations_with_replacement(range(4), k):
        s = sp.Symbol('N_' + ''.join('txyz'[i] for i in idx) if k else 'N0')
        d = Nf
        for i in idx: d = sp.diff(d, X[i])
        jet[d] = s
order = sorted(jet.keys(), key=lambda e: -sp.count_ops(e))
def tojet(e):
    e = sp.expand(e)
    for d in sorted(jet, key=lambda q: -len(q.args) if isinstance(q, sp.Derivative) else 0):
        pass
    # replace highest derivatives first
    ders = sorted([d for d in jet if isinstance(d, sp.Derivative)], key=lambda q: -sum(n for _, n in q.variable_count))
    for d in ders: e = e.subs(d, jet[d])
    return sp.together(e.subs(Nf, jet[Nf]))
T = {}
for a, b, c, d in it.product(range(4), repeat=4):
    if (a, b) > (b, a) and False: continue
    T[(a, b, c, d)] = tojet(D2(a, b, c, d)*fac[a]*fac[b]*fac[c]*fac[d])
Gf = {(a, b): tojet(G[a, b]*fac[a]*fac[b]) for a in range(4) for b in range(4)}
import sys
out = sys.argv[1] if len(sys.argv) > 1 else 'verify/r40/T.pkl'   # e.g. a temporary file, then compare_T.py
pickle.dump((T, Gf), open(out, 'wb'))
print('nonzero T comps:', sum(1 for v in T.values() if v != 0), ' G frame:', {k: v for k, v in Gf.items() if v != 0})
