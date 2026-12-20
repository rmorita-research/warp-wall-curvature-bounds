# Review 12 (ChatGPT, item 5): counterexample to Proposition S2(iv) (then numbered 2) as stated.
# Metric ds^2 = -N^2 dt^2 + (dx + beta dt)^2 + dy^2 + dz^2 with beta = -t*h(x,y,z) near t=0 (U=0, g = -d_t beta = h).
# Choose Hess N = (q e_x^T + e_x q^T)/(2N) + lam*I at the origin with q = grad h; then the spatial Einstein tensor
# in the Eulerian frame is 2 lam/N * I and G_nn = G_ni = 0: no observer sees negative energy although Riem != 0.
import sympy as sp
t, x, y, z = sp.symbols('t x y z', real=True)
X = [t, x, y, z]
N0, lam = sp.Rational(13, 10), sp.Rational(1, 5)
q = [sp.Rational(7, 10), sp.Rational(-3, 10), sp.Rational(1, 2)]
h = q[0]*x + q[1]*y + q[2]*z
e = [1, 0, 0]; xs = [x, y, z]
H = [[(q[i]*e[j] + e[i]*q[j])/(2*N0) + lam*(1 if i == j else 0) for j in range(3)] for i in range(3)]
N = N0 + sp.Rational(1, 2)*sum(H[i][j]*xs[i]*xs[j] for i in range(3) for j in range(3))
beta = -t*h
g = sp.zeros(4)
g[0, 0] = -N**2 + beta**2; g[0, 1] = g[1, 0] = beta; g[1, 1] = g[2, 2] = g[3, 3] = 1
gi = g.inv()
Gam = [[[sum(gi[a, d]*(sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d])) for d in range(4))/2 for c in range(4)] for b in range(4)] for a in range(4)]
def Ric(b, c):
    return sum(sp.diff(Gam[a][b][c], X[a]) - sp.diff(Gam[a][b][a], X[c]) + sum(Gam[a][a][d]*Gam[d][b][c] - Gam[a][c][d]*Gam[d][b][a] for d in range(4)) for a in range(4))
at = {t: 0, x: 0, y: 0, z: 0}
R = sp.Matrix(4, 4, lambda b, c: sp.simplify(Ric(b, c).subs(at)))
g0 = g.subs(at); Rs = sp.simplify(sum((g0.inv()[a, b]*R[a, b]) for a in range(4) for b in range(4)))
G = sp.simplify(R - Rs*g0/2)
# Eulerian frame at the origin (beta=0 there): n = d_t/N, e_i = d_i
Nn = N.subs(at); E = sp.diag(1/Nn, 1, 1, 1)
Gf = sp.simplify(E*G*E)
print('Eulerian-frame Einstein tensor at the origin:'); sp.pprint(Gf)
print('expected spatial part 2*lam/N =', 2*lam/N0)
