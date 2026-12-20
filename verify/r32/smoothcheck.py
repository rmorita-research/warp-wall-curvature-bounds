"""Corollary 3 (thickness of smooth walls): random wall jets satisfying the hypotheses
(|grad N| <= a N/W, |Hess N|_F <= b N/W^2, v/N <= Vbar, profile phi' = 2 cos^2(pi tau), W k~ <= 0.01)
never exceed |Riem|_E W^2 <= C~.  Paper: largest ratio 0.47."""
import sys; sys.path.insert(0, 'verify/r32')
import numpy as np
from riem import riem, rho
rng = np.random.default_rng(3); worst = 0.0; W = 1.0; a = b = 1.0; wk = 0.01
H = 2*np.pi + 2*np.sqrt(2)*wk
for t in range(200000):
    Vb = rng.uniform(0.1, 5); V = rng.uniform(0, Vb); w = rng.uniform(0, 1)
    tau = rng.uniform(-.5, .5); php = 2*np.cos(np.pi*tau)**2; phpp = -2*np.pi*np.sin(2*np.pi*tau)
    n = rng.normal(size=3); n /= np.linalg.norm(n); k = rng.uniform(-wk, wk, 2)
    t1 = np.cross(n, rng.normal(size=3)); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
    Hs = -(k[0]*np.outer(t1, t1) + k[1]*np.outer(t2, t2))          # Hess s on the wall
    p = php*n; h = phpp*np.outer(n, n) + php*Hs                     # grad f, Hess f (W = 1)
    q = rng.normal(size=3); q *= a*rng.uniform(0, 1)/np.linalg.norm(q)          # grad N / N
    M = rng.normal(size=(3, 3)); M = M + M.T; M *= b*rng.uniform(0, 1)/np.linalg.norm(M)  # Hess N / N
    C = 2*b + Vb*(np.sqrt(2)*H + 8*np.sqrt(2)*a) + Vb*Vb*(2*H + 8 + 4*np.sqrt(2)*a)
    worst = max(worst, rho(riem(V, w, p, h, q, M))/C)
print('max ratio |Riem|_E W^2 / C~ = %.4f (must be <= 1; paper 0.47)' % worst)
for Vb in (1, 2):
    C = 2*b + Vb*(np.sqrt(2)*H + 8*np.sqrt(2)*a) + Vb*Vb*(2*H + 8 + 4*np.sqrt(2)*a)
    print('Vbar=%g: sqrt(C~)=%.4f, W <= %.4g l_P with l_min <= 15000.9 l_P' % (Vb, np.sqrt(C), np.sqrt(C)*15000.9))
