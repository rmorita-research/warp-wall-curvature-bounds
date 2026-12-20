# Headline numbers of the paper, evaluated from the formulas in the text (eps=0.1, one massless scalar).
import numpy as np
KFE = 459/(112*np.pi**2); EPS = 0.1
z = np.linspace(1e-4, 4, 400001); K8 = 1/np.max(np.sinh(z)**2*np.exp(-8*z))
cF = 18.63
lam = lambda eta, C2=0.: np.sqrt(8*np.pi*KFE/(eta - C2*EPS**2/38))/EPS**2          # Lemma 1 (reduction)
eta = 1/(cF*K8)
print('K8 = %.4f (3125/27 = %.4f)' % (K8, 3125/27))
print('Theorem 1:   eta >= %.4e   l_min <= %.1f l_P   (paper: 4.63e-4, 1.51e4)' % (eta, lam(eta)))
print('Corollary 2 (planar walls): l_min <= %.0f l_P   (paper: 4.92e3)' % lam(1/(2*K8)))
MU = 0.01   # 2cos^2 profile mollified with width mu and rescaled: m1 = 2(1+mu), m2 = 2pi(1+mu)^2
def Ct(V, a=1., b=1., Wk=0.01, m1=2*(1+MU), m2=2*np.pi*(1+MU)**2):
    H = m2 + np.sqrt(2)*m1*Wk
    return 2*b + V*(np.sqrt(2)*H + 4*np.sqrt(2)*m1*a) + V**2*(2*H + 2*m1**2 + 2*np.sqrt(2)*m1*a)
for V, p in [(1, '1.06e5'), (2, '1.84e5')]:
    print('Corollary 3 (smooth walls): V=%d  W <= %.4g l_P with l_min=1.51e4, %.4g with the unrounded l_min   (paper: %s)' % (V, np.sqrt(Ct(V))*1.51e4, np.sqrt(Ct(V))*lam(eta), p))
print('Corollary 3 (smooth walls): large V: W <= %.3f V l_min   (paper: 5.2)' % (np.sqrt(Ct(1e6))/1e6))
es = eta - np.sqrt(3)/2*1e-4
print('Corollary 4 (regular part): eta_S >= %.3e   l_min <= %.4g l_P (C2=0.7)   (paper: 3.77e-4, 2.33e4)' % (es, lam(es, 0.7)))
print('Corollary 4 (regular part): large C2: l_min <= %.3g C2 l_P   (paper: 3.02e4)' % (3/(76*es)*np.sqrt(24*np.pi*KFE/es)))
