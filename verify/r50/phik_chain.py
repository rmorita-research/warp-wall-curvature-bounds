# Review 32 (S8): the explicit lower bounds eta_D (Theorem S1, N >= 1 on the wall) and eta_E (Theorem S2, c_nu = 1)
# for the monotone C^2 profiles phi_k'(tau) = 2cos^2(pi tau)[1 + sin(2 pi k tau)/2] (k = 0: cosine-squared),
# spherical shell W/R = 0.01, N = 1, v = 2, C_s = 3.339. Uses the chains of verify/thmD_r25/chain_ind.py and
# verify/thmE_r27/thmE_ind.py unchanged, with phi replaced and a composite Gauss-Legendre rule in tau
# (max(8, 6k) panels of 8 nodes) so that the oscillation is resolved. Run from the code-release root:
#   python verify/r50/phik_chain.py 0 5 10 20 50
# X_f is the wall integral int x_f of Sec. S3 of the Supplemental Material (contains phi_k"), not the X of Theorem 1.
import sys, os, numpy as np
ks = [int(a) for a in sys.argv[1:]] or [0, 5, 10, 20]
os.environ['CS'] = '3.339'
PANELS = [8]
def TQ(nt):
    n = PANELS[0]; x, w = np.polynomial.legendre.leggauss(8); e = np.linspace(-0.5, 0.5, n + 1)
    a, b = e[:-1, None], e[1:, None]
    return ((a + b)/2 + (b - a)/2*x).ravel(), ((b - a)/2*w).ravel()
QOLD = "tg,tw=np.polynomial.legendre.leggauss(nt); tg/=2; tw/=2"
def phik(t, k):
    s = 2*np.pi*k
    d1 = 2*np.cos(np.pi*t)**2*(1 + 0.5*np.sin(s*t))
    d2 = -2*np.pi*np.sin(2*np.pi*t)*(1 + 0.5*np.sin(s*t)) + 2*np.cos(np.pi*t)**2*0.5*s*np.cos(s*t)
    # primitive of d1 with phi(-1/2) = 0: int 2cos^2(pi u) = u + sin(2 pi u)/(2 pi); int cos^2(pi u) sin(s u) in closed form
    def I(u):
        if k == 0: return 0.0
        # int_{-1/2}^{u} cos^2(pi x) sin(s x) dx = int (1+cos 2pi x)/2 sin(s x)
        def prim(x):
            p = -np.cos(s*x)/(2*s)
            q = 0.25*(-np.cos((s + 2*np.pi)*x)/(s + 2*np.pi) - (np.cos((s - 2*np.pi)*x)/(s - 2*np.pi) if s != 2*np.pi else 0*x))
            return p + q
        return prim(u) - prim(-0.5)
    f = t + np.sin(2*np.pi*t)/(2*np.pi) + 0.5 + I(t)   # 2*0.5*int cos^2 sin = I
    return f, d1, d2
srcD = open('verify/thmD_r25/chain_ind.py').read().split("if __name__=='__main__':")[0].replace(QOLD, "tg,tw=TQ(nt)")
srcE = open('verify/thmE_r27/thmE_ind.py').read().split("for W in [0.3,0.01]:")[0].replace(QOLD, "tg,tw=TQ(nt)")
srcE = srcE.replace("exec(open('verify/thmD_r25/chain_ind.py').read().split(\"def local\")[0])",
                    "exec(open('verify/thmD_r25/chain_ind.py').read().split(\"def local\")[0].replace(QOLD,'tg,tw=TQ(nt)'))")
for k in ks:
    PANELS[0] = max(8, 6*k)
    nD = dict(TQ=TQ, QOLD=QOLD); exec(srcD, nD); nD['phi'] = lambda t, k=k: phik(t, k)
    # sphere() looks phi up in its own globals
    w = nD['sphere'](0.01); hD = nD['Hstar'](2.0, 1.0, w)[0]
    sys.argv = ['x', '1', '3.339']
    nE = dict(TQ=TQ, QOLD=QOLD); exec(srcE, nE); nE['phi'] = lambda t, k=k: phik(t, k)
    o = nE['sphereE'](0.01); hE = nE['HE'](2.0, 0.01, o)
    f1 = phik(np.array([0.5]), k)[0][0]
    print('k=%4d  phi(1/2)=%.12f  X_f=%.4e  eta_D=%.4e  eta_E=%.4e' % (k, f1, w['X'], hD, hE), flush=True)
