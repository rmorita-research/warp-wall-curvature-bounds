# independent check of the closed-form phi-averaged f(lambda)=<|sum l_i(1-e_i^2)|> used in cs_cert, by brute 2D quadrature
import numpy as np
exec(open('verify/thmE_r27/cs_cert.py').read().split("print('check")[0])
x,wx=np.polynomial.legendre.leggauss(1500); ph=(np.arange(3000)+0.5)*2*np.pi/3000
X,P=np.meshgrid(x,ph,indexing='ij'); s=np.sqrt(1-X**2)
e1,e2,e3=s*np.cos(P),s*np.sin(P),X   # note: cs_cert uses u=cos(theta) along axis 1? check by symmetry-invariant comparison
def fb(l):
    # f is permutation invariant, so axis convention does not matter
    v=l[0]*(1-e1**2)+l[1]*(1-e2**2)+l[2]*(1-e3**2)
    return np.sum(wx[:,None]*np.abs(v))/2/3000
rng=np.random.default_rng(1); err=0
for _ in range(30):
    l=rng.normal(size=3); l/=np.linalg.norm(l); err=max(err,abs(f(l)-fb(l)))
l=np.array([0,1,-1])/np.sqrt(2); print('max |closed-form - brute| on 30 random:',err,' at (0,1,-1):',f(l),fb(l))
