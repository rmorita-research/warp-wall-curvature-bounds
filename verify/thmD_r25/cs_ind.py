# C_s = sup ||A||_F / <|trA - e.Ae|>  : Gauss-Legendre x uniform-phi quadrature, eigenvalue search on the unit sphere of R^3
import numpy as np
x,wx=np.polynomial.legendre.leggauss(400); ph=np.linspace(0,2*np.pi,800,endpoint=False)
X,P=np.meshgrid(x,ph,indexing='ij'); Wt=np.repeat(wx[:,None]/2,len(ph),1)/len(ph)
s=np.sqrt(1-X**2); E2=np.stack([(s*np.cos(P))**2,(s*np.sin(P))**2,X**2],-1)
def ratio(l):
    se=l.sum()-E2@l; return np.linalg.norm(l)/np.sum(Wt*np.abs(se))
# scan the sphere of eigenvalue triples
th=np.linspace(0,np.pi,181); phs=np.linspace(0,2*np.pi,361); best=(0,None)
for a in th[::3]:
    for b in phs[::3]:
        l=np.array([np.sin(a)*np.cos(b),np.sin(a)*np.sin(b),np.cos(a)]); r=ratio(l)
        if r>best[0]: best=(r,l)
print('grid max',best[0],np.round(best[1],3)); print('(0,1,-1):',ratio(np.array([0,1,-1.])),' 3pi sqrt2/4=',3*np.pi*np.sqrt(2)/4)
