# Computer-assisted certificate: min over unit symmetric A of <|trA - e.A.e|>_{S^2} >= m*, so C_s = 1/m*.
# f(lambda) is sqrt(2)-Lipschitz on the eigenvalue sphere; reduce by symmetry (permutations, global sign).
import numpy as np
xg,wg=np.polynomial.legendre.leggauss(4000)      # u=cos(theta) in [-1,1]
s2=1-xg**2
def f(l):
    l1,l2,l3=l
    A=l1*s2+(l2+l3)-(l2+l3)*s2/2; B=-(l2-l3)*s2/2
    aB=np.abs(B); aA=np.abs(A)
    with np.errstate(divide='ignore',invalid='ignore'):
        r=np.where(aA>=aB,aA,(2/np.pi)*(A*np.arcsin(np.clip(A/np.where(aB>0,aB,1),-1,1))+np.sqrt(np.maximum(B*B-A*A,0))))
    return np.sum(wg*r)/2
print('check at (0,1,-1)/sqrt2:',f(np.array([0,1,-1])/np.sqrt(2)),4/(3*np.pi)/np.sqrt(2))
# grid on sphere: fundamental domain l1>=l2>=l3 (perm) ; sign: f(-l)=f(l). Use full fine grid in angles restricted.
h=0.004; best=9; cnt=0
th=np.arange(0,np.pi+h,h)
for t in th:
    n=max(1,int(np.ceil(2*np.pi*np.sin(t)/h)))
    for p in np.linspace(0,2*np.pi,n,endpoint=False):
        l=np.array([np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)])
        if not (l[0]>=l[1]>=l[2]) or l.sum()<0: continue
        cnt+=1; v=f(l)
        if v<best: best=v;bl=l
# covering radius of this grid <= h (angular step h in theta, <=h arc in phi) -> chord <= h*sqrt(2)/... use h
mstar=best-np.sqrt(2)*h
print('points',cnt,'grid min',best,'at',bl,'certified min >=',mstar,'=> C_s <=',1/mstar, 'vs 3pi sqrt2/4=',3*np.pi*np.sqrt(2)/4)
