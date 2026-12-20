import numpy as np, sys
SEED=int(sys.argv[1]) if len(sys.argv)>1 else 0
from scipy.optimize import minimize
sys.argv=['x','3','general']
exec(open('verify/thmD_r25/ptest_ind.py').read().split('rng=np.random')[0])
def unpack(x):
    th,ph=x[0],x[1]; n=np.array([np.cos(th),np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph)])
    Pp=np.eye(3)-np.outer(n,n); S=np.zeros((3,3)); S[np.triu_indices(3)]=x[2:8]; S=S+S.T; Hs=Pp@S@Pp
    d1=abs(x[8]); d2=x[9]; F=1/(1+np.exp(-x[10])); N=np.exp(x[11]); v=np.exp(x[12])
    q=x[13:16]; M=np.zeros((3,3)); M[np.triu_indices(3)]=x[16:22]; M=M+M.T
    return n,Hs,d1,d2,F,N,v,q,M
def ratio(x):
    n,Hs,d1,d2,F,N,v,q,M=unpack(x); W=1
    p=-d1/W*n; h=d2/W**2*np.outer(n,n)+d1/W*Hs
    Rm,Gm=ev(N,F,v,p,h,q,M); rho=np.linalg.norm(Rm)
    Exx=Rm[0,1,0,1]; Gp=Gm[2:,2:]; lam=np.sqrt(((Gp[0,0]-Gp[1,1])/2)**2+Gp[0,1]**2)
    sx=M[1,1]+M[2,2]; pp=p[1]**2+p[2]**2; cross=abs(p[1]*q[2]-p[2]*q[1])
    Hp=Hs[1:,1:]; trH=np.trace(Hp); tfH=np.linalg.norm(Hp-trH/2*np.eye(2))
    rhs=(2*N*abs(Exx)+2*np.sqrt(2)*N*(abs(Gm[1,2])+abs(Gm[1,3]))+2*np.sqrt(2)*N*lam+np.sqrt(2)*abs(sx)
         +1.914*v**2*pp/N+4*N*np.abs(Gm[0,1:]).sum()+(2+np.sqrt(2))*v*cross/N+np.sqrt(2)*v*d1/W*(tfH+abs(trH)/np.sqrt(2)))
    return N*rho/rhs if rhs>0 else 0
rng=np.random.default_rng(SEED)
starts=[]
for _ in range(3000):
    x=rng.normal(size=22)*rng.choice([0.1,1,3],size=22)
    starts.append((ratio(x),x))
starts.sort(key=lambda a:-a[0]); best=0
for r0,x in starts[:40]:
    res=minimize(lambda y:-ratio(y),x,method='Nelder-Mead',options={'maxiter':6000,'xatol':1e-9,'fatol':1e-12})
    best=max(best,-res.fun)
    if -res.fun>0.9999: print(repr(-res.fun),[np.round(a,4) for a in unpack(res.x)])
print('random best',starts[0][0],'optimized best',repr(best))
