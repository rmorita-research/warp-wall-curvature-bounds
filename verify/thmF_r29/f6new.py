import numpy as np, sys
sys.argv=['x','3','general']
exec(open('verify/thmD_r25/ptest_ind.py').read().split('rng=np.random')[0])
rng=np.random.default_rng(9); worst=0; wd=0
for t in range(40000):
    n=rng.normal(size=3); n/=np.linalg.norm(n)
    if rng.random()<0.3: n=np.array([1,0,0])+0.05*rng.normal(size=3); n/=np.linalg.norm(n)
    W=10**rng.uniform(-3,0); Pp=np.eye(3)-np.outer(n,n); S=rng.normal(size=(3,3)); S=(S+S.T)/2*10**rng.uniform(-2,1); Hs=Pp@S@Pp
    d1=rng.uniform(-2,2); d2=rng.normal()*rng.choice([0.1,1,10])
    p=-d1/W*n; h=d2/W**2*np.outer(n,n)+d1/W*Hs
    F=rng.uniform(0,1); N=10**rng.uniform(-3,3); v=10**rng.uniform(-1,2)
    q=rng.normal(size=3)*10**rng.uniform(-3,3)*N/W
    M=rng.normal(size=(3,3)); M=(M+M.T)*10**rng.uniform(-3,3)*N/W**2*rng.choice([0,1])
    Rm,Gm=ev(N,F,v,p,h,q,M); rho=np.linalg.norm(Rm)
    E=Rm[0,1:,0,1:]; B=Rm[0,1:,1:,1:]; Sp=Rm[1:,1:,1:,1:]
    rho2=2*np.sqrt((E**2).sum()+2*(B**2).sum()/2+ (Sp**2).sum()/4)  # B full antisym counts each jk twice
    wd=max(wd,abs(rho2-rho)/rho)
    Exx=Rm[0,1,0,1]; Gp=Gm[2:,2:]; lam=np.sqrt(((Gp[0,0]-Gp[1,1])/2)**2+Gp[0,1]**2)
    sx=M[1,1]+M[2,2]; pp=p[1]**2+p[2]**2; cross=abs(p[1]*q[2]-p[2]*q[1])
    Hp=Hs[1:,1:]; trH=np.trace(Hp); tfH=np.linalg.norm(Hp-trH/2*np.eye(2))
    rhs=(2*N*abs(Exx)+2*np.sqrt(2)*N*(abs(Gm[1,2])+abs(Gm[1,3]))+2*np.sqrt(2)*N*lam+np.sqrt(2)*abs(sx)
         +(np.sqrt(2)+0.5)*v**2*pp/N+2*np.sqrt(2)*N*np.abs(Gm[0,1:]).sum()+2*np.sqrt(2)*v*cross/N+np.sqrt(2)*v*abs(d1)/W*(tfH+abs(trH)/np.sqrt(2)))
    worst=max(worst,N*rho/rhs)
print('rho decomposition rel err',wd,' new F6 max ratio',worst)
