# Independent checks for Theorem F with my own SymPy curvature (RG.pkl):
# (a) N(G_yy+G_zz)/2 = d_x Phi + (N_yy+N_zz)/2 ; (b) N E_xx = d_x Phi + v^2|grad_perp f|^2/(4N) ; (c) N G_xx = s_x - (3/4) v^2 P_perp^2/N
# (d) pointwise F6 inequality ; (e) planar: sup_obs e^{-8z}(-G)/rho = 1/(2K) or 0
import numpy as np, sys
sys.argv=['x','3','general']
exec(open('verify/thmD_r25/ptest_ind.py').read().split('rng=np.random')[0])
rng=np.random.default_rng(5); ea=eb=ec=0
for _ in range(3000):
    p=rng.normal(size=3); h=rng.normal(size=(3,3)); h=h+h.T; q=rng.normal(size=3); M=rng.normal(size=(3,3)); M=M+M.T
    N=np.exp(rng.normal()); F=rng.uniform(); w=1-F; v=np.exp(rng.normal())
    Rm,Gm=ev(N,F,v,p,h,q,M)
    dPhi=v**2*(-p[0]**2+w*h[0,0])/N - v**2*w*p[0]*q[0]/N**2 + M[0,0]
    sx=M[1,1]+M[2,2]; pp=p[1]**2+p[2]**2
    ea=max(ea,abs(N*(Gm[2,2]+Gm[3,3])/2-(dPhi+sx/2))/(1+abs(dPhi)))
    eb=max(eb,abs(N*Rm[0,1,0,1]-(dPhi+v**2*pp/(4*N)))/(1+abs(dPhi)))
    ec=max(ec,abs(N*Gm[1,1]-(sx-0.75*v**2*pp/N))/(1+abs(sx)))
print('identity errors (a),(b),(c):',ea,eb,ec)
# (d) pointwise F6
worst=0
for t in range(40000):
    n=rng.normal(size=3); n/=np.linalg.norm(n)
    if rng.random()<0.3: n=np.array([1,0,0])+0.05*rng.normal(size=3); n/=np.linalg.norm(n)
    W=10**rng.uniform(-3,0); Pp=np.eye(3)-np.outer(n,n); S=rng.normal(size=(3,3)); S=(S+S.T)/2*10**rng.uniform(-2,1); Hs=Pp@S@Pp
    d1=rng.uniform(0,2); d2=rng.normal()*rng.choice([0.1,1,10])
    p=-d1/W*n; h=d2/W**2*np.outer(n,n)+d1/W*Hs
    F=rng.uniform(0,1); N=10**rng.uniform(-3,3); v=10**rng.uniform(-1,2)
    q=rng.normal(size=3)*10**rng.uniform(-3,3)*N/W
    M=rng.normal(size=(3,3)); M=(M+M.T)*10**rng.uniform(-3,3)*N/W**2*rng.choice([0,1])
    Rm,Gm=ev(N,F,v,p,h,q,M); rho=np.linalg.norm(Rm)
    Exx=Rm[0,1,0,1]; Gp=Gm[2:,2:]; lam=np.sqrt(((Gp[0,0]-Gp[1,1])/2)**2+Gp[0,1]**2)
    sx=M[1,1]+M[2,2]; pp=p[1]**2+p[2]**2; cross=abs(p[1]*q[2]-p[2]*q[1])
    Hp=Hs[1:,1:]; trH=np.trace(Hp); tfH=np.linalg.norm(Hp-trH/2*np.eye(2))
    rhs=(2*N*abs(Exx)+2*np.sqrt(2)*N*(abs(Gm[1,2])+abs(Gm[1,3]))+2*np.sqrt(2)*N*lam+np.sqrt(2)*abs(sx)
         +1.914*v**2*pp/N+4*N*np.abs(Gm[0,1:]).sum()+(2+np.sqrt(2))*v*cross/N+np.sqrt(2)*v*d1/W*(tfH+abs(trH)/np.sqrt(2)))
    worst=max(worst,N*rho/rhs)
print('F6 pointwise max ratio',worst)
# (e) planar
z=np.linspace(1e-4,3,3000); K=1/np.max(np.sinh(z)**2*np.exp(-8*z)); vals=[]
dirs=np.random.default_rng(2).normal(size=(400,3)); dirs/=np.linalg.norm(dirs,axis=1)[:,None]
for _ in range(200):
    p=np.array([rng.normal(),0,0]); h=np.diag([rng.normal(),0,0]); q=np.array([rng.normal(),0,0]); M=np.diag([rng.normal(),0,0])
    N=np.exp(rng.normal()); F=rng.uniform(); v=np.exp(rng.normal())
    Rm,Gm=ev(N,F,v,p,h,q,M); rho=np.linalg.norm(Rm)
    best=0
    for zz in [0.05,0.1,np.arctanh(0.25),0.4,0.6]:
        for e in dirs:
            u=np.r_[np.cosh(zz),np.sinh(zz)*e]; best=max(best,-(u@Gm@u)*np.exp(-8*zz)/rho)
    vals.append(best*K)
print('planar: K*sup eta ranges',min(vals),max(vals),'(claim 0 or 1/2)')
