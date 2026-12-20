import sympy as sp, pickle, numpy as np
R,G=pickle.load(open('curvature/RG.pkl','rb'))
names=['N0','f0','v','p_x','p_y','p_z','h_xx','h_xy','h_xz','h_yy','h_yz','h_zz','q_x','q_y','q_z','m_xx','m_xy','m_xz','m_yy','m_yz','m_zz']
sy=[sp.Symbol(n,positive=True) if n in('N0','f0') else sp.Symbol(n,real=True) for n in names]
Rl=sp.lambdify(sy,sp.Array(R).tolist(),'numpy'); Gl=sp.lambdify(sy,G.tolist(),'numpy')
rng=np.random.default_rng(2); err=0; worst1=1e9
def mG(Gm,e,z):
    u=np.zeros(4); u[0]=np.cosh(z); u[1:]=np.sinh(z)*np.array(e,float); return -u@Gm@u
for it in range(50000):
    r=np.exp(rng.uniform(-3,3)); v=np.exp(rng.uniform(-3,3)); F=rng.uniform(0,1)
    fp=-np.exp(rng.uniform(-4,3)); fpp=rng.normal()*np.exp(rng.uniform(-4,3))
    N=np.exp(rng.uniform(-3,4)); Np=rng.normal()*np.exp(rng.uniform(-4,3)); Npp=rng.normal()*np.exp(rng.uniform(-4,3))
    vals=dict(N0=N,f0=F,v=v,p_x=0,p_y=fp,p_z=0,h_xx=fp/r,h_xy=0,h_xz=0,h_yy=fpp,h_yz=0,h_zz=fp/r,
              q_x=0,q_y=Np,q_z=0,m_xx=Np/r,m_xy=0,m_xz=0,m_yy=Npp,m_yz=0,m_zz=Np/r)
    Rm=np.array(Rl(*[vals[n] for n in names]),float); Gm=np.array(Gl(*[vals[n] for n in names]),float)
    rho=r**2*np.sqrt((Rm**2).sum()); Gs=r**2*Gm
    sig=r*Np/N; mu=r**2*Npp/N+sig; V=v/N; w=1-F; x=-v*r*fp/N
    xt=x - v*r**2*fpp/N - x*sig  # r d/dr of x
    z=rng.uniform(0,2)
    e1=abs(mG(Gs,(0,1,0),z)-(x**2/4+np.sinh(z)**2*(V*w*x-2*sig)))
    e2=abs(mG(Gs,(0,0,1),z)-(x**2/4+np.sinh(z)**2*(V*w*x+x**2/2-mu)))
    e3=abs(max(mG(Gs,(1,0,0),z),mG(Gs,(-1,0,0),z))-(np.cosh(z)**2*x**2/4+np.sinh(z)**2*(3*x**2/4-mu)+np.cosh(z)*np.sinh(z)*abs(xt)))
    scale=1+abs(sig)+abs(mu)+x**2+V*w*x+abs(xt)
    err=max(err,(e1+e2+e3)/scale/(1+np.sinh(z)**2+np.cosh(z)**2))
    bnd=6*abs(sig)+2*V*w*x+2*abs(mu)+2.5*x**2+2*np.sqrt(2)*x+np.sqrt(2)*abs(xt)
    worst1=min(worst1,bnd/rho)
print('max rel err of boost formulas',err,'  min (bound/rho) =',worst1,'(must be >=1)')
