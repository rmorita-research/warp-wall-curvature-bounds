import sympy as sp, pickle, numpy as np
R,G=pickle.load(open('curvature/RG.pkl','rb'))
names=['N0','f0','v','p_x','p_y','p_z','h_xx','h_xy','h_xz','h_yy','h_yz','h_zz','q_x','q_y','q_z','m_xx','m_xy','m_xz','m_yy','m_yz','m_zz']
sy=[sp.Symbol(n,positive=True) if n in('N0','f0') else sp.Symbol(n,real=True) for n in names]
Rl=sp.lambdify(sy,sp.Array(R).tolist(),'numpy')
rng=np.random.default_rng(3); err=0
for _ in range(2000):
    r=np.exp(rng.uniform(-2,2)); v=np.exp(rng.uniform(-2,2)); F=rng.uniform(0,1); fp=-np.exp(rng.uniform(-3,2)); fpp=rng.normal()
    N=np.exp(rng.uniform(-2,2)); Np=rng.normal(); Npp=rng.normal()
    vals=dict(N0=N,f0=F,v=v,p_x=0,p_y=fp,p_z=0,h_xx=fp/r,h_xy=0,h_xz=0,h_yy=fpp,h_yz=0,h_zz=fp/r,q_x=0,q_y=Np,q_z=0,m_xx=Np/r,m_xy=0,m_xz=0,m_yy=Npp,m_yz=0,m_zz=Np/r)
    Rm=r**2*np.array(Rl(*[vals[k] for k in names]),float)
    sig=r*Np/N; mu=r*r*Npp/N+sig; V=v/N; w=1-F; x=-v*r*fp/N; xt=x-v*r*r*fpp/N-x*sig
    pred={ (0,1,0,1): sig - V*w*x + x*x/4, (0,2,0,2): mu-sig-0.75*x*x, (0,3,0,3): sig, (1,2,1,2): -x*x/4,
           (0,2,1,2): (xt-x)/2, (0,3,1,3): x/2 }
    for k,p in pred.items(): err=max(err,abs(abs(Rm[k])-abs(p))/(1+abs(p)))
print('max err',err)
