import sympy as sp, pickle, numpy as np, itertools
R,G=pickle.load(open('curvature/RG.pkl','rb'))
S=lambda n: sp.Symbol(n,real=True)
names=['N0','f0','v','p_x','p_y','p_z','h_xx','h_xy','h_xz','h_yy','h_yz','h_zz','q_x','q_y','q_z','m_xx','m_xy','m_xz','m_yy','m_yz','m_zz']
sy=[sp.Symbol(n,positive=True) if n in('N0','f0') else S(n) for n in names]
Rl=sp.lambdify(sy,sp.Array(R).tolist(),'numpy'); Gl=sp.lambdify(sy,G.tolist(),'numpy')
rng=np.random.default_rng(1)
def eta_obs(Gm,e,delta):
    u=np.zeros(4); u[0]=1; u[1:]=delta*np.asarray(e); u/=np.sqrt(1-delta**2)
    return -u@Gm@u
worst=1e9
for trial in range(200000):
    v=np.exp(rng.uniform(0,np.log(20))); t=np.exp(rng.uniform(np.log(1e-3),0)); w=rng.uniform(0,1)
    sc=np.exp(rng.uniform(-6,4,5))*rng.choice([-1,1],5)*(rng.random(5)<0.9)
    A,B,C,P,_=sc
    E=w*A-P; Sx=-A/t
    hxx=(Sx+P**2)/w if w>1e-12 else 0.0
    vals=dict(N0=1.0,f0=1-w,v=v,p_x=P,p_y=1.0,p_z=0.0,h_xx=hxx,h_xy=A,h_xz=B,h_yy=-t*E,h_yz=-t*w*B,h_zz=C,
              q_x=0,q_y=0,q_z=0,m_xx=0,m_xy=0,m_xz=0,m_yy=0,m_yz=0,m_zz=0)
    args=[vals[n] for n in names]
    Rm=np.array(Rl(*args),float); Gm=np.array(Gl(*args),float)
    eta_=np.array([[-1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
    Gu=Gm  # frame components with lower indices
    Rn=np.sqrt((Rm**2).sum())
    d0=t/(2*v); D=w*A-2*P
    obs=[]
    for e,d in [((0,1,0),d0),((0,0,1),d0/2),((1,0,0),0.5),((1/np.sqrt(2),np.sign(D) or 1,0),d0)]:
        e=np.array(e,float); e/=np.linalg.norm(e)
        obs.append(max(eta_obs(Gu,e,d),eta_obs(Gu,-e,d)))
    ratio=max(obs)/Rn/(t**2/v**2)
    worst=min(worst,ratio)
print('min max_obs(-G)/(|Riem| t^2/v^2) =',worst,' claimed >=',1/(128*np.sqrt(8)))
