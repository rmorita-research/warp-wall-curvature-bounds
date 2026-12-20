# Localized Theorem A + wall-thickness corollary: at ANY point with f''=0, f'<0, 0<=F<=1 (no global/monotone assumption)
import sympy as sp, pickle, numpy as np
R,G=pickle.load(open('curvature/RG.pkl','rb'))
names=['N0','f0','v','p_x','p_y','p_z','h_xx','h_xy','h_xz','h_yy','h_yz','h_zz','q_x','q_y','q_z','m_xx','m_xy','m_xz','m_yy','m_yz','m_zz']
sy=[sp.Symbol(n,positive=True) if n in('N0','f0') else sp.Symbol(n,real=True) for n in names]
Rl=sp.lambdify(sy,sp.Array(R).tolist(),'numpy'); Gl=sp.lambdify(sy,G.tolist(),'numpy')
rng=np.random.default_rng(5); z=0.25; worst=9; worstW=0
c0=min(1/(4*np.sqrt(3)),z/(2*np.sqrt(2)),np.sinh(z)**2/(4*np.sqrt(2)))
for _ in range(100000):
    v=np.exp(rng.uniform(-4,4)); F=rng.uniform(0,1); s=np.exp(rng.uniform(-4,4)); r=np.exp(rng.uniform(-4,4))
    vals=dict(N0=1.,f0=F,v=v,p_x=0,p_y=-s,p_z=0,h_xx=-s/r,h_xy=0,h_xz=0,h_yy=0,h_yz=0,h_zz=-s/r,q_x=0,q_y=0,q_z=0,m_xx=0,m_xy=0,m_xz=0,m_yy=0,m_yz=0,m_zz=0)
    a=[vals[k] for k in names]; Rm=np.array(Rl(*a),float); Gm=np.array(Gl(*a),float); Rn=np.sqrt((Rm**2).sum())
    best=0
    for e in ([1,0,0],[-1,0,0],[0,0,1]):
        u=np.r_[np.cosh(z),np.sinh(z)*np.array(e)]; best=max(best,-u@Gm@u)
    worst=min(worst,best/Rn/c0)
    if r*s>=1: worstW=max(worstW,Rn/(s**2*(4.56*v**2+1.41*v)))
print('min (best of 2 obs)/(c0|Riem|) =',worst,'(>=1 required)')
print('max |Riem|/(s^2(4.56v^2+1.41v)) when r>=1/s =',worstW,'(<=1 required)')
