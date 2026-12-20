# compare with independent curvature (paper/verify RG.pkl via lam.py machinery)
import sys; sys.path.insert(0,'numerics'); sys.path.insert(0,'verify/r32')
import numpy as np, sympy as sp, pickle
from riem import riem, rho
Rs,Gs=pickle.load(open('curvature/RG.pkl','rb'))
names=['N0','f0','v','p_x','p_y','p_z','h_xx','h_xy','h_xz','h_yy','h_yz','h_zz','q_x','q_y','q_z','m_xx','m_xy','m_xz','m_yy','m_yz','m_zz']
sy=[sp.Symbol(n,positive=True) if n in('N0','f0') else sp.Symbol(n,real=True) for n in names]
Rl=sp.lambdify(sy,sp.Array(Rs).tolist(),'numpy')
rng=np.random.default_rng(1); err=0
for t in range(200):
    N0=rng.uniform(0.2,3); f0=rng.uniform(0,1); v=rng.uniform(0.1,3)
    p=rng.normal(size=3); hv=rng.normal(size=6); qv=rng.normal(size=3); mv=rng.normal(size=6)
    H=np.array([[hv[0],hv[1],hv[2]],[hv[1],hv[3],hv[4]],[hv[2],hv[4],hv[5]]])
    Mm=np.array([[mv[0],mv[1],mv[2]],[mv[1],mv[3],mv[4]],[mv[2],mv[4],mv[5]]])
    R1=np.array(Rl(N0,f0,v,*p,*hv,*qv,*mv),dtype=float)
    R2=riem(v/N0,1-f0,p,H,qv/N0,Mm/N0)
    err=max(err,abs(rho(R1)-rho(R2))/rho(R1))
print('max rel err in rho',err)
