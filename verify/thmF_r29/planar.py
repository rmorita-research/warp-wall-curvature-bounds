import numpy as np, sys
sys.argv=['x','3','general']
exec(open('verify/thmD_r25/ptest_ind.py').read().split('rng=np.random')[0])
rng=np.random.default_rng(3); r=[]
for _ in range(200):
    p=np.array([rng.normal(),0,0]); h=np.diag([rng.normal(),0,0]); q=np.array([rng.normal(),0,0]); M=np.diag([rng.normal(),0,0])
    N=np.exp(rng.normal()); F=rng.uniform(); v=np.exp(rng.normal()); w=1-F
    Rm,Gm=ev(N,F,v,p,h,q,M); rho=np.linalg.norm(Rm)
    dPhi=v**2*(-p[0]**2+w*h[0,0])/N - v**2*w*p[0]*q[0]/N**2 + M[0,0]
    r.append(rho/abs(dPhi/N)); 
    Gs=Gm.copy()
    assert abs(Gm[2,2]-dPhi/N)<1e-9*(1+abs(dPhi)) and abs(Gm[3,3]-dPhi/N)<1e-9*(1+abs(dPhi))
    other=np.abs(Gm).sum()-abs(Gm[2,2])-abs(Gm[3,3])
    assert other<1e-9*(1+abs(dPhi)), other
print('rho/|Phi_x/N| min,max',min(r),max(r))
