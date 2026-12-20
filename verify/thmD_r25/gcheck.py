import numpy as np, sys
sys.argv=['x','3','general']
exec(open('verify/thmD_r25/ptest_ind.py').read().split('rng=np.random')[0])
rng=np.random.default_rng(11); e1=e2=0
Z=np.zeros(3); Z3=np.zeros((3,3))
for t in range(3000):
    p=rng.normal(size=3); h=rng.normal(size=(3,3)); h=h+h.T; q=rng.normal(size=3); M=rng.normal(size=(3,3)); M=M+M.T
    N=np.exp(rng.normal()); F=rng.uniform(); w=1-F; v=np.exp(rng.normal())
    _,Gm=ev(N,F,v,p,h,q,M); _,G0=ev(1.,F,1.,p,h,Z,Z3)
    V=v/N; e1=max(e1,abs(Gm[0,0]+V**2*(p[1]**2+p[2]**2)/4)/(1+abs(Gm[0,0])))
    e=rng.normal(size=3); e/=np.linalg.norm(e)
    se=np.trace(M)-e@M@e
    Mp=np.array([[0,p[1]/2,p[2]/2],[p[1]/2,-p[0],0],[p[2]/2,0,-p[0]]])
    lhs=N**2*(e@Gm[1:,1:]@e)-N*se
    rhs=v**2*(e@G0[1:,1:]@e)+v**2*w*(q[0]/N)*(e@Mp@e)
    e2=max(e2,abs(lhs-rhs)/(1+abs(lhs)))
print('Gnn err',e1,' Gee decomposition err',e2)
