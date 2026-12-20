import numpy as np, sys
sys.argv=['x','3','general']
exec(open('verify/thmD_r25/ptest_ind.py').read().split('rng=np.random')[0])
Z=np.zeros(3); Z3=np.zeros((3,3)); rng=np.random.default_rng(4); a=b=0
for _ in range(5000):
    p=rng.normal(size=3)*np.exp(rng.normal()); h=rng.normal(size=(3,3)); h=h+h.T; d=rng.normal(size=(3,3)); d=(d+d.T)*np.exp(rng.normal())
    F=rng.uniform(); w=1-F
    R1,G1=ev(1.,F,1.,p,h,Z,Z3); R2,G2=ev(1.,F,1.,p,h+d,Z,Z3)
    a=max(a,abs(np.linalg.norm(R2[~mag])-np.linalg.norm(R1[~mag]))/(w*np.linalg.norm(d)))
    e=rng.normal(size=3); e/=np.linalg.norm(e)
    b=max(b,abs(e@(G2-G1)[1:,1:]@e)/(w*np.linalg.norm(d)))
print('x_f Lipschitz/w',a,'(claim 2)  g_ee Lipschitz/w',b,'(claim 1)')
