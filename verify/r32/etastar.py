# sup over algebraic curvature tensors and zeta>=0 of e^{-8 zeta}(-G(u,u))/|Riem|_E  (= sqrt(3)/2, at zeta=0)
import numpy as np
eta=np.diag([-1.,1,1,1])
def einstein(R):
    Ric=np.einsum('cadb,cd->ab',R,eta); Rs=np.einsum('ab,ab->',Ric,eta); return Ric-0.5*Rs*eta
def KN(h,k):
    return (np.einsum('ac,bd->abcd',h,k)+np.einsum('bd,ac->abcd',h,k)-np.einsum('ad,bc->abcd',h,k)-np.einsum('bc,ad->abcd',h,k))
rng=np.random.default_rng(0); V=[]
for _ in range(200):
    a=rng.normal(size=(4,4)); a=a+a.T; b=rng.normal(size=(4,4)); b=b+b.T; V.append(KN(a,b).ravel())
U,S,_=np.linalg.svd(np.array(V).T,full_matrices=False); basis=U[:,S>1e-8*S[0]]; print('dim',basis.shape[1])
best=0;zb=0
for z in np.linspace(0,1.5,1501):
    u=np.r_[np.cosh(z),np.sinh(z),0,0]
    lin=np.array([-(einstein(basis[:,i].reshape(4,4,4,4))@u)@u for i in range(basis.shape[1])])
    val=np.exp(-8*z)*np.linalg.norm(lin)
    if val>best: best,zb=val,z
print('eta*',best,'at zeta',zb,' sqrt3/2=',np.sqrt(3)/2)
