import numpy as np, itertools
import sys; sys.path.insert(0,'verify/r32')
from riem import riem, rho
Z3=np.zeros(3); Z33=np.zeros((3,3))
# orthonormal basis of Sym3 (Frobenius)
B=[]
for i in range(3):
    E=np.zeros((3,3)); E[i,i]=1; B.append(E)
for i,j in [(0,1),(0,2),(1,2)]:
    E=np.zeros((3,3)); E[i,j]=E[j,i]=1/np.sqrt(2); B.append(E)
def opnorm(fun):
    A=np.array([fun(E).ravel() for E in B]).T; return np.linalg.svd(A,compute_uv=False)[0]
L1=opnorm(lambda M: riem(0,0,Z3,Z33,Z3,M))
L2=opnorm(lambda h: riem(1,0,Z3,h,Z3,Z33))            # V^1 h part (w=0)
L3=opnorm(lambda h: riem(1,1,Z3,h,Z3,Z33)-riem(1,0,Z3,h,Z3,Z33))  # V^2 w h part with V=1
# quadratic piece L4(p,p): V=1,w=0,q=0 minus V-linear parts (none without h,q)
e=np.eye(3)
def T4(i,j):  # symmetric bilinear form tensor
    P=lambda p: riem(1,0,p,Z33,Z3,Z33)
    return (P(e[i]+e[j])-P(e[i]-e[j]))/4
T4F=np.sqrt(sum((T4(i,j)**2).sum() for i in range(3) for j in range(3)))
def T5(i,j): return riem(1,0,e[i],Z33,e[j],Z33)-riem(1,0,e[i],Z33,Z3,Z33)-riem(1,0,Z3,Z33,e[j],Z33)
# V-scaling: L5 is V^1 (magnetic); with V=1 the w=0 cross terms are only magnetic? check electric cross has w factor
T5F=np.sqrt(sum((T5(i,j)**2).sum() for i in range(3) for j in range(3)))
def T6(i,j):
    g=lambda w: riem(1,w,e[i],Z33,e[j],Z33)-riem(1,w,e[i],Z33,Z3,Z33)-riem(1,w,Z3,Z33,e[j],Z33)
    return g(1)-g(0)
T6F=np.sqrt(sum((T6(i,j)**2).sum() for i in range(3) for j in range(3)))
# numerical sups on spheres for comparison
rng=np.random.default_rng(0); U=rng.normal(size=(200000,3)); U/=np.linalg.norm(U,axis=1)[:,None]
s4=max(rho(riem(1,0,u,Z33,Z3,Z33)) for u in U[:20000])
def sup_bil(T):
    best=0
    for k in range(20000):
        p,q=U[k],U[-k-1]; R=sum(T(i,j)*p[i]*q[j] for i in range(3) for j in range(3)); best=max(best,rho(R))
    return best
print('L1 %.4f L2 %.4f L3 %.4f | L4 Frob %.4f sup~%.4f | L5 Frob %.4f sup~%.4f | L6 Frob %.4f sup~%.4f'%(L1,L2,L3,T4F,s4,T5F,sup_bil(T5),T6F,sup_bil(T6)))
