# Remarks after Theorem 1, "Edges of the wall": ratio sup_u e^{-8z}(-G(u,u))/|Riem|_E at wall-edge points, with the
# curvature computed directly from the metric with SymPy (Lemma 2 not used).
# Metric in comoving coordinates xi = x - v t (Sec. II):  ds^2 = -N^2 dt^2 + (dxi + v(1-f) dt)^2 + dy^2 + dz^2,
# with f = f(s), s = n.X (locally planar wall), N constant, and physical signs 0 <= f <= 1:
#   outer edge (f = 0):  f = (a/2) s^2,      a > 0  (f'' > 0)
#   inner edge (f = 1):  f = 1 - (a/2) s^2,  a > 0  (f'' < 0)
# plus a small slope f' = eps (|f'| << |f''|) to show continuity. Eulerian frame: e0 = (1/N)(d_t - v(1-f) d_xi).
# Expected: 9/(50 sqrt30) = 0.032863 at both edges for n_x = 0 (tanh 2 zeta = 1/4), independent of v, N, a.
# (An earlier version of this script used the lab-form shift with a static f and swapped the edge labels; corrected
#  following an AI-generated critique, which also supplied an independent check: review23-claude/edge_signs.py.)
import sympy as sp, numpy as np, itertools, math
t,x,y,z=sp.symbols('t x y z',real=True); X=[t,x,y,z]
v,Nc,f0,f1,f2=sp.symbols('v N f0 f1 f2',real=True)
nx,ny,nz=sp.symbols('nx ny nz',real=True)
s=nx*x+ny*y+nz*z
f=f0+f1*s+f2*s**2/2                       # second-order jet suffices for curvature at s=0
beta=v*(1-f)
g=sp.Matrix([[-Nc**2+beta**2,beta,0,0],[beta,1,0,0],[0,0,1,0],[0,0,0,1]])
gi=g.inv()
Gam=[[[sum(gi[a,d]*(sp.diff(g[d,b],X[c])+sp.diff(g[d,c],X[b])-sp.diff(g[b,c],X[d]))/2 for d in range(4)) for c in range(4)] for b in range(4)] for a in range(4)]
sub0={x:0,y:0,z:0,t:0}
R=[[[[sp.Integer(0)]*4 for _ in range(4)] for _ in range(4)] for _ in range(4)]
for a,b,c,d in itertools.product(range(4),repeat=4):
    if c<d:
        r=sp.diff(Gam[a][b][d],X[c])-sp.diff(Gam[a][b][c],X[d])+sum(Gam[a][c][e]*Gam[e][b][d]-Gam[a][d][e]*Gam[e][b][c] for e in range(4))
        r=sp.sympify(r).subs(sub0); R[a][b][c][d]=r; R[a][b][d][c]=-r
args=(v,Nc,f0,f1,f2,nx,ny,nz)
Rn=sp.lambdify(args,R,'numpy'); gn=sp.lambdify(args,g.subs(sub0),'numpy')
nd=2000; kk=np.arange(nd)+0.5; th=np.arccos(1-2*kk/nd); ph=math.pi*(1+5**0.5)*kk
dirs=np.stack([np.cos(th),np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph)],1)
dirs=np.vstack([dirs,np.eye(3),-np.eye(3)])                 # add the axes (the maximizing e = +-e_x)
def ratio(vv,NN,F0,F1,F2,n):
    Ru=np.array(Rn(vv,NN,F0,F1,F2,*n),dtype=float); G=np.array(gn(vv,NN,F0,F1,F2,*n),dtype=float)
    Rl=np.einsum('ae,ebcd->abcd',G,Ru)
    b0=vv*(1-F0); E=np.eye(4); E[0]=[1/NN,-b0/NN,0,0]
    Rf=np.einsum('abcd,ia,jb,kc,ld->ijkl',Rl,E,E,E,E)
    eta=np.diag([-1,1,1,1.])
    Ric=np.einsum('ij,iajb->ab',eta,Rf); Rs=np.einsum('ab,ab',eta,Ric); Gt=Ric-0.5*Rs*eta
    norm=np.sqrt(np.sum(Rf**2)); best=0
    for zt in np.append(np.arctanh(np.linspace(0,0.25,101)),0.5*math.atanh(0.25)):   # grid plus tanh 2z = 1/4
        U=np.concatenate([np.full((len(dirs),1),math.cosh(zt)),math.sinh(zt)*dirs],1)
        best=max(best,(math.exp(-8*zt)*(-np.einsum('ka,ab,kb->k',U,Gt,U))/norm).max())
    return best
print('exact 9/(50 sqrt30) =',9/(50*math.sqrt(30)))
an=max(math.exp(-8*zz)*math.sinh(2*zz)/(2*math.sqrt(2)) for zz in np.linspace(0,0.3,30001))
print('max_z e^{-8z} sinh2z/(2sqrt2) =',an)
for n in ((0,1,0),(0,0.6,0.8)):
    for vv in (0.3,2,10):
        for NN in (1,50):
            o=ratio(vv,NN,0.0, 1e-6, 1.0,n)   # outer edge: f=0, f''>0, f' small >0 (f rises inward)
            i=ratio(vv,NN,1.0, 1e-6,-1.0,n)   # inner edge: f=1, f''<0
            print('n=%s v=%g N=%g  outer %.5f  inner %.5f'%(n,vv,NN,o,i))
# n_x != 0: no longer the trivial edge value (shown for information only)
nn=np.array([0.905,0.302,0.302]); nn/=np.linalg.norm(nn)
for vv in (2,10):
    print('n=(0.905,0.302,0.302) v=%g  outer %.5f  inner %.5f (n_x != 0, for information)'%(vv,ratio(vv,1,0.0,1e-6,1.0,nn),ratio(vv,1,1.0,1e-6,-1.0,nn)))
