# Independent curvature computation at a point (origin), via 2nd-order Taylor data.
import sympy as sp, itertools, pickle
t,x,y,z,v=sp.symbols('t x y z v',real=True)
X=[t,x,y,z]
f0,N0=sp.symbols('f0 N0',positive=True)
px,py,pz=sp.symbols('p_x p_y p_z',real=True)
hs={}
for i,a in enumerate('xyz'):
    for b in 'xyz'[i:]:
        hs[a+b]=hs[b+a]=sp.Symbol('h_'+a+b,real=True)
qx,qy,qz=sp.symbols('q_x q_y q_z',real=True)  # grad N
ms={}
for i,a in enumerate('xyz'):
    for b in 'xyz'[i:]:
        ms[a+b]=ms[b+a]=sp.Symbol('m_'+a+b,real=True)
xi=x-v*t
Y={'x':xi,'y':y,'z':z}
f=f0+px*xi+py*y+pz*z+sp.Rational(1,2)*sum(hs[a+b]*Y[a]*Y[b] for a in 'xyz' for b in 'xyz')
N=N0+qx*xi+qy*y+qz*z+sp.Rational(1,2)*sum(ms[a+b]*Y[a]*Y[b] for a in 'xyz' for b in 'xyz')
beta=v*f
g=sp.zeros(4)
# ds2=-N^2dt^2+(dx-beta dt)^2+dy^2+dz^2
g[0,0]=-N**2+beta**2; g[0,1]=g[1,0]=-beta; g[1,1]=1; g[2,2]=1; g[3,3]=1
ginv=g.inv()
ginv=sp.simplify(ginv)
dg=[[[sp.diff(g[a,b],X[c]) for c in range(4)] for b in range(4)] for a in range(4)]
Gam=[[[sum(ginv[a,d]*(dg[d][b][c]+dg[d][c][b]-dg[b][c][d]) for d in range(4))/2 for c in range(4)] for b in range(4)] for a in range(4)]
at0={t:0,x:0,y:0,z:0}
G0=[[[sp.simplify(Gam[a][b][c].subs(at0)) for c in range(4)] for b in range(4)] for a in range(4)]
dG=[[[[sp.simplify(sp.diff(Gam[a][b][c],X[d]).subs(at0)) for d in range(4)] for c in range(4)] for b in range(4)] for a in range(4)]
# R^a_{bcd} = d_c Gam^a_{db} - d_d Gam^a_{cb} + Gam^a_{ce}Gam^e_{db} - Gam^a_{de}Gam^e_{cb}
R=sp.MutableDenseNDimArray.zeros(4,4,4,4)
for a,b,c,d in itertools.product(range(4),repeat=4):
    R[a,b,c,d]=dG[a][d][b][c]-dG[a][c][b][d]+sum(G0[a][c][e]*G0[e][d][b]-G0[a][d][e]*G0[e][c][b] for e in range(4))
g0=g.subs(at0)
Rl=sp.MutableDenseNDimArray.zeros(4,4,4,4)
for a,b,c,d in itertools.product(range(4),repeat=4):
    Rl[a,b,c,d]=sp.expand(sum(g0[a,e]*R[e,b,c,d] for e in range(4)))
# frame: n=(1/N)(1,beta,0,0), e_i
b0=v*f0
E=[[1/N0,b0/N0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
Rf=sp.MutableDenseNDimArray.zeros(4,4,4,4)
for A,B,C,D in itertools.product(range(4),repeat=4):
    if A<B and C<D and (A,B)<=(C,D):
        val=sum(E[A][a]*E[B][b]*E[C][c]*E[D][d]*Rl[a,b,c,d] for a in range(4) for b in range(4) for c in range(4) for d in range(4) if E[A][a]!=0 and E[B][b]!=0 and E[C][c]!=0 and E[D][d]!=0)
        Rf[A,B,C,D]=sp.simplify(val)
pickle.dump(Rf,open('curvature/Rf.pkl','wb'))
names='nxyz'
for A,B,C,D in itertools.product(range(4),repeat=4):
    if A<B and C<D and (A,B)<=(C,D) and Rf[A,B,C,D]!=0:
        print('R_'+names[A]+names[B]+names[C]+names[D],'=',sp.factor(Rf[A,B,C,D]))
