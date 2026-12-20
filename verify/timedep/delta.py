import sympy as sp, random
t,x,y,z=sp.symbols('t x y z'); X=[t,x,y,z]
def poly(seed):
    r=random.Random(seed); return sum(sp.Rational(r.randint(-5,5),7)*m for m in [1,x,y,z,x*y,x**2,y*z,z**2,x*z,y**2,x**3,x*y*z])
b0=poly(1); b1=poly(2); N=1+sp.Rational(1,5)*(x**2+y*z)+sp.Rational(1,9)*x*y
def G(beta):
    g=sp.zeros(4); g[0,0]=-N**2+beta**2; g[0,1]=g[1,0]=beta; g[1,1]=g[2,2]=g[3,3]=1
    gi=g.inv(); gi=gi.applyfunc(sp.simplify)
    Gam=[[[sum(gi[a,d]*(sp.diff(g[d,b],X[c])+sp.diff(g[d,c],X[b])-sp.diff(g[b,c],X[d])) for d in range(4))/2 for c in range(4)] for b in range(4)] for a in range(4)]
    Ric=sp.zeros(4)
    for b in range(4):
        for c in range(4):
            Ric[b,c]=sum(sp.diff(Gam[a][b][c],X[a])-sp.diff(Gam[a][b][a],X[c])+sum(Gam[a][a][d]*Gam[d][b][c]-Gam[a][c][d]*Gam[d][b][a] for d in range(4)) for a in range(4))
    R=sum(gi[a,b]*Ric[a,b] for a in range(4) for b in range(4))
    return g,(Ric-g*R/2)
pt={t:0,x:sp.Rational(3,10),y:sp.Rational(-2,10),z:sp.Rational(1,10)}
g1,G1=G(b0+t*b1); g0,G0=G(b0)
D=(G1-G0).subs(pt)
# Eulerian frame: n=(1/N,-beta/N,0,0), e_x=(0,1,0,0),...
Nv=N.subs(pt); bv=b0.subs(pt)
E=[sp.Matrix([1/Nv,-bv/Nv,0,0]),sp.Matrix([0,1,0,0]),sp.Matrix([0,0,1,0]),sp.Matrix([0,0,0,1])]
Df=sp.Matrix(4,4,lambda i,j:(E[i].T*D*E[j])[0])
gg=[-sp.diff(b1,v).subs(pt) for v in (x,y,z)]  # g = -b1 relative to frozen
pred=sp.zeros(4)
for i in range(3):
    for j in range(3):
        pred[i+1,j+1]=(gg[i]*int(j==0)+gg[j]*int(i==0)-2*int(i==j)*gg[0])/(2*Nv**2)
print(sp.N(Df-pred,8))
