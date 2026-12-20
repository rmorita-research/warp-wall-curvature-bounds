import sympy as sp, numpy as np, itertools
t,x,y,z,c,s=sp.symbols('t x y z c s'); X=[t,x,y,z]
beta=t*(c*x+s*y)   # g = -grad of this => grad g = -(c,s,0); theta measured from +x for grad g
g=sp.zeros(4); g[0,0]=-1+beta**2; g[0,1]=g[1,0]=beta; g[1,1]=g[2,2]=g[3,3]=1
gi=g.inv()
Gam=[[[sp.simplify(sum(gi[a,d]*(sp.diff(g[d,b],X[cc])+sp.diff(g[d,cc],X[b])-sp.diff(g[b,cc],X[d])) for d in range(4))/2) for cc in range(4)] for b in range(4)] for a in range(4)]
def Rup(a,b,cc,d): return sp.diff(Gam[a][b][d],X[cc])-sp.diff(Gam[a][b][cc],X[d])+sum(Gam[a][cc][e]*Gam[e][b][d]-Gam[a][d][e]*Gam[e][b][cc] for e in range(4))
pt={t:0,x:0,y:0,z:0}
R=np.zeros((4,4,4,4),dtype=object)
for a,b,cc,d in itertools.product(range(4),repeat=4):
    R[a,b,cc,d]=sp.simplify(Rup(a,b,cc,d).subs(pt))
f=sp.lambdify((c,s),R.tolist())
eta=np.diag([-1,1,1,1.])
def tilde(th):
    gx,gy=np.cos(th),np.sin(th)   # grad g direction
    Ru=np.array(f(-gx,-gy),float)  # beta gradient = -grad g
    Rl=np.einsum('ae,ebcd->abcd',eta,Ru)  # frame = coords at t=0 (metric flat)
    nrm=np.sqrt((Rl**2).sum())
    Ric=np.einsum('abad->bd',Ru); Rs=np.einsum('ab,ab',eta,Ric); G=Ric-0.5*eta*Rs
    best=0
    for e in np.random.default_rng(0).normal(size=(4000,3)):
        e/=np.linalg.norm(e)
        for zeta in np.linspace(0,1,101):
            u=np.r_[np.cosh(zeta),np.sinh(zeta)*e]
            best=max(best,np.exp(-8*zeta)*(-u@G@u)/nrm)
    return best
for deg in [0,45,90,135]:
    th=np.radians(deg); pred=81/9375*(1+np.cos(th))/(2*np.sqrt(2)*np.sqrt(1+np.cos(th)**2))
    print(deg, tilde(th), pred)
