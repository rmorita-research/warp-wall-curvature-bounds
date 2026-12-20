"""Independent interval diagnostics for Corollary 5(a) in the 2026-12-13 snapshot.
Run python r28_tail_local.py [path to verify/r40/recheck_v10.log] (NumPy, Python 3.10+).
Only the moving (u,v,tau) boxes are input. No archive code or symbolic caches used.
Assume IEEE binary64 elementary operations including sqrt, rounding to nearest,
gradual underflow. Each operation expanded by one representable value in each
direction. This diagnostic is not a formal verification of NumPy or of the paper.
"""
import sys, json, re
from hashlib import sha256
from zipfile import ZipFile
from fractions import Fraction
from itertools import product
import numpy as np

def dn(x): return np.nextafter(x,-np.inf)
def up(x): return np.nextafter(x,np.inf)
def iv(x): return x if isinstance(x,I) else I(x)
class I:
    __array_priority__=1000
    def __init__(self,x,y=None):
        self.l=np.asarray(x,dtype=float)
        self.h=self.l if y is None else np.asarray(y,dtype=float)
    def __neg__(x): return I(-x.h,-x.l)
    def __add__(x,y):
        y=iv(y)
        return I(dn(x.l+y.l),up(x.h+y.h))
    __radd__=__add__
    def __sub__(x,y): return x+(-iv(y))
    def __rsub__(x,y): return iv(y)+(-x)
    def __mul__(x,y):
        y=iv(y)
        a,b,c,d=x.l*y.l,x.h*y.l,x.l*y.h,x.h*y.h
        return I(dn(np.minimum(np.minimum(a,b),np.minimum(c,d))),
                 up(np.maximum(np.maximum(a,b),np.maximum(c,d))))
    __rmul__=__mul__
    def __truediv__(x,y):
        y=iv(y)
        assert np.all(y.l>0)
        return x*I(dn(1/y.h),up(1/y.l))
    def __rtruediv__(x,y): return iv(y)/x
    def __pow__(x,n):
        if n==2:
            a,b=x.l*x.l,x.h*x.h
            return I(np.where((x.l<=0)&(x.h>=0),0,dn(np.minimum(a,b))),up(np.maximum(a,b)))
        if n==3: return (x**2)*x
        if n==4: return (x**2)**2
        raise ValueError(n)
    def mag(x): return np.maximum(abs(x.l),abs(x.h))
def sq(x):
    x=iv(x)
    assert np.all(x.l>=0)
    return I(dn(np.sqrt(x.l)),up(np.sqrt(x.h)))
def sym(x):
    z=iv(x).mag()
    return I(-z,z)
def maxiv(x,y):
    x,y=iv(x),iv(y)
    return I(np.maximum(x.l,y.l),np.maximum(x.h,y.h))
S=I(1)/15
s=sq(S)
g=sq(1+S)
pi=I(dn(np.pi),up(np.pi))
assert Fraction(float(pi.l))<Fraction('3.14159265358979323846') and Fraction(float(pi.h))>Fraction('3.14159265358979323847')
def P(a,b): return 8*(4*a**2-4*a*b+4*a+10*b**2+10*b+3)
def B0(sg): return sq(P(S,I(0)) if sg>0 else P(I(0),S))
def report(sg,u,N0,q,eps,kappa,gss,rmin,limit,mode):
    # q=epsilon^2/u, gss is a bound on |(G/u)''| in scaled time
    eta=27/(sq(6)*3125*(1 if sg>0 else 2))
    loss=I(gss)*N0**2*q/(24*38*eta)
    ellx=sq(8*459/(112*pi*eta*(1-loss)))/q
    ratio=ellx/limit
    eok=eps/I(kappa)
    cut=I(78)/100 if mode=='moving' else I(49)/1000
    passed=(rmin>(I(100)/106).h)&(eok.h<(I(108)/1000).l)&(loss.h<cut.l)&(ratio.h<1)
    return dict(sign=sg,type=mode,boxes=len(passed),fails=int((~passed).sum()),
                min_radius=float(rmin.min()),min_kappa=float(kappa.min()),
                max_eps_over_kappa=float(eok.h.max()),max_C2_share=float(loss.h.max()),
                max_final_ratio=float(ratio.h.max()))

def diamond(row,sg,u,T,G,Nm):
    # First and last hits at y=0.68, using the two endpoint ordinates averaged.
    # G >= gamma on segment, Nm <= N on segment
    M=1+u/(I(68)/100) if sg>0 else I(1)
    b=1-T**2*G**2*u/(2*(I(945)/1000)**2*Nm)-M*T*G/Nm
    row['y_test']=float(np.min(b.l))
    assert row['y_test']>(I(68)/100).h and row['min_radius']>(I(945)/1000).h
    return row

def moving(sg,log,n=32):
    lines=[l for l in log.splitlines() if l.startswith('PASS c'+('+' if sg>0 else '-'))]
    vals=[list(map(float,re.findall(r'[0-9e.+-]+',l.split(' u=')[1].split(' zM=')[0].replace("tau0","")))) for l in lines]
    us,vs=[sorted(set(tuple(row[i:i+2]) for row in vals)) for i in (0,2)]
    for cells,end in [(us,.5),(vs,10)]:
        assert cells[0][0]==0 and cells[-1][1]==end
        assert all(a<b for a,b in cells) and all(a[1]==b[0] for a,b in zip(cells,cells[1:]))
    assert len(vals)==len(us)*len(vs)==560
    assert set((tuple(p[:2]),tuple(p[2:4])) for p in vals)==set(product(us,vs))
    a,b,d,e,T=np.array(vals).T
    u,v,t=I(a,b),I(d,e),I(T)
    c=sg*u
    N0=1+c
    # Hypotheses |U-U0| <= D, |q-q0-q'0*tau| <= H. Strict bootstrap.
    D=np.zeros_like(a)+.03
    H=np.zeros_like(a)+.002
    for j in range(30):
        R=1-I(H)-(s*t if sg>0 else 0)
        Nm=I(1) if sg>0 else 1-u/R
        grad=u/R**2
        L=grad/Nm
        U=s+I(D)
        G=sq(1+U**2)
        A=G**2*L
        W=U+v*G/Nm
        Ac=A+v*(G*U*L/Nm+G*grad*W/Nm**2)
        p=(A*t).h
        h=(Ac*t**2/2).h
        if np.all((p<D)&(h<H)): break
        D=np.maximum(D,1.005*p+1e-10)
        H=np.maximum(H,1.005*h+1e-10)
    else: raise ValueError('bootstrap')
    rmin=np.ones_like(a)
    gss=np.zeros_like(a)
    kappa=np.ones_like(a)
    for i in range(n):
        tau=t*I(-1+2*i/n,-1+2*(i+1)/n)
        er=sym(Ac*tau**2/2)
        eu=sym(A*tau)
        X=-v*g/N0*tau+er
        Y=1+(s*tau if sg>0 else 0)+er
        Z=(s*tau if sg<0 else 0)+er
        Ux=eu
        Uy=(s if sg>0 else 0)+eu
        Uz=(s if sg<0 else 0)+eu
        D=X**2+Y**2+Z**2
        r=sq(D)
        E=Ux**2+Uy**2+Uz**2
        ga=sq(1+E)
        N=1+c/r
        F=1/(N*r**3)
        b=X*Ux+Y*Uy+Z*Uz
        a=b-v*X*ga/N
        # U'=k q, b=q.U, a=q.q', D=q.q. G/u=sign*F*(E-3*b*b/D).
        k=c*ga**2*F
        kp=k*(2*k*b/ga**2+c*a*F-3*a/D)
        gN1=k*b/(ga*N)+ga*c*a*F/N
        E1=2*k*b
        b1=E-v*ga*Ux/N+k*D
        b2=E1-v*(gN1*Ux+ga*k*X/N)+kp*D+2*k*a
        a1=b1-v*((Ux-v*ga/N)*ga/N+X*gN1)
        r1=a/r
        r2=(a1-r1**2)/r
        Flog=-2/r-1/(r+c)
        F1=F*Flog*r1
        F2=F*((Flog**2+2/D+1/(r+c)**2)*r1**2+Flog*r2)
        m=b/r
        m1=(b1-m*r1)/r
        m2=(b2-2*m1*r1-m*r2)/r
        J=E-3*m**2
        J1=E1-6*m*m1
        J2=2*(kp*b+k*b1)-6*(m1**2+m*m2)
        gss=np.maximum(gss,(F2*J+2*F1*J1+F*J2).mag())
        rmin=np.minimum(rmin,r.l)
        kap=sq(B0(sg)/(N0*F*sq(P(m**2,E-m**2))))
        kappa=np.minimum(kappa,kap.l)
    q=t**2*B0(sg)/N0
    eps=t*sq(maxiv(0,u*B0(sg)/N0))
    return diamond(report(sg,u,N0,q,eps,kappa,gss,rmin,(1+v**2)*maxiv(17600*u,990),'moving'),sg,u,t,G,Nm)

def static(sg,n=4096,pieces=32):
    edges=np.arange(n+1)/(2*n)
    u=I(edges[:-1],edges[1:])
    c=sg*u
    N0=1+c
    q=1/maxiv(I(10000)/1764,100*u)
    eps=sq(maxiv(0,(u*q)))
    T=sq(q*N0/B0(sg))
    L=S if sg<0 else I(0)
    E2=N0**2*(1+S)
    initial=s if sg>0 else I(0)
    # Radial equation r''=V'/2. Enclose it first on [0.9,1.1].
    R=I(.90,1.10)
    for j in range(6):
        acc=E2*c*R/(R+c)**3+L/R**3
        trial=1+initial*sym(T)+I(0,(T**2/2).h)*acc
        if j==0: assert np.all((trial.l>R.l)&(trial.h<R.h))
        R=trial
    gss=np.zeros(n)
    kappa=np.ones(n)
    for j in range(pieces):
        a=R.l+(R.h-R.l)*j/pieces
        b=R.l+(R.h-R.l)*(j+1)/pieces
        r=I(R.l if j==0 else a,R.h if j+1==pieces else b)
        assert np.all(r.l<=r.h)
        N=1+c/r
        W=L/r**2
        V=E2*r**2/(r+c)**2-1-W
        V1=2*E2*c*r/(r+c)**3+2*W/r
        V2=2*E2*c*(c-2*r)/(r+c)**4-6*W/r**2
        F=1/(r**2*(r+c))
        d=-2/r-1/(r+c)
        F1,F2=F*d,F*(d**2+2/r**2+1/(r+c)**2)
        J,J1,J2=2*V-W,2*V1+2*W/r,2*V2-6*W/r**2
        G1,G2=F1*J+F*J1,F2*J+2*F1*J1+F*J2
        gss=np.maximum(gss,(G2*V+G1*V1/2).mag())
        kappa=np.minimum(kappa,sq(B0(sg)/(N0*F*sq(P(V,W)))).l)
    Nm=1 if sg>0 else 1-u/(I(945)/1000)
    return diamond(report(sg,u,N0,q,eps,kappa,gss,R.l,maxiv(8000*u,I(4528)/10),'static'),sg,u,T,g*N0/Nm,Nm)

if __name__=='__main__':
    # Local variant (review 28 archive): reads verify/r40/recheck_v10.log of this code release directly,
    # pinned by its SHA-256, instead of the 2026-12-13d snapshot zip (the only file the original reads from it).
    import os
    path=sys.argv[1] if len(sys.argv)>1 else os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','r40','recheck_v10.log')
    with open(path,'rb') as file:
        data=file.read()
    assert sha256(data).hexdigest()=='da80a1984eb05773cd052036ed96d0bf80ca59741dc38c56d8482f43e8dab09d'
    log=data.decode()
    checks=[moving(sg,log) for sg in [1,-1]]+[static(sg) for sg in [1,-1]]
    print(json.dumps(checks,indent=2))
    if any(q['fails'] for q in checks): sys.exit(1)
