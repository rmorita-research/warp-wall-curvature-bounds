# Independent implementation of the integral chain for the 3D lapse theorem (spherical-shell wall).
import numpy as np, pickle
tot,gt=pickle.load(open('verify/crude3d.pkl','rb'))
def Kp(p):
    z=np.linspace(1e-5,5,500001); return 1/np.max(np.sinh(z)**2*np.exp(-p*z))
K=Kp(8)
def wall(W,R=1.0):
    A=4*np.pi*R**2; hi=(1+W/(2*R))**2; lo=(1-W/(2*R))**2
    IP=1.5*A*hi/W                       # int |grad f|^2
    Iperp=(2/3)*1.5*A*lo/W              # int |grad_perp f|^2 (lower bound)
    hs=np.sqrt(2)/(R-W/2)               # sup |Hess s| on the shell
    Ih=4*A*hi/W+hs*A*hi                 # int |Hess f|
    m=A*hi                              # mass of mu=|phi'(s/W)|/W
    mu=m/np.sqrt(4*np.pi*(R-W/2))       # Hdot^{-1} norm of mu
    return IP,Iperp,Ih,hs,m,mu
def infeasible(H,v,Nm,W,zeta):
    IP,Iperp,Ih,hs,m,mu=wall(W)
    sh,ch=np.sinh(zeta),np.cosh(zeta); E=np.exp(8*zeta)
    a0=v**2*(gt['PP']*IP+gt['Ew']*Ih); b0=gt['EwNP']*v**2*np.sqrt(IP)/Nm   # Gf = a0 + b0*g
    def g_of(J):   # largest g with g^2 <= 1.5(K H J + a0 + b0 g)
        B=1.5*b0; C=1.5*(K*H*J+a0); return (B+np.sqrt(B*B+4*C))/2
    cGnx=2*(tot['BD']+tot['BT']/np.sqrt(2)); cGna=2*tot['Bx']
    cNP=tot['BNP']+3*tot['Bx']+2*(tot['BD']+tot['BT']/np.sqrt(2))
    def F(J):
        g=g_of(J); Gf=a0+b0*g
        Gn=H*E*J/(2*ch*sh)+(sh/(2*ch))*(K*H*J+2*Gf)
        return (3*tot['M']*9*(K*H*J+Gf) + tot['PP']*v**2*IP + tot['Ew']*v**2*Ih
                + tot['EwNP']*v**2*g*np.sqrt(IP)/Nm + cNP*v*g*np.sqrt(IP)
                + (cGnx+2*cGna)*Gn + 2*tot['BT']*v*hs*(m+g*mu))
    # F(J)=alpha J + (sqrt-ish) + const ; need largest J with J<=F(J). Check asymptotic slope.
    Jbig=1e30
    if F(Jbig)>=Jbig: return False
    lo,hi=0.0,Jbig
    # J - F(J) is eventually positive; find largest root by bisection on [J0, Jbig] where J0 with J0<=F(J0)
    if F(0)<=0: return True
    lo=0.0
    for _ in range(300):
        mid=np.sqrt(max(lo,1e-30)*hi) if lo>0 else hi/1e6
        if mid<=F(mid): lo=mid
        else: hi=mid
        if hi/max(lo,1e-300)<1+1e-12: break
    Jstar=hi   # upper bound on J
    # (J - F(J) is convex-free? verify monotone sign beyond Jstar)
    for t in np.geomspace(Jstar*1.0000001,Jbig,200):
        assert t>F(t), 'non-unique crossing'
    Num=0.75*v**2*Iperp
    return H*Jstar<Num/K
def Hstar(v,Nm,W):
    best=0
    for zeta in [0.05,0.1,0.15,0.2,0.3,0.5]:
        Hs=np.geomspace(1e-12,1e-4,800)
        inf=[H for H in Hs if infeasible(H,v,Nm,W,zeta)]
        if inf: best=max(best,max(inf))
    return best
KFE=459/(112*np.pi**2)
for Nm in [0.5,1.0]:
    for W in [0.3,0.01,0.001]:
        row=[Hstar(v,Nm,W) for v in [0.5,1,2,5]]
        print('Nm=%.1f W/R=%-6g'%(Nm,W),' '.join('%.2e'%x for x in row), ' Lambda(v=2)<=%.2g'%(np.sqrt(8*np.pi*KFE/row[2])/0.01))
