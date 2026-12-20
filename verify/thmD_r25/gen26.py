import numpy as np, sys
import os
if len(sys.argv) > 1: os.environ['CS'] = sys.argv[1]   # e.g. gen26.py 3.339 (table of Theorem S1, Supplemental Material Table S1, bottom); default: chain_ind.py's C_s
exec(open('verify/thmD_r25/chain_ind.py').read().split("if __name__")[0])
tg,tw=np.polynomial.legendre.leggauss(48); tg/=2; tw/=2
us=np.linspace(0,1,41)
def prof(sign):
    X0=np.zeros(len(us)); wpx=np.zeros(len(us)); Q={c:np.zeros((len(us),len(KAP))) for c in CZ}
    for iu,u in enumerate(us):
        n=np.array([sign*np.sqrt(1-u),np.sqrt(u),0.])
        for t,wt in zip(tg,tw):
            F,d1,d2=phi(t); w=1-F; p=-d1*n; h=d2*np.outer(n,n)
            xf,q,pp=local(F,p,h); X0[iu]+=wt*xf; wpx[iu]+=wt*w*w*d1*d1*(1-u/2)
            for c in CZ: Q[c][iu]+=wt*q[c]
    return X0,wpx,Q
Pp=prof(1); Pm=prof(-1)
print('sign asym X0 max rel',np.max(np.abs(Pp[0]-Pm[0])/Pp[0]),' Q16 max abs diff',np.max(np.abs(Pp[2][16]-Pm[2][16])))
X0=np.maximum(Pp[0],Pm[0]); wpx=Pp[1]; Q={c:np.maximum(Pp[2][c],Pm[2][c]) for c in CZ}
def env(F,b):  # least concave majorant at b from samples
    best=np.interp(b,us,F)
    for i in range(len(us)):
        for j in range(len(us)):
            if us[i]<=b<=us[j] and us[j]>us[i]: best=max(best,F[i]+(F[j]-F[i])*(b-us[i])/(us[j]-us[i]))
    return best
tq=np.linspace(-.5,.5,200001); fq,dq,_=phi(tq); c2=np.trapezoid(dq**2,tq); wphi=np.trapezoid((1-fq)*dq,tq)
def walldict(Area,beta,W,kap,Pk):
    kt=kap/(1-W*kap/2); jm=(1-W*kap/2)**2; jp=(1+W*kap/2)**2; Psig=Pk/kap
    o=dict(Iperp=jm*Area*c2*beta/W, IP=np.sqrt(jp*Area*c2/W), IwPx=np.sqrt(jp*Area*env(wpx,beta)/W),
           X=jp*Area*(env(X0,beta)/W+2*np.sqrt(2)*kt*wphi), mmu=jp*Area, Tc=np.sqrt(8)*kt)  # N>=N0 on the wall: psi=1 branch, no 2/sqrt(3)
    o['muH']=np.sqrt(o['mmu']*jp*Psig)
    o['Q']={c:np.array([jp*Area*(env(Q[c][:,k],beta)/W+np.sqrt(2)*kt*wphi) for k in range(len(KAP))]) for c in CZ}
    return o
for Wk in [0.01]:
    for beta in [2/3,0.5,0.3,0.1,0.03]:
        w=walldict(1.0,beta,Wk,1.0,1.0)
        print('Wk=%g beta=%.3f'%(Wk,beta),' '.join('%.4e'%Hstar(v,1.0,w)[0] for v in [0.5,1,2,5]),flush=True)
