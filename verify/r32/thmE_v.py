# Independent re-implementation of Theorem E (round 27) with my own curvature and quadratures.
import numpy as np, os, sys
CNU=float(sys.argv[1]); os.environ['CS']=sys.argv[2]
exec(open('verify/thmD_r25/chain_ind.py').read().split("def local")[0])
def local(F,p,h,W):
    R0,G0=ev(1.,F,1.,p,h,Z,Z3); xf=np.linalg.norm(R0[~mag]); g=G0[1:,1:]
    gee=np.einsum('ei,ij,ej->e',E,g,E)
    eMe=np.abs(E[:,0]*E[:,1]*p[1]+E[:,0]*E[:,2]*p[2]-p[0]*(E[:,1]**2+E[:,2]**2))
    pp=p[1]**2+p[2]**2; w=1-F
    Q={c:(EW*np.maximum(gee-c*pp/4+CNU/W*w*eMe,0)).sum() for c in CZ}
    return xf,Q,pp
Cs=float(os.environ["CS"])
def Kp(p=8):
    z=np.linspace(1e-5,4,800001); return 1/np.max(np.sinh(z)**2*np.exp(-p*z))
K=Kp()
def sphereE(W,R=1.0,nt=64,nc=48):
    tg,tw=np.polynomial.legendre.leggauss(nt); tg/=2; tw/=2; cg,cw=np.polynomial.legendre.leggauss(nc)
    o=dict(Iperp=0,IP=0,wPx1=0,X=0,mmu=0); Q={c:0. for c in CZ}
    for t,wt in zip(tg,tw):
        r=R-W*t; F,d1,d2=phi(t); w=1-F; dV=W*wt*r*r*2*np.pi; o['mmu']+=dV*2*d1/W
        for c,wc in zip(cg,cw):
            n=np.array([c,np.sqrt(1-c*c),0.]); p=-d1/W*n; h=d2/W**2*np.outer(n,n)-d1/(W*r)*(np.eye(3)-np.outer(n,n))
            dv=dV*wc; xf,q,pp=local(F,p,h,W)
            o['Iperp']+=dv*pp; o['IP']+=dv*(p@p); o['wPx1']+=dv*w*np.sqrt(p[0]**2+pp/2); o['X']+=dv*xf
            for cc in CZ: Q[cc]+=dv*q[cc]
    o['muH']=o['mmu']/np.sqrt(4*np.pi*(R-W/2)); o['IP']=np.sqrt(o['IP']); o['Q']=Q; o['Tc']=2/(R-W/2); return o
def HE(v,W,o,p=8):
    A0=0.75*v**2*o['Iperp']/K; As=A0*np.geomspace(1,1e8,400); best=0
    for cz in CZ:
        z=np.arctanh(1/np.sqrt(cz)); ch,sh=np.cosh(z),np.sinh(z); th=sh/ch
        sig=K*As+v**2*o['Q'][16]; Gmax=np.sqrt(1.5*sig)
        c0=v**2*o['X']+2*v**2*CNU/W*o['wPx1']+o['Tc']*v*o['mmu']+4*Cs*sig+4/(ch*sh)*np.exp(p*z)*As+4*th*(sig+v**2*o['Q'][cz])
        c1=3*v*o['IP']+o['Tc']*v*o['muH']; c2=-2*Cs*(2/3)-4*th*(2/3)
        G=np.clip(-c1/(2*c2),0,Gmax); J=c0+c1*G+c2*G**2
        best=max(best,(As/J).min())
    return best
for W in [0.3,0.01]:
    o=sphereE(W)
    print('c_nu=%g Cs=%s W/R=%g'%(CNU,os.environ['CS'],W),' '.join('%.3e'%HE(v,W,o) for v in [0.001,0.01,0.1,0.5,2,100]),flush=True)
