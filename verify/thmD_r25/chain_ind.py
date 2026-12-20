# Independent re-implementation of the round-25 chain (sphere shell and general Sigma), using my own curvature (RG.pkl).
import numpy as np, sys, pickle, os
sys.argv=['x','3','general']
exec(open('verify/thmD_r25/ptest_ind.py').read().split('rng=np.random')[0])
Z=np.zeros(3); Z3=np.zeros((3,3))
# direction quadrature (Gauss-Legendre in cos x uniform phi)
xg,wg=np.polynomial.legendre.leggauss(24); phg=np.linspace(0,2*np.pi,48,endpoint=False)
XX,PP=np.meshgrid(xg,phg,indexing='ij'); EW=(np.repeat(wg[:,None]/2,48,1)/48).ravel()
ss=np.sqrt(1-XX**2); E=np.stack([XX.ravel(),(ss*np.cos(PP)).ravel(),(ss*np.sin(PP)).ravel()],1)  # e_x = cos
KAP=np.concatenate([[0],np.geomspace(1e-4,1e3,57)]); CZ=(16,8,4,2)
def phi(t): f=t+np.sin(2*np.pi*t)/(2*np.pi)+0.5; return f,2*np.cos(np.pi*t)**2,-2*np.pi*np.sin(2*np.pi*t)
def local(F,p,h):
    R0,G0=ev(1.,F,1.,p,h,Z,Z3); xf=np.linalg.norm(R0[~mag]); g=G0[1:,1:]
    gee=np.einsum('ei,ij,ej->e',E,g,E)
    eMe=E[:,0]*E[:,1]*p[1]+E[:,0]*E[:,2]*p[2]-p[0]*(E[:,1]**2+E[:,2]**2)
    pp=p[1]**2+p[2]**2; w=1-F
    Q={c:(EW[None,:]*np.maximum(gee[None,:]-c*pp/4+KAP[:,None]*(w*eMe)[None,:]**2,0)).sum(1) for c in CZ}
    return xf,Q,pp
def sphere(W,R=1.0,nt=48,nc=48):
    tg,tw=np.polynomial.legendre.leggauss(nt); tg/=2; tw/=2; cg,cw=np.polynomial.legendre.leggauss(nc)
    o=dict(Iperp=0,IP=0,IwPx=0,X=0,mmu=0); Q={c:np.zeros(len(KAP)) for c in CZ}
    for t,wt in zip(tg,tw):
        r=R-W*t; F,d1,d2=phi(t); w=1-F; dV=W*wt*r*r*2*np.pi; o['mmu']+=dV*2*d1/W  # (int over cos gives 2)
        for c,wc in zip(cg,cw):
            n=np.array([c,np.sqrt(1-c*c),0.]); p=-d1/W*n; h=d2/W**2*np.outer(n,n)-d1/(W*r)*(np.eye(3)-np.outer(n,n))
            dv=dV*wc; xf,q,pp=local(F,p,h); P2=p@p
            o['Iperp']+=dv*pp; o['IP']+=dv*P2; o['IwPx']+=dv*w*w*(p[0]**2+pp/2); o['X']+=dv*xf
            for cc in CZ: Q[cc]+=dv*q[cc]
    o['muH']=o['mmu']/np.sqrt(4*np.pi*(R-W/2)); o['IP']=np.sqrt(o['IP']); o['IwPx']=np.sqrt(o['IwPx'])
    o['Q']=Q; o['Tc']=2/(R-W/2); return o
import os
Cs=float(os.environ.get("CS",3*np.pi*np.sqrt(2)/4*1.0001))
def Kp(p=8):
    z=np.linspace(1e-5,4,800001); return 1/np.max(np.sinh(z)**2*np.exp(-p*z))
K=Kp()
def Hstar(v,Nm,w,p=8):
    A0=0.75*v**2*w['Iperp']/K; As=A0*np.geomspace(1,1e8,400); best=(0,None)
    for i1 in range(1,len(KAP)):
        d1=v**2/(4*KAP[i1]*Nm**2)
        if d1>=2/3: continue
        Q1=w['Q'][16][i1]
        for cz in CZ:
            z=np.arctanh(1/np.sqrt(cz)); ch,sh=np.cosh(z),np.sinh(z); th=sh/ch
            for i2 in range(1,len(KAP)):
                d2=v**2/(4*KAP[i2]*Nm**2); Q2=w['Q'][cz][i2]
                Gmax=np.sqrt((K*As+v**2*Q1)/(2/3-d1))
                sig0=K*As+v**2*Q1
                # J(G)=c0+c1 G+c2 G^2
                c0=v**2*w['X']+w['Tc']*v*w['mmu']+4*Cs*sig0+4/(ch*sh)*np.exp(p*z)*As+4*th*(sig0+v**2*Q2)
                c1=2*v**2*w['IwPx']/Nm+3*v*w['IP']+w['Tc']*v*w['muH']
                c2=2*Cs*(2*d1-2/3)+4*th*(d1-2/3+d2)
                Jend=c0+c1*Gmax+c2*Gmax**2
                if c2<0:
                    Gv=np.clip(-c1/(2*c2),0,Gmax); J=c0+c1*Gv+c2*Gv**2
                else: J=Jend
                r=As/J; h=r.min()
                if h>best[0]: best=(h,(d1,cz,d2,int(np.argmin(r))))
    if best[1] is None: print('WARNING: no admissible (delta, delta2) on the omega grid for v=%g, N0=%g; extend KAP'%(v,Nm),flush=True)
    return best
if __name__=='__main__':
    for W in [0.3,0.01]:
        w=sphere(W)
        for Nm in [1.0,0.5]:
            res=[Hstar(v,Nm,w) for v in [0.5,1,2,5]]
            print('sphere W/R=%g N-=%g'%(W,Nm),' '.join('%.2e'%r[0] for r in res),' argminA idx',[r[1][3] if r[1] else None for r in res],flush=True)
