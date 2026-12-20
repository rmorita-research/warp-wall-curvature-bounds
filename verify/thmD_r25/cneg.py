import numpy as np
import os; os.environ["CS"]="6.1847"
exec(open('verify/thmD_r25/chain_ind.py').read().split("if __name__")[0])
def Hc(v,Nm,w,frac,p=8):
    gam=frac*0.75*v**2*w['Iperp']; A0=(0.75*v**2*w['Iperp']-gam)/K; As=A0*np.geomspace(1,1e8,400); best=0
    for i1 in range(1,len(KAP)):
        d1=v**2/(4*KAP[i1]*Nm**2)
        if d1>=2/3: continue
        Q1=w['Q'][16][i1]
        for cz in CZ:
            z=np.arctanh(1/np.sqrt(cz)); ch,sh=np.cosh(z),np.sinh(z); th=sh/ch
            for i2 in range(1,len(KAP)):
                d2=v**2/(4*KAP[i2]*Nm**2); Q2=w['Q'][cz][i2]
                sig0=K*As+v**2*Q1
                Gmax=np.sqrt((sig0+gam)/(2/3-d1))
                c0=v**2*w['X']+w['Tc']*v*w['mmu']+Cs*(4*sig0+2*gam)+4/(ch*sh)*np.exp(p*z)*As+4*th*(sig0+v**2*Q2+gam)
                c1=2*v**2*w['IwPx']/Nm+3*v*w['IP']+w['Tc']*v*w['muH']
                c2=2*Cs*(2*d1-2/3)+4*th*(d1-2/3+d2)
                if c2<0: G=np.clip(-c1/(2*c2),0,Gmax)
                else: G=Gmax
                J=c0+c1*G+c2*G**2; best=max(best,(As/J).min())
    return best
w=sphere(0.01)
for fr in [0,0.01,0.1,0.3]:
    print('gamma/(3/4 v^2 Iperp)=%g'%fr,' '.join('%.2e'%Hc(v,1.0,w,fr) for v in [0.5,2,5]),flush=True)
