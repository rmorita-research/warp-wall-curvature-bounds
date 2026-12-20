import numpy as np, os, sys
FIX=int(sys.argv[1]); os.environ['CS']=sys.argv[2] if len(sys.argv)>2 else '6.1847'
exec(open('verify/thmD_r25/chain26.py').read())
if FIX:
    w=sphere(0.01,nt=64)
    for th in [1.0,0.5,0.2]:
        ww=dict(w); ww['Iperp']=w['Iperp']*th; ww['Tc']=w['Tc']*2/np.sqrt(3)
        print('theta',th,'v=2 N0=1,.5,.2,.1:',' '.join('%.3e'%Hstar(2.0,n0,ww)[0] for n0 in [1,.5,.2,.1]),flush=True)
    ww=dict(w); ww['Tc']=w['Tc']*2/np.sqrt(3)
    print('theta 1 v=10 N0=1: %.3e'%Hstar(10.,1.,ww)[0])
else:
    for W in [0.3,0.01,0.001]:
        w=sphere(W,nt=64 if W<0.3 else 48)  # N>=N0 on the wall: psi=1 branch, no 2/sqrt(3) (Theorem S1 proof, step iv)
        for Nm in [1.0,0.5]:
            print('W',W,'N0',Nm,' '.join('%.3e'%Hstar(v,Nm,w)[0] for v in [0.5,1,2,5]),flush=True)
