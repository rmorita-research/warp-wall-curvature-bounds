import numpy as np, os, sys
FIX=int(sys.argv[1]); os.environ['CS']=sys.argv[2]
exec(open('verify/thmD_r25/chain26.py').read())
w=sphere(0.01,nt=64)
for th in [1.0,0.5,0.2]:
    ww=dict(w); ww['Iperp']=w['Iperp']*th; ww['Tc']=w['Tc']*2/np.sqrt(3)
    print('FIX',FIX,'Cs',os.environ['CS'],'theta',th,' v/N0=2,5,10,20:',' '.join('%.2e'%Hstar(v,1.0,ww)[0] for v in [2,5,10,20]),flush=True)
