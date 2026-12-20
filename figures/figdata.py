# Compute bound curves for Fig. 2 (Theorems A, C, D) and save to figdata.json
import numpy as np, json, os, sys
KFE=459/(112*np.pi**2); EPS=0.1
lam=lambda eta: np.sqrt(8*np.pi*KFE/eta)/EPS**2
src=open('verify/constC.py').read().split('for v in')[0]; exec(src)
import functools
Kp=functools.lru_cache(None)(Kp)
vs=np.geomspace(0.05,10,25)
Hs=np.geomspace(1e-9,1e-2,3000)
C=[lam(max(min(H,lower(v,8,H)) for H in Hs)) for v in vs]
os.environ['CS']='3.339'
exec(open('verify/thmD_r25/chain_ind.py').read().split("if __name__")[0])
w=sphere(0.01,nt=64)
vD=np.geomspace(0.1,10,13)
D=[lam(0.98*Hstar(v,1.0,w)[0]) for v in vD]
json.dump(dict(vC=list(vs),C=C,vD=list(vD),D=D,A=82.7/EPS**2),open('figures/figdata.json','w'))
print(dict(zip(np.round(vs,2),np.round(C))),dict(zip(np.round(vD,2),np.round(D))))
