# Round-26 (weight psi N^2, psi=min(1,N^2/N0^2)) with corrected positive-part step:
# integrand max((a+K)_+, a_+ + K/3) instead of (a+K)_+ ; Tc -> (2/sqrt3) Tc ; Iperp -> theta Iperp.
import numpy as np, os, sys
exec(open('verify/thmD_r25/chain_ind.py').read().split("def local")[0])
def local(F,p,h):
    R0,G0=ev(1.,F,1.,p,h,Z,Z3); xf=np.linalg.norm(R0[~mag]); g=G0[1:,1:]
    gee=np.einsum('ei,ij,ej->e',E,g,E)
    eMe=E[:,0]*E[:,1]*p[1]+E[:,0]*E[:,2]*p[2]-p[0]*(E[:,1]**2+E[:,2]**2)
    pp=p[1]**2+p[2]**2; w=1-F
    Q={}
    for c in CZ:
        a=gee[None,:]-c*pp/4; K=KAP[:,None]*(w*eMe)[None,:]**2
        old=np.maximum(a+K,0); new=np.maximum(old,np.maximum(a,0)+K/3)
        Q[c]=(EW[None,:]*(new if FIX else old)).sum(1)
    return xf,Q,pp
src=open('verify/thmD_r25/chain_ind.py').read()
exec(src[src.index("def sphere"):src.index("if __name__")])
