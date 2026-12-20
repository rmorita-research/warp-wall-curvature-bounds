import numpy as np
z=np.linspace(1e-4,4,400001); K=1/np.max(np.sinh(z)**2*np.exp(-8*z))
best=None
for zeta in np.linspace(0.005,0.6,11901):
    ch,sh=np.cosh(zeta),np.sinh(zeta)
    c=6+8*np.sqrt(2)+(np.sqrt(2)/(ch*sh))*(3*np.exp(8*zeta)/K+6*sh**2)
    d=25+2*np.sqrt(2)*(8.75+4)+9.5*np.sqrt(2)-(np.sqrt(2)+0.5)+26.25*np.sqrt(2)*np.tanh(zeta)
    if best is None or c<best[1]: best=(zeta,c,d)
zeta,c,d=best; H=1/(c*K)
print('K=%.4f zeta=%.4f c=%.4f d=%.3f H=%.4e Lam=%.4g'%(K,zeta,c,d,H,323/np.sqrt(H)))
# check d rounding: report floor
print('6+8sqrt2=',6+8*np.sqrt(2))
