import numpy as np
z=np.linspace(1e-4,4,400001); K=1/np.max(np.sinh(z)**2*np.exp(-8*z))
best=None
for zeta in np.linspace(0.005,0.6,11901):
    ch,sh=np.cosh(zeta),np.sinh(zeta)
    c=6+8*np.sqrt(2)+(np.sqrt(2)/(ch*sh))*(3*np.exp(8*zeta)/K+4*sh**2)
    d=25+2*np.sqrt(2)*(8.75+4)+9.5*np.sqrt(2)-(np.sqrt(2)+0.5)+16.75*np.sqrt(2)*np.tanh(zeta)
    if best is None or c<best[1]: best=(zeta,c,d)
zeta,c,d=best; H=1/(c*K)
print('zeta=%.4f c=%.4f d=%.4f H=%.4e Lam=%.5g e2z=%.5f'%(zeta,c,d,H,323.05/np.sqrt(H),np.exp(2*zeta)))
# The paper (Appendix C) and the Lean formalization fix the closing point at e^{2 zeta} = 1153/1000 (zeta_F of Corollary 1).
zF=0.5*np.log(1.153); ch,sh=np.cosh(zF),np.sinh(zF)
cF=6+8*np.sqrt(2)+(np.sqrt(2)/(ch*sh))*(3*np.exp(8*zF)/K+4*sh**2)
dF=25+2*np.sqrt(2)*(8.75+4)+9.5*np.sqrt(2)-(np.sqrt(2)+0.5)+16.75*np.sqrt(2)*np.tanh(zF)
aF=4+9*np.sqrt(2)+5.5*np.sqrt(2)*np.tanh(zF)
print('at e2z=1.153 (zeta_F=%.6f): c=%.6f d=%.6f a_F=%.4f  c<=18.63: %s  d>=74.2: %s'%(zF,cF,dF,aF,cF<=18.63,dF>=74.2))
