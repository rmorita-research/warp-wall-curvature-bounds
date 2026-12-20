import numpy as np
z=np.linspace(1e-4,4,400001); K=1/np.max(np.sinh(z)**2*np.exp(-8*z))
for coef,dt,lab in [(7,60.5,'path3 F5'),(6,52.5,'tighter F5')]:
    best=None
    for zeta in np.linspace(0.005,0.5,9901):
        ch,sh=np.cosh(zeta),np.sinh(zeta)
        c=6+8*np.sqrt(2)+(2/(ch*sh))*(3*np.exp(8*zeta)/K+coef*sh**2)
        d=25+2*np.sqrt(2)*8.75+2*np.sqrt(2)*4+np.sqrt(2)*9.5-1.914+dt*np.tanh(zeta)
        if best is None or c<best[1]: best=(zeta,c,d)
    zeta,c,d=best
    H=1/(c*K)
    print(lab,'K=%.3f zeta=%.4f c=%.3f d=%.2f H=%.3e Lam=%.3g'%(K,zeta,c,d,H,323/np.sqrt(H)))
    for RX in [0,d,1.5*d,2*d,5*d,10*d]:
        Hc=1/(c*K+4*max(RX-d,0)); Ho=1/(K*(c+K/4*max(RX-d,0)))
        print('  R/X=%6.1f corrected H=%.2e Lam=%.3g | path3 formula H=%.2e'%(RX,Hc,323/np.sqrt(Hc),Ho))
