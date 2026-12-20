import numpy as np
KFE=459/(112*np.pi**2)
def Kp(p):
    z=np.linspace(1e-5,6,600001); return 1/np.max(np.sinh(z)**2*np.exp(-p*z))
def lower(v,p,H,sh=0.5):
    K=Kp(p); ch=np.sqrt(1+sh**2); Ex=np.exp(p*np.arcsinh(sh))
    # visible: sig- <= K H rho/2 ; Vwx <= K H rho + mu+ ; mu- <= K H rho ; x^2 <= 4 H rho ; |x_t| <= (Ex H rho + sh^2 mu+)/(ch sh)
    cH=6*K/2 + 2*K + 2*K + 2.5*4 + np.sqrt(2)*Ex/(ch*sh)
    g=1-cH*H
    if g<=0: return 0.
    A=6/g; B=(2+2+np.sqrt(2)*sh/ch)/g; X=2*np.sqrt(2)/g
    c2=A*K/2+B*K; h=1-c2*H
    if h<=0: return 0.
    Nmax=1+(K/2)*H*X*v/h
    J=(A/2+X*v*Nmax)/h
    return v**2/(2*K*J)
for v in [0.1,0.5,1,np.sqrt(2),2,5,10,100]:
    Hs=np.geomspace(1e-7,1e-2,3000)
    best=max(min(H,lower(v,8,H)) for H in Hs)
    print('v=%6.3f  sup eta_8 >= %.3e   Lambda <= %.3g l_P (eps=0.1)'%(v,best,np.sqrt(8*np.pi*KFE/best)/0.01))
