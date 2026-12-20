import sys; sys.path.insert(0,'numerics')
from lam import *
import json
xs=np.linspace(-1.6,1.6,257); ys=np.linspace(0.002,1.6,129); X,Y=np.meshgrid(xs,ys)
res={}
def rec(k,d):
    d={a:float(b) for a,b in d.items()}; d['Lam_thm']=LAM0/np.sqrt(d['eta_tilde']); res[k]=d; print(k,{a:round(b,5) for a,b in d.items()},flush=True)
r=sp.sqrt(x**2+y**2+z**2)
F=lambda u,sig=8:(sp.tanh(sig*(u+1))-sp.tanh(sig*(u-1)))/(2*sp.tanh(sig))
for v in [0.5,2,5]: rec('alc v=%g'%v, analyze(F(r),sp.Integer(1),v,X,Y))
# ripples (v=2): f=F(r+a sin kx), k=8
for ak in [2,4,8]:
    k=8; a=ak/k
    rec('ripple ak=%g'%ak, analyze(F(r+a*sp.sin(k*x)),sp.Integer(1),2,X,Y))
# steps: n walls of sharpness sig_n at radii spread in [0.7,1.3]
for n in [1,4,16]:
    rs=np.linspace(0.7,1.3,n) if n>1 else [1.0]
    fe=sum(F(r*1/sp.Float(R0),8*n*0+16) for R0 in rs)/n
    rec('steps n=%d'%n, analyze(fe,sp.Integer(1),2,X,Y))
# lapse bump on the wall (sigma=8 wall at r=1): N=1+A exp(-(r-1)^2/0.09)
for A in [0,1,10,30,100]:
    rec('lapse A=%g'%A, analyze(F(r),1+A*sp.exp(-(r-1)**2/sp.Float(0.09)),2,X,Y))
# oblate (pancake) walls: r_e = sqrt((x/a)^2+y^2+z^2), kappa ~ 1/a
for a in [1,0.25,0.05]:
    re_=sp.sqrt((x/a)**2+y**2+z**2)
    xs2=np.linspace(-1.6*a,1.6*a,257); X2,Y2=np.meshgrid(xs2,ys)
    rec('oblate a=%g'%a, analyze(F(re_),sp.Integer(1),2,X2,Y2))
json.dump(res,open('numerics/runs.json','w'),indent=1)
