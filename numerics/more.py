import sys, json; sys.path.insert(0,'numerics')
from lam import *
r=sp.sqrt(x**2+y**2+z**2)
F=lambda u,sig=8:(sp.tanh(sig*(u+1))-sp.tanh(sig*(u-1)))/(2*sp.tanh(sig))
xs=np.linspace(-1.6,1.6,257); ys=np.linspace(0.002,1.6,129); X,Y=np.meshgrid(xs,ys)
out={}
for A in [3,300]:
    out['lapse A=%g v=2'%A]=analyze(F(r),1+A*sp.exp(-(r-1)**2/sp.Float(0.09)),2,X,Y); print(A,out['lapse A=%g v=2'%A],flush=True)
for v in [0.1,1,10]:
    out['alc v=%g'%v]=analyze(F(r),sp.Integer(1),v,X,Y); print(v,out['alc v=%g'%v],flush=True)
for v in [0.5,5]:
    out['lapse A=100 v=%g'%v]=analyze(F(r),1+100*sp.exp(-(r-1)**2/sp.Float(0.09)),v,X,Y); print('L',v,out['lapse A=100 v=%g'%v],flush=True)
json.dump({k:{a:float(b) for a,b in d.items()} for k,d in out.items()},open('numerics/more.json','w'),indent=1)
