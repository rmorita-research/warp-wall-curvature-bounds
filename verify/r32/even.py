import sys; sys.path.insert(0,'numerics')
from lam import *
import json
r=sp.sqrt(x**2+y**2+z**2)
def F(r,sig=8): return (sp.tanh(sig*(r+1))-sp.tanh(sig*(r-1)))/(2*sp.tanh(sig))
xs=np.linspace(-1.6,1.6,321); ys=np.linspace(0.002,1.6,161); X,Y=np.meshgrid(xs,ys)
out={}
for A,v in [(10,2),(100,2),(300,2),(100,0.5),(100,5)]:
    Ne=1+A*(sp.exp(-(r-1)**2/sp.Float(0.09))+sp.exp(-(r+1)**2/sp.Float(0.09)))
    out['even A=%g v=%g'%(A,v)]=analyze(F(r),Ne,v,X,Y); print(A,v,out['even A=%g v=%g'%(A,v)],flush=True)
json.dump(out,open('figures/even.json','w'),indent=1)
