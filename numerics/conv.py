import sys; sys.path.insert(0,'numerics')
from lam import *
r=sp.sqrt(x**2+y**2+z**2)
F=lambda u,sig=8:(sp.tanh(sig*(u+1))-sp.tanh(sig*(u-1)))/(2*sp.tanh(sig))
xs=np.linspace(-1.6,1.6,513); ys=np.linspace(0.001,1.6,257); X,Y=np.meshgrid(xs,ys)
print('ripple8',analyze(F(r+1*sp.sin(8*x)),sp.Integer(1),2,X,Y),flush=True)
print('lapse100',analyze(F(r),1+100*sp.exp(-(r-1)**2/sp.Float(0.09)),2,X,Y),flush=True)
a=0.05; re_=sp.sqrt((x/a)**2+y**2+z**2); X2,Y2=np.meshgrid(np.linspace(-1.6*a,1.6*a,513),ys)
print('oblate',analyze(F(re_),sp.Integer(1),2,X2,Y2),flush=True)
