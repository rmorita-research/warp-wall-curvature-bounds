# Local (pointwise) Lambda and eta-tilde with the theorems' conventions: penalty e^{-8 zeta}, eps=0.1, C2=0.
import sympy as sp, numpy as np, pickle
Rs,Gs=pickle.load(open('curvature/RG.pkl','rb'))
names=['N0','f0','v','p_x','p_y','p_z','h_xx','h_xy','h_xz','h_yy','h_yz','h_zz','q_x','q_y','q_z','m_xx','m_xy','m_xz','m_yy','m_yz','m_zz']
sy=[sp.Symbol(n,positive=True) if n in('N0','f0') else sp.Symbol(n,real=True) for n in names]
Rl=sp.lambdify(sy,sp.Array(Rs).tolist(),'numpy'); Gl=sp.lambdify(sy,Gs.tolist(),'numpy')
x,y,z=sp.symbols('x y z',real=True)
LAM0=np.sqrt(8*np.pi*459/(112*np.pi**2))/0.01
def jets(expr):
    X=[x,y,z]; g=[sp.diff(expr,a) for a in X]; H=[[sp.diff(gi,a) for a in X] for gi in g]
    return sp.lambdify((x,y,z),[expr]+g+[H[0][0],H[0][1],H[0][2],H[1][1],H[1][2],H[2][2]],'numpy')
def fib(n):
    i=np.arange(n)+0.5; ph=np.arccos(1-2*i/n); th=np.pi*(1+5**0.5)*i
    return np.stack([np.cos(th)*np.sin(ph),np.sin(th)*np.sin(ph),np.cos(ph)],1)
DIRS=fib(400); Z=np.linspace(0,2.0,201)[1:]
def analyze(fexpr,Nexpr,v,X,Y,Zc=None,chunk=4000):
    jf=jets(fexpr); jN=jets(Nexpr)
    Xs=X.ravel(); Ys=Y.ravel(); Zs=np.zeros_like(Xs) if Zc is None else Zc.ravel()
    out_rho=[]; out_eta=[]; out_eul=[]
    for s in range(0,len(Xs),chunk):
        a=[np.broadcast_to(np.asarray(t,float),Xs[s:s+chunk].shape) for t in jf(Xs[s:s+chunk],Ys[s:s+chunk],Zs[s:s+chunk])]
        b=[np.broadcast_to(np.asarray(t,float),Xs[s:s+chunk].shape) for t in jN(Xs[s:s+chunk],Ys[s:s+chunk],Zs[s:s+chunk])]
        args=[b[0],a[0],np.full_like(a[0],v),*a[1:4],*a[4:10],*b[1:4],*b[4:10]]
        R=np.array([np.broadcast_to(np.asarray(t,float),a[0].shape) for t in np.array(Rl(*args),dtype=object).ravel()]).reshape(4,4,4,4,-1)
        G=np.array([[np.broadcast_to(np.asarray(t,float),a[0].shape) for t in row] for row in Gl(*args)])
        rho=np.sqrt((R**2).sum((0,1,2,3)))
        Gnn=G[0,0]; Gne=np.einsum('ei,ik->ek',DIRS,G[0,1:]); Gee=np.einsum('ei,ijk,ej->ek',DIRS,G[1:,1:],DIRS)
        best=np.maximum(-Gnn,0)  # zeta=0
        for zz in Z:
            c,sh=np.cosh(zz),np.sinh(zz)
            val=(-(c*c*Gnn)+2*c*sh*np.abs(Gne)-sh*sh*Gee).max(0)*np.exp(-8*zz)
            best=np.maximum(best,val)
        out_rho.append(rho); out_eta.append(best/np.maximum(rho,1e-300)); out_eul.append(np.maximum(-Gnn,0)/np.maximum(rho,1e-300))
    rho=np.concatenate(out_rho); eta=np.concatenate(out_eta); eul=np.concatenate(out_eul)
    ok=rho>1e-6*rho.max()
    lam=np.sqrt(rho[ok]/rho.max())*LAM0/np.sqrt(np.maximum(eta[ok],1e-300))
    return dict(eta_tilde=eta[ok].max(), eul_sup=eul[ok].max(), Lambda=lam.min(), rhomax=rho.max())
def alc(sig=8,R=1):
    r=sp.sqrt(x**2+y**2+z**2)
    return (sp.tanh(sig*(r+R))-sp.tanh(sig*(r-R)))/(2*sp.tanh(sig*R))
if __name__=='__main__':
    xs=np.linspace(-1.6,1.6,321); ys=np.linspace(0.002,1.6,161); X,Y=np.meshgrid(xs,ys)
    for v in [0.5,2,5]:
        print('Alcubierre v=',v,analyze(alc(),sp.Integer(1),v,X,Y))
