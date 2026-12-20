# sup eta for spherical Alcubierre wall, N=1, all points in meridian plane, boosts in 26 directions
import sympy as sp, pickle, numpy as np, itertools
R,G=pickle.load(open('curvature/RG.pkl','rb'))
names=['N0','f0','v','p_x','p_y','p_z','h_xx','h_xy','h_xz','h_yy','h_yz','h_zz','q_x','q_y','q_z','m_xx','m_xy','m_xz','m_yy','m_yz','m_zz']
sy=[sp.Symbol(n,positive=True) if n in('N0','f0') else sp.Symbol(n,real=True) for n in names]
Rl=sp.lambdify(sy,sp.Array(R).tolist(),'numpy'); Gl=sp.lambdify(sy,G.tolist(),'numpy')
def prof(r,R0=1.,s=8.):
    T=np.tanh; f=(T(s*(r+R0))-T(s*(r-R0)))/(2*T(s*R0))
    sech2=lambda a:1/np.cosh(a)**2
    fp=s*(sech2(s*(r+R0))-sech2(s*(r-R0)))/(2*T(s*R0))
    fpp=s*s*(-2*T(s*(r+R0))*sech2(s*(r+R0))+2*T(s*(r-R0))*sech2(s*(r-R0)))/(2*T(s*R0))
    return f,fp,fpp
dirs=[np.array(d,float)/np.linalg.norm(d) for d in itertools.product([-1,0,1],repeat=3) if any(d)]
zs=np.linspace(0.02,2,60)
def run(v,p):
    best=0; bestE=0
    for th in np.linspace(0,np.pi,61):
        for r in np.linspace(0.3,2.0,120):
            X=np.array([r*np.cos(th),r*np.sin(th),0.])
            f,fp,fpp=prof(r); n=X/r
            grad=fp*n; H=fpp*np.outer(n,n)+fp/r*(np.eye(3)-np.outer(n,n))
            vals=dict(N0=1.,f0=f,v=v,p_x=grad[0],p_y=grad[1],p_z=grad[2],h_xx=H[0,0],h_xy=H[0,1],h_xz=H[0,2],h_yy=H[1,1],h_yz=H[1,2],h_zz=H[2,2],q_x=0,q_y=0,q_z=0,m_xx=0,m_xy=0,m_xz=0,m_yy=0,m_yz=0,m_zz=0)
            a=[vals[k] for k in names]
            Rm=np.array(Rl(*a),float); Gm=np.array(Gl(*a),float); Rn=np.sqrt((Rm**2).sum())
            if Rn<1e-8: continue
            bestE=max(bestE,-Gm[0,0]/Rn)
            for d in dirs:
                U=np.zeros((len(zs),4)); U[:,0]=np.cosh(zs); U[:,1:]=np.sinh(zs)[:,None]*d
                val=-np.einsum('ia,ab,ib->i',U,Gm,U)*np.exp(-p*zs)/Rn
                best=max(best,val.max())
    return bestE,best
for v in [0.5,2,5]:
    print(v, 'Euler eta=%.3f  boosted eta(e^-4z)=%.3f eta(e^-8z)=%.3f'%(run(v,4)[0],run(v,4)[1],run(v,8)[1]))
