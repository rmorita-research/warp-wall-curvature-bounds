# Compare pointwise rho(p) with the sampled average along the actual geodesic, at the Theorem A point,
# Alcubierre tanh profile, N=1. tau0 = eps * ell_u(p).
import sympy as sp, pickle, numpy as np
R,G=pickle.load(open('curvature/RG.pkl','rb'))
names=['N0','f0','v','p_x','p_y','p_z','h_xx','h_xy','h_xz','h_yy','h_yz','h_zz','q_x','q_y','q_z','m_xx','m_xy','m_xz','m_yy','m_yz','m_zz']
sy=[sp.Symbol(n,positive=True) if n in('N0','f0') else sp.Symbol(n,real=True) for n in names]
Rl=sp.lambdify(sy,sp.Array(R).tolist(),'numpy'); Gl=sp.lambdify(sy,G.tolist(),'numpy')
T=np.tanh; sech2=lambda a:1/np.cosh(a)**2
def prof(r,R0,s):
    D=2*T(s*R0)
    f=(T(s*(r+R0))-T(s*(r-R0)))/D
    fp=s*(sech2(s*(r+R0))-sech2(s*(r-R0)))/D
    fpp=s*s*(-2*T(s*(r+R0))*sech2(s*(r+R0))+2*T(s*(r-R0))*sech2(s*(r-R0)))/D
    return f,fp,fpp
def fields(X,v,R0,s):
    t,x,y,z=X; P=np.array([x-v*t,y,z]); r=max(np.linalg.norm(P),1e-9); n=P/r
    f,fp,fpp=prof(r,R0,s); grad=fp*n; H=fpp*np.outer(n,n)+fp/r*(np.eye(3)-np.outer(n,n))
    vals=dict(N0=1.,f0=f,v=v,p_x=grad[0],p_y=grad[1],p_z=grad[2],h_xx=H[0,0],h_xy=H[0,1],h_xz=H[0,2],h_yy=H[1,1],h_yz=H[1,2],h_zz=H[2,2],q_x=0,q_y=0,q_z=0,m_xx=0,m_xy=0,m_xz=0,m_yy=0,m_yz=0,m_zz=0)
    a=[vals[k] for k in names]
    return f,np.array(Gl(*a),float),np.array(Rl(*a),float)
def metric(X,v,R0,s):
    t,x,y,z=X; r=np.linalg.norm([x-v*t,y,z]); f=prof(r,R0,s)[0]; b=v*f
    g=np.diag([-1.+b*b,1,1,1]); g[0,1]=g[1,0]=-b; return g
def christ(X,v,R0,s,h=1e-5):
    g=metric(X,v,R0,s); gi=np.linalg.inv(g); dg=np.zeros((4,4,4))
    for c in range(4):
        e=np.zeros(4); e[c]=h; dg[:,:,c]=(metric(X+e,v,R0,s)-metric(X-e,v,R0,s))/(2*h)
    return 0.5*(np.einsum('ad,dbc->abc',gi,dg)+np.einsum('ad,dcb->abc',gi,dg)-np.einsum('ad,bcd->abc',gi,dg))
def frame_u(X,U,v,R0,s):  # coordinate velocity from frame components U=(U0,Ux,Uy,Uz)
    f=fields(X,v,R0,s)[0]; return np.array([U[0],U[1]+v*f*U[0],U[2],U[3]])
def to_frame(X,u,v,R0,s):
    f=fields(X,v,R0,s)[0]; return np.array([u[0],u[1]-v*f*u[0],u[2],u[3]])
def rho(X,u,v,R0,s):
    _,Gm,_=fields(X,v,R0,s); U=to_frame(X,u,v,R0,s); return -(U@Gm@U)  # = -G(u,u)  (sign: positive = negative energy)
def geod(X0,u0,tau,n,v,R0,s):
    def F(Y):
        Gm=christ(Y[:4],v,R0,s); return np.r_[Y[4:],-np.einsum('abc,b,c->a',Gm,Y[4:],Y[4:])]
    Y=np.r_[X0,u0]; h=tau/n; out=[Y.copy()]
    for _ in range(n):
        k1=F(Y);k2=F(Y+h/2*k1);k3=F(Y+h/2*k2);k4=F(Y+h*k3); Y=Y+h/6*(k1+2*k2+2*k3+k4); out.append(Y.copy())
    return out
def run(v,s,R0=1.0,eps=0.1,z=0.25):
    rr=np.linspace(0.5*R0,1.5*R0,20001); fp=prof(rr,R0,s)[1]; rs=rr[np.argmin(fp)]   # max of -f'
    X0=np.array([0.,0.,rs,0.])
    _,Gm,Rm=fields(X0,v,R0,s); Rn=np.sqrt((Rm**2).sum())
    res=[]
    for e in ([1,0,0],[-1,0,0],[0,0,1]):
        U=np.r_[np.cosh(z),np.sinh(z)*np.array(e,float)]
        u0=frame_u(X0,U,v,R0,s)
        ellu=np.exp(-2*z)/np.sqrt(Rn)     # lower bound used in the theorem
        tau0=eps*ellu; m=200
        fwd=geod(X0,u0,tau0,m,v,R0,s); bwd=geod(X0,-u0,tau0,m,v,R0,s)
        taus=np.linspace(0,tau0,m+1)
        rf=np.array([rho(Y[:4],Y[4:],v,R0,s) for Y in fwd]); rb=np.array([rho(Y[:4],-Y[4:],v,R0,s) for Y in bwd])
        g2=lambda t:(1-(t/tau0)**2)**8
        avg=(np.trapezoid(rf*g2(taus),taus)+np.trapezoid(rb*g2(taus),taus))/(2*np.trapezoid(g2(taus),taus))
        res.append((e,rf[0],avg))
    best=max(res,key=lambda q:q[1])
    return rs,best[1]/Rn,best[2]/best[1]
if __name__=='__main__':
  for v in [0.5,2,5]:
    for s in [2,8,32]:
        rs,eta,ratio=run(v,s)
        print('v=%g sigma*R=%g  eta_point=%.4f  sampled/pointwise=%.4f'%(v,s,eta,ratio),flush=True)
