# Independent check of the round-25 pointwise inequality (2') using my own SymPy curvature (RG.pkl).
import sympy as sp, pickle, numpy as np, sys
R,G=pickle.load(open('curvature/RG.pkl','rb'))
names=['N0','f0','v','p_x','p_y','p_z','h_xx','h_xy','h_xz','h_yy','h_yz','h_zz','q_x','q_y','q_z','m_xx','m_xy','m_xz','m_yy','m_yz','m_zz']
sy=[sp.Symbol(n,positive=True) if n in('N0','f0') else sp.Symbol(n,real=True) for n in names]
Rl=sp.lambdify(sy,sp.Array(R).tolist(),'numpy'); Gl=sp.lambdify(sy,G.tolist(),'numpy')
def ev(N,F,v,p,h,q,m):
    a=[N,F,v,*p,h[0,0],h[0,1],h[0,2],h[1,1],h[1,2],h[2,2],*q,m[0,0],m[0,1],m[0,2],m[1,1],m[1,2],m[2,2]]
    return np.array(Rl(*a),float),np.array(Gl(*a),float)
# mask: magnetic = exactly one (or three) zeros among the four indices
idx=np.indices((4,4,4,4)).reshape(4,-1).T
nz=(idx==0).sum(1); mag=(nz%2==1).reshape(4,4,4,4)
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 7)
mode=sys.argv[2] if len(sys.argv)>2 else 'general'
worst=0; Z=np.zeros(3); Z3=np.zeros((3,3))
for t in range(20000):
    n=rng.normal(size=3); n/=np.linalg.norm(n)
    W=10**rng.uniform(-3,0); a1=rng.uniform(0,2); a2=rng.normal()*rng.choice([0.1,1,10])
    # tangent basis
    t1=np.cross(n,rng.normal(size=3)); t1/=np.linalg.norm(t1); t2=np.cross(n,t1)
    if mode=='sphere':
        r=10**rng.uniform(-1,1); k1=k2=-1/r; kt=1/r   # Hess s = -(1/r) P_tan  (s positive inside)
    else:
        kt=10**rng.uniform(-2,1)/1.0; k1,k2=rng.uniform(-kt,kt,2)
    Hs=k1*np.outer(t1,t1)+k2*np.outer(t2,t2)
    p=a1/W*n*(-1); h=a2/W**2*np.outer(n,n)+(-a1)/W*Hs*(-1)  # f=phi(s/W): grad f=phi' n/W ; take p=-a1 n/W as in ptest, h sign-consistent
    h=-(a2/W**2*np.outer(n,n)+a1/W*Hs)
    F=rng.uniform(0,1); w=1-F; N=10**rng.uniform(-1,1); v=10**rng.uniform(-1,1)
    q=rng.normal(size=3)*10**rng.uniform(-3,3)/W
    M=rng.normal(size=(3,3)); M=(M+M.T)*10**rng.uniform(-3,3)/W**2*rng.choice([0,1])
    Rm,Gm=ev(N,F,v,p,h,q,M); rho=np.linalg.norm(Rm)
    R0,_=ev(1.,F,1.,p,h,Z,Z3); xf=np.linalg.norm(R0[~mag])
    Gn=np.linalg.norm(Gm[0,1:]); P=np.linalg.norm(p); gN=np.linalg.norm(q)
    pv=np.sqrt(p[0]**2+(p[1]**2+p[2]**2)/2)
    tc=2*a1/W*kt if mode=='sphere' else np.sqrt(8)*kt*a1/W
    rhs=2*N*np.linalg.norm(M)+v**2*xf+2*v**2*w*abs(q[0])*pv/N+4*N**2*Gn+3*v*gN*P+v*N*tc
    worst=max(worst,N**2*rho/rhs)
print(mode,'max ratio',worst)
