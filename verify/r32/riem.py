import numpy as np
def put(R,a,b,c,d,val):
    for (i,j,k,l),s in [((a,b,c,d),1),((b,a,c,d),-1),((a,b,d,c),-1),((b,a,d,c),1),((c,d,a,b),1),((d,c,a,b),-1),((c,d,b,a),-1),((d,c,b,a),1)]:
        R[i,j,k,l]=s*val
def riem(V,w,p,h,q,M):
    """frame 0=n,1=x,2=y,3=z; spatial arrays index 0=x,1=y,2=z. V=v/N,w=1-f,p=grad f,h=Hess f,q=grad N/N,M=Hess N/N"""
    R=np.zeros((4,4,4,4)); fx=p[0]; Nx=q[0]; pp=p[1]**2+p[2]**2
    put(R,0,1,0,1, M[0,0]+V**2*(w*h[0,0]-fx**2+0.25*pp)-V**2*w*fx*Nx)
    for a in (1,2):
        put(R,0,1,0,a+1, M[0,a]+V**2/2*(w*h[0,a]-2*fx*p[a]-w*p[a]*Nx))
        put(R,0,1,1,a+1, V/2*(h[0,a]+(p[a]*Nx-2*fx*q[a])))
        for b in (1,2):
            if b>=a: put(R,0,a+1,0,b+1, M[a,b]-0.75*V**2*p[a]*p[b])
            put(R,0,a+1,1,b+1, V/2*(h[a,b]-p[a]*q[b]))
            if b>=a: put(R,1,a+1,1,b+1, -0.25*V**2*p[a]*p[b])
    put(R,0,1,2,3, -V/2*(p[1]*q[2]-p[2]*q[1]))
    return R
rho=lambda R: np.sqrt((R**2).sum())
