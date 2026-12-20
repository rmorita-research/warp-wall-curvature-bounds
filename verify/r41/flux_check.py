# Review 21, N6 (Corollary 6, sphere cutoff): cutoff integrals -> sphere fluxes; harmonic exterior -> monopole only.
# Usage: python flux_check.py   (prints fluxes, cutoff integrals and the thin-shell constants quoted after Corollary 6)
import numpy as np, sympy as sp
x,y,z=sp.symbols('x y z',real=True); r=sp.sqrt(x*x+y*y+z*z)
c=-0.37
N_h = 1 + c/r + 0.8*x/r**3 + 0.5*(3*z*z-r*r)/r**5 + 0.3*(x*y*z)/r**7 + 0.2*(x**3-3*x*y*y)/r**7
N_nh = 1 + 0.4*sp.exp(-(r-1.2)**2) + 0.3*x*z*sp.exp(-r) + 0.25*x*x*sp.exp(-r*r) + 0.2*y*y*sp.exp(-r)   # non-harmonic, anisotropic (x^2, y^2 terms give nonzero fluxes)
def grads(N):
    g=[sp.lambdify((x,y,z),sp.diff(N,v),'numpy') for v in (x,y,z)]
    return g
mu,wmu=np.polynomial.legendre.leggauss(80); ph=np.linspace(0,2*np.pi,161)[:-1]; wph=2*np.pi/160
M,P=np.meshgrid(mu,ph,indexing='ij'); W=np.outer(wmu,np.full(160,wph))
nx=np.sqrt(1-M**2)*np.cos(P); ny=np.sqrt(1-M**2)*np.sin(P); nz=M
def fluxes(g,R):
    X,Y,Z=R*nx,R*ny,R*nz; Nx,Ny,Nz=[gi(X,Y,Z) for gi in g]
    Fp=np.sum(W*(Ny*ny+Nz*nz))*R*R; Fx=np.sum(W*Nx*nx)*R*R; return Fp,Fx
def cutoff_integrals(g,R,eps,shape):
    # -int grad_perp chi . grad_perp N,  -int N_x d_x chi  for radial chi on [R, R(1+eps)]
    rr,wr=np.polynomial.legendre.leggauss(40); rr=R+(rr+1)/2*R*eps; wr=wr*R*eps/2
    s=(rr-R)/(R*eps)
    dchi={'lin':-np.ones_like(s),'cos':-np.pi/2*np.sin(np.pi*s),'smooth':-6*s*(1-s)}[shape]/(R*eps)
    I1=I2=0.0
    for ri,wi,di in zip(rr,wr,dchi):
        Fp,Fx=fluxes(g,ri); I1+=-wi*di*Fp; I2+=-wi*di*Fx
    return I1,I2
gh=grads(N_h); gn=grads(N_nh)
for R in (2.0,5.0):
    Fp,Fx=fluxes(gh,R); print('harmonic R=%g  F_perp=%.12f (=-8pi c/3=%.12f)  F_x=%.12f (=-4pi c/3=%.12f)'%(R,Fp,-8*np.pi*c/3,Fx,-4*np.pi*c/3))
    for sh in ('lin','cos','smooth'):
        for eps in (0.5,0.01):
            print('   cutoff',sh,eps,cutoff_integrals(gh,R,eps,sh))
R=1.5; Fp,Fx=fluxes(gn,R); print('non-harmonic anisotropic R=1.5 fluxes',Fp,Fx)
Fps,Fxs=fluxes(grads(1+0.4*sp.exp(-(r-1.2)**2)),R); print('   (spherical part alone:',Fps,Fxs,')')
for eps in (1e-2,1e-4,1e-6):
    I1,I2=cutoff_integrals(gn,R,eps,'lin'); print('   cutoff lin eps=%g'%eps,I1,I2,' rel diff %.2e %.2e'%(abs(I1/Fp-1),abs(I2/Fx-1)))
# spherical case check: F_perp=(8pi/3) r^2 N'(r)
Ns=1+0.4*sp.exp(-(r-1.2)**2); gs=grads(Ns)
rr=sp.symbols('rr',positive=True); dN=float(sp.diff(1+0.4*sp.exp(-(rr-1.2)**2),rr).subs(rr,1.5))
print('spherical: F=',fluxes(gs,1.5),' formula',8*np.pi/3*1.5**2*dN,4*np.pi/3*1.5**2*dN)
# thin-shell constants
print('kappa_perp sphere: R2 = 8 pi v R -> X >= 8pi vR/d_F, coeff', 8*np.pi/74.2)
aF=4+9*np.sqrt(2)+5.5*np.sqrt(2)*np.tanh(0.5*np.log(1.153)); K8=3125/27; cF=18.63
print('a_F',aF,'4aF 8pi/3',4*aF*8*np.pi/3,'rel penalty coeff', 4*aF*8*np.pi/3/(8*np.pi/74.2)/(cF*K8))
lP=1.616255e-35; R1=1/lP; cmax=2*np.sqrt(6)*990**2/(2*R1)
print('|c| bound r0=2R1, R1=1m:',cmax, ' rel penalty (R=R1):', 4*aF*8*np.pi/3/(8*np.pi/74.2)/(cF*K8)*cmax/R1)
