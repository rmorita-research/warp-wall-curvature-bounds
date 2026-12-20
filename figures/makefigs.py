# Figures for warpwall.tex. Fig 1: Lambda vs lapse amplitude (numerics, v=2) with proved bounds.
# Fig 2: proved upper bounds on Lambda vs v (Theorems A, C, D) and numerical optima.
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'font.family':'serif','axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,
                     'axes.spines.top':False,'axes.spines.right':False})
BLUE,ORANGE,AQUA,INK,GREY='#257de0','#f47230','#00b894','#191919','#666666'
d=json.load(open('figures/figdata.json'))
W,H=3.4,2.5
# Numerical values: Lambda_pt = eps^-2 sqrt(8 pi K / eta_sel) at the selected pairs of the finite search (sample maxima, not the supremum eta_tilde;
# review 31), with the theorems' e^{-8 zeta} penalty (runs.json, more.json; code numerics/lam.py). Theorem curves use the guaranteed lower bounds on eta_tilde.
L0=np.sqrt(8*np.pi*459/(112*np.pi**2))/0.01
r1=json.load(open('numerics/runs.json')); r2=json.load(open('numerics/more.json'))
lp=lambda e:L0/np.sqrt(e)
rE=json.load(open('figures/even.json'))  # lapse runs with the smooth (even) lapse N=1+A[e^{-(r-1)^2/.09}+e^{-(r+1)^2/.09}]
from scipy.integrate import quad
K8=3125/27; cF=18.63; dF=74.2
def RX(A,v,s=8.0):  # R/X of Theorem 5 for the spherical Alcubierre wall with spherical lapse (kappa_perp=sqrt2/r)
    fp=lambda r:-s/(2*np.tanh(s))*(1/np.cosh(s*(r+1))**2-1/np.cosh(s*(r-1))**2)
    N=lambda r:1+A*(np.exp(-(r-1)**2/0.09)+np.exp(-(r+1)**2/0.09))
    X=8*np.pi/3*v*v*quad(lambda r:r*r*fp(r)**2/N(r),0,4,points=[1],limit=400)[0]
    R=8*np.pi*v*quad(lambda r:r*abs(fp(r)),0,4,points=[1],limit=400)[0]
    return R/X
lamF=lambda A,v:L0*np.sqrt(cF*K8+4*max(RX(A,v)-dF,0))
# ---------- Fig 1
A=np.array([0,1,3,10,30,100,300])
E=[r1['lapse A=0']['eta_tilde']]+[rE['even A=%g v=2'%a]['eta_tilde'] for a in A[1:]]
L=lp(np.array(E))
fig,ax=plt.subplots(figsize=(W,H))
ax.plot(A,L,'-o',color=INK,lw=1.5,ms=5,mec='white',mew=1,zorder=3)
ax.axhline(1.62e4,color=ORANGE,lw=1.5); ax.text(0.03,1.62e4*1.25,r'Thm. 5 bound (spherical $N$)',color=INK,fontsize=8)
Ag=np.concatenate([[0],np.geomspace(0.1,400,80)]); ax.plot(Ag,[lamF(a,2) for a in Ag],color=AQUA,lw=1.5,ls='--'); ax.text(0.03,1.51e4*0.78,r'Thm. 1 bound (any $N$)',color=INK,fontsize=8,va='top')
print('F bound A=300,v=2:',lamF(300,2),' A=100,v=0.5:',lamF(100,0.5),' RX(0,0.05)',RX(0,0.05))
ax.set_xscale('symlog',linthresh=1); ax.set_yscale('log'); ax.set_xlim(-0.1,400); ax.set_ylim(3e2,6e4)
ax.set_xlabel(r'lapse amplitude $A$'); ax.set_ylabel(r'$\Lambda=\varepsilon^{-2}\sqrt{8\pi K/\eta}$')
ax.text(20,L[3]*0.55,'Alcubierre wall + lapse\nbump, $v=2$',color=INK,fontsize=8,ha='center',va='top')
ax.grid(axis='y',color='#dddddd',lw=0.5); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig('figures/fig1.pdf'); fig.savefig('figures/fig1.png',dpi=200)
# ---------- Fig 2
fig,ax=plt.subplots(figsize=(W,H))
v=np.geomspace(0.05,10,50)
ax.plot(v,np.full_like(v,d['A']),color=BLUE,lw=1.5)
ax.plot(d['vC'],d['C'],color=ORANGE,lw=1.5)
ax.plot(v,np.full_like(v,1.51e4),color=AQUA,lw=1.5,ls='--')
ax.text(0.06,d['A']*0.62,r'Thm. 2: spherical $f$, $N=1$',fontsize=8,color=INK)
ax.text(0.075,2.6e5,r'Thm. 5: + spherical $N$ (monotone $f$)',fontsize=8,color=INK)
ax.text(1.2,1.2e5,r'Thm. 1: thin wall, any $N$',fontsize=8,color=INK,va='center'); ax.annotate('',xy=(6,1.6e4),xytext=(4,1.0e5),arrowprops=dict(arrowstyle='-',color=GREY,lw=0.6))
rD=json.load(open('verify/r44/table_diamond.json'))   # best pair satisfying the diamond condition (differs from the maximum only at v=0.1)
va=[0.1,0.5,1,2,5,10]; ea=[rD['alc v=0.1']['eta_pass'],r1['alc v=0.5']['eta_tilde'],r2['alc v=1']['eta_tilde'],r1['alc v=2']['eta_tilde'],r1['alc v=5']['eta_tilde'],r2['alc v=10']['eta_tilde']]
ax.plot(va,lp(np.array(ea)),'-o',color=INK,ms=4,lw=1,mec='white',mew=1); ax.text(0.12,lp(ea[0])*0.55,'Alcubierre, $N=1$',fontsize=8,color=INK,va='top')
vl=[0.5,2,5]; el=[rE['even A=100 v=0.5']['eta_tilde'],rE['even A=100 v=2']['eta_tilde'],rE['even A=100 v=5']['eta_tilde']]
ax.plot(vl,lp(np.array(el)),'-^',color=INK,ms=5,lw=1,mec='white',mew=1); ax.text(0.45,lp(el[0])*0.6,'+ lapse bump $A=100$',fontsize=8,color=INK,va='top')
ax.plot([0.5],[lamF(100,0.5)],marker='_',ms=9,mew=1.5,color=AQUA,ls='none')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.05,12); ax.set_ylim(3e2,6e5)
ax.set_xlabel(r'bubble speed $v$'); ax.set_ylabel(r'$\Lambda=\varepsilon^{-2}\sqrt{8\pi K/\eta}$')
ax.grid(axis='y',color='#dddddd',lw=0.5); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig('figures/fig2.pdf'); fig.savefig('figures/fig2.png',dpi=200)
print('ok')
