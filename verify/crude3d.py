# Independent re-derivation of the pointwise constants for the 3D lapse theorem
import sympy as sp, pickle, itertools, numpy as np
R,G=pickle.load(open('curvature/RG.pkl','rb'))
N0=sp.Symbol('N0',positive=True); f0=sp.Symbol('f0',positive=True); v=sp.Symbol('v',real=True)
V,w=sp.symbols('V w',positive=True)
def groups(expr):
    e=sp.expand(sp.expand(expr).subs(f0,1-w).subs(v,V*N0))
    out={}
    for t in sp.Add.make_args(e):
        names={str(s) for s in t.free_symbols}
        c=t
        # strip: replace every symbol by 1 to get numeric coefficient magnitude, after accounting N0 powers
        hs=[n for n in names if n.startswith('h_')]; ms=[n for n in names if n.startswith('m_')]
        qs=[n for n in names if n.startswith('q_')]; ps=[n for n in names if n.startswith('p_')]
        # expected N0 power: each q carries 1/N0, each m carries 1/N0; V carries none
        # verify scaling: t should be const * V^a * w^b * monomial * N0^(-(len q + len m))
        expo=sp.powsimp(t).as_powers_dict().get(N0,0)
        assert expo==-(len(qs)+len(ms)), (t,expo)
        coef=abs(float(t.subs({s:1 for s in t.free_symbols})))
        if ms: assert not hs and not ps; g='M'
        elif hs and 'w' in names: assert len(hs)==1 and not qs; g='Ew'
        elif hs:
            assert len(hs)==1 and not qs and not ps
            g={'h_xy':'Bx','h_xz':'Bx','h_yz':'BT','h_yy':'BDT','h_zz':'BDT'}[hs[0]]
        elif qs and 'w' in names: g='EwNP'
        elif qs: g='BNP'
        else: assert 1<=len(ps)<=2; g='PP'
        out[g]=out.get(g,0)+coef
    return out
tot={}
for A,B,C,D in itertools.product(range(4),repeat=4):
    if A<B and C<D and (A,B)<=(C,D) and R[A,B,C,D]!=0:
        mult=4 if (A,B)==(C,D) else 8
        for g,cf in groups(R[A,B,C,D]).items():
            if g=='BDT':
                tot['BD']=tot.get('BD',0)+mult**.5*cf/2; tot['BT']=tot.get('BT',0)+mult**.5*cf/2**.5
            elif g=='BT': tot['BT']=tot.get('BT',0)+mult**.5*cf/2**.5
            else: tot[g]=tot.get(g,0)+mult**.5*cf
print('rho <=',{k:round(x,3) for k,x in sorted(tot.items())})
gt={}
for i in (1,2,3):
    for j in (1,2,3):
        e=sp.expand(G[i,j]); e=sum(t for t in sp.Add.make_args(e) if not any(str(s).startswith('m_') for s in t.free_symbols))
        if e==0: continue
        for g,cf in groups(e).items(): gt[g]=gt.get(g,0)+cf
print('sum|G^fc_ij| <=',{k:round(x,3) for k,x in sorted(gt.items())})
pickle.dump((tot,gt),open('verify/crude3d.pkl','wb'))
# E9 check
E9=[np.eye(3)[i] for i in range(3)]+[(np.eye(3)[i]+s*np.eye(3)[j])/np.sqrt(2) for i in range(3) for j in range(i+1,3) for s in (1,-1)]
rng=np.random.default_rng(0); worst=0
for _ in range(200000):
    m=rng.normal(size=(3,3)); m=m+m.T
    if rng.random()<0.3: m=np.diag(rng.normal(size=3))
    s=[np.trace(m)-e@m@e for e in E9]
    worst=max(worst,np.linalg.norm(m)/sum(abs(x) for x in s))
print('max |m|_F / sum_E9 |s_e| =',worst,'(claimed <= 1.5)')
