import sympy as sp, itertools, pickle
Rf=pickle.load(open('curvature/Rf.pkl','rb'))
def full(Rf):
    R=sp.MutableDenseNDimArray.zeros(4,4,4,4)
    for A,B,C,D in itertools.product(range(4),repeat=4):
        if A<B and C<D and (A,B)<=(C,D):
            val=Rf[A,B,C,D]
            for (a,b,s1) in [(A,B,1),(B,A,-1)]:
                for (c,d,s2) in [(C,D,1),(D,C,-1)]:
                    R[a,b,c,d]=s1*s2*val; R[c,d,a,b]=s1*s2*val
    return R
R=full(Rf)
eta=[-1,1,1,1]
Ric=sp.zeros(4)
for b,d in itertools.product(range(4),repeat=2):
    Ric[b,d]=sp.simplify(sum(eta[a]*R[a,b,a,d] for a in range(4)))
Rs=sp.simplify(sum(eta[a]*Ric[a,a] for a in range(4)))
G=sp.zeros(4)
for a,b in itertools.product(range(4),repeat=2):
    G[a,b]=sp.factor(Ric[a,b]-sp.Rational(1,2)*(eta[a] if a==b else 0)*Rs)
pickle.dump((R,G),open('curvature/RG.pkl','wb'))
nm='nxyz'
for a in range(4):
    for b in range(a,4):
        print('G_'+nm[a]+nm[b],'=',G[a,b])
