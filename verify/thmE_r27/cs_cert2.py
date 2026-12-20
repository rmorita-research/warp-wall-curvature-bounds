import numpy as np
exec(open('verify/thmE_r27/cs_cert.py').read().split("print('check")[0])
target=0.2995; h=0.004   # want certified min >= target  -> C_s <= 1/target
def sph_grid(h):
    out=[]
    for t in np.arange(0,np.pi+h,h):
        n=max(1,int(np.ceil(2*np.pi*np.sin(t)/h)))
        for p in np.linspace(0,2*np.pi,n,endpoint=False):
            out.append([np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)])
    return np.array(out)
def dom(l): return (l[0]>=l[1]-1.5*h) and (l[1]>=l[2]-1.5*h) and l.sum()>=-2*h
G=[l for l in sph_grid(h) if dom(l)]
bad=[]; 
for l in G:
    if f(l)-np.sqrt(2)*h<target: bad.append(l)
print('coarse cells needing refinement:',len(bad))
h2=h/10; worst=9
for c in bad:
    # local tangent grid covering ball radius h around c
    a=np.cross(c,[1,0,0]); 
    if np.linalg.norm(a)<0.1: a=np.cross(c,[0,1,0])
    a/=np.linalg.norm(a); b=np.cross(c,a)
    for i in np.arange(-h,h+h2/2,h2):
        for j in np.arange(-h,h+h2/2,h2):
            l=c+i*a+j*b; l/=np.linalg.norm(l)
            worst=min(worst,f(l)-np.sqrt(2)*h2)
print('certified min over refined cells >=',worst,' => C_s <=',1/min(worst,target))
