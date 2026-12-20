import numpy as np
exec(open('verify/thmD_r25/chain_ind.py').read().split("if __name__")[0])
for W in [0.3,0.01,0.001]:
    w=sphere(W, nt=64 if W<0.3 else 48)
    for Nm in [1.0,0.5]:
        print('sphere',W,Nm,' '.join('%.2e'%Hstar(v,Nm,w)[0] for v in [0.5,1,2,5]),flush=True)
