# check analytic C_s' = sqrt(153)/2 >= ||M||_F/<|tr M - eMe|> on random symmetric M
import numpy as np
exec(open('verify/thmD_r25/cs_ind.py').read().split('# scan')[0])
rng=np.random.default_rng(0); worst=0
for _ in range(20000):
    l=rng.normal(size=3); worst=max(worst,ratio(l))
print('max sampled ratio',worst,' analytic',np.sqrt(153)/2)
