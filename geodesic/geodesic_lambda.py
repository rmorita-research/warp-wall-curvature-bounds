"""Section VII, 'Geodesic observers': Lambda from actual geodesic observers and the Fewster-Eveson
inequality (sampling time tau0 <= eps * local curvature radius along each geodesic), v = 2,
8 initial velocities x 23 impact parameters.
  init: Alcubierre-type smooth wall (all bump weights zero)      -> paper 9.3 (9.267)
  opt : profile optimized against a local proxy (data/res_rwarp) -> paper 4.2 (4.165)
Also compares the per-velocity values with the original run (data/geo_fe_v2.0.pkl).
Needs jax (pip install "jax[cpu]"); about 1-2 minutes on a CPU."""
import os, sys, pickle, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax, jax.numpy as jnp, numpy as np
from ftlkit import pipeline
from ftlkit.models import path3_bump as P3
v = 2.0
y0s = np.linspace(0.0, 4.4, 23)
vel = np.array([[0., 0.], [0.5, 0], [-0.5, 0], [0.9, 0], [-0.9, 0], [0, 0.5], [0.7, 0.6], [-0.7, 0.6]])
X0s, V = pipeline.observer_grid(vel, y0s)
ref = pickle.load(open(os.path.join(HERE, 'data', 'geo_fe_v2.0.pkl'), 'rb'))
expect = {'init': 9.267, 'opt': 4.165}; ok = True
for name, p in [('init', P3.init_params()), ('opt', P3.load_params(os.path.join(HERE, 'data', 'res_rwarp_v2.0_s0.pkl')))]:
    t = time.time(); g, _ = P3.metric_fn(p, v)
    r = jax.jit(lambda X0s, V: pipeline.observer_qei(g, X0s, V))(X0s, V)
    Qobs = np.asarray(jnp.max(r.Q, axis=(1, 2))).reshape(len(vel), len(y0s))
    lobs = np.asarray(jnp.min(r.ell, axis=1)).reshape(len(vel), len(y0s))
    per_u = lobs.min(1)/np.sqrt(Qobs.max(1)); per_ref = ref[name]['lobs'].min(1)/np.sqrt(ref[name]['Qobs'].max(1))
    rel = np.max(np.abs(per_u/per_ref - 1)); L = float(r.Lambda)
    print('%s: Lambda = %.4f (paper %.3f); per-velocity max rel. diff vs original run = %.1e  [%.0f s]' % (name, L, expect[name], rel, time.time()-t))
    ok &= rel < 1e-6 and abs(L - expect[name]) < 5e-4
print('PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
