"""ANEC along complete null geodesics of the Alcubierre/R-Warp metric.
Classical nonminimal scalar with x=8*pi*xi*phi^2<1 everywhere obeys ANEC (Fliss et al. 2309.10848),
so a negative integral here means: such a scalar (plus NEC matter) cannot source this metric.
usage: python anec_scan.py v sigma"""
import sys, json, os
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ftlkit import metrics, geodesics, curvature

v = float(sys.argv[1]); sig = float(sys.argv[2])
g = metrics.alcubierre(v=v, R=1.0, sigma=sig)
dl, nst = 0.002, 6000

@jax.jit
def ray(X0, n3):
    k0 = geodesics.null_k0(g, X0, n3)
    X, K = geodesics.integrate(g, X0, k0, dl, nst, 1)
    G = jax.vmap(lambda x, k: k @ curvature(g, x).einstein @ k)(X, K)
    rs = jnp.sqrt((X[:, 1] - v * X[:, 0])**2 + X[:, 2]**2 + X[:, 3]**2)
    pos = jnp.trapezoid(jnp.maximum(G, 0), dx=dl); neg = jnp.trapezoid(jnp.minimum(G, 0), dx=dl)
    return jnp.trapezoid(G, dx=dl), pos, neg, rs[-1], jnp.min(rs), K[-1, 0] / k0[0]

out = []
x0 = 3.0
for th in np.linspace(0, 0.95 * np.pi / 2, 12):          # angle from -x axis
    for b in np.linspace(0.0, 1.6, 17):
        n3 = jnp.array([-np.cos(th), np.sin(th), 0.0])
        # start so the straight line passes at distance b from bubble centre (at t=0, flat-space estimate)
        X0 = jnp.array([0.0, x0, -x0 * np.tan(th) * 0 + b / max(np.cos(th), 1e-3) if th < 1e-9 else b / np.cos(th) - x0 * np.tan(th), 0.0])
        I, p, n, rend, rmin, red = [float(a) for a in ray(X0, n3)]
        out.append(dict(th=float(th), b=float(b), anec=I / (8*np.pi), pos=p/(8*np.pi), neg=n/(8*np.pi), rend=rend, rmin=rmin, kt_ratio=red))
ok = [o for o in out if o["rend"] > 3.0]
m = min(ok, key=lambda o: o["anec"])
print(f"v={v} sigma={sig}: complete rays {len(ok)}/{len(out)}; min ANEC (G/8pi, k^t=1 start) = {m['anec']:.4g} at th={m['th']:.3f} b={m['b']:.2f} (neg part {m['neg']:.3g}, pos {m['pos']:.3g}, rmin {m['rmin']:.2f})")
print("fraction with ANEC<0:", sum(o['anec'] < -1e-6*max(1e-12,abs(o['neg'])) for o in ok)/len(ok))
json.dump(out, open(f"anec_v{v}_s{sig}.json", "w"))
