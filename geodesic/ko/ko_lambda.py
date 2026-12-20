"""Re-evaluate path-3 Lambda with the Kontou-Olum (1410.0665) curved-spacetime QEI.
For each worldline sample (observer, s, centre) in descending order of Q, bound the Ricci
tensor and its 2nd/3rd frame derivatives over the causal diamond of the sampled segment and
compute the KO relative correction c = 0.70 R t0^2 + 0.91 R'' t0^4 + 1.86 R''' t0^5 (+ ambiguity
52.6 A R'' t0^4, A = 24|a|+11|b|), t0 = 0.46 s.
  Q_eff = Q / (1 + c)  if c <= CMAX (first-order regime), sample discarded otherwise.
Lambda_KO = ell_min / sqrt(max Q_eff). Stops once the remaining raw Q < best Q_eff.
usage: python3 ko_lambda.py <case> [A] [CMAX]   cases used in the paper: bump2 (Lambda 9.27 -> 9.35), alc2 (sigma=8 tanh wall, 1.13 -> 3.45)"""
import sys, json, time, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
from ftlkit import pipeline, metrics, frames, qei
from ftlkit.geometry import curvature
from ftlkit.models import path3_bump as P3

case = sys.argv[1]; A = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
CMAX = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
eps = 0.1
if case.startswith("alc"):
    v = float(case[3:]); g = metrics.alcubierre(v=v, R=1.0, sigma=8.0)
elif case.startswith("bump"):
    v = float(case[4:]); g, _ = P3.metric_fn(P3.init_params(), v)
elif case.startswith("opt") and not case.startswith("optlapse"):
    v = 2.0; g, _ = P3.metric_fn(P3.load_params(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "res_rwarp_v2.0_s0.pkl")), v)
elif case.startswith("lapse") or case.startswith("optlapse"):
    # path-3 rounds 8/9: f = tanh wall (R0=2), lapse N = 1 + sum A exp(-((r-c)/s)^2), v=2
    import pickle
    v, R0 = 2.0, 2.0
    if case.startswith("lapse"):
        W, As, cs, ss = 0.3, [float(case[5:])], [R0], [0.6]
    else:
        q = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", f"optlapse_s{case[8:]}.pkl"), "rb"))  # optimized-lapse parameters; not bundled and not used in the paper
        W = 0.3 * np.exp(q["lw"]); As = np.exp(q["la"]); cs = R0 + 1.5 * np.tanh(q["c"]); ss = 0.6 * np.exp(q["ls"])
    As, cs, ss = (jnp.asarray(np.asarray(z, float)) for z in (As, cs, ss))
    def g(X):
        t, x, y, z = X; r = jnp.sqrt((x - v * t) ** 2 + y**2 + z**2 + 1e-30)
        f = 0.5 * (1 - jnp.tanh((r - R0) / W)); N = 1 + jnp.sum(As * jnp.exp(-((r - cs) / ss) ** 2))
        b = jnp.array([-v * f, 0.0, 0.0])
        return jnp.concatenate([jnp.concatenate([(-N**2 + b @ b)[None], b])[None], jnp.concatenate([b[:, None], jnp.eye(3)], 1)], 0)
y0s = np.linspace(0.0, 4.4, 12)
vel = np.array([[0., 0.], [0.5, 0], [-0.5, 0], [0.9, 0], [-0.9, 0], [0, 0.5], [0.7, 0.6], [-0.7, 0.6]])
X0s, V = pipeline.observer_grid(vel, y0s)
r = jax.jit(lambda a, b: pipeline.observer_qei(g, a, b, eps=eps))(X0s, V)
Q = np.asarray(r.Q); lmin = float(r.ell_min); tauall = np.asarray(r.tau); Xall = np.asarray(r.X)

@jax.jit
def derivs(Y, E):
    Rf = lambda Z: jnp.einsum("ab,ia,jb->ij", curvature(g, Z).ricci, E, E)
    D2 = jnp.einsum("abcd,ic,jd->abij", jax.jacfwd(jax.jacfwd(Rf))(Y), E, E)
    D3 = jnp.einsum("abcde,ic,jd,ke->abijk", jax.jacfwd(jax.jacfwd(jax.jacfwd(Rf)))(Y), E, E, E)
    return jnp.array([jnp.max(jnp.abs(Rf(Y))), jnp.max(jnp.abs(D2)), jnp.max(jnp.abs(D3))])
metric_at = jax.jit(lambda Y: curvature(g, Y).g)

def corr(i, js, jc):
    tau, X = tauall[i], Xall[i]; s = float(qei.SCALES[js]); tc = np.linspace(tau[0], tau[-1], 400)[jc]
    sel = np.where(np.abs(tau - tc) <= s)[0]; U = np.gradient(X, tau, axis=0)
    Rm = np.zeros(3)
    for k in sel[np.linspace(0, len(sel) - 1, min(7, len(sel))).astype(int)]:
        E = frames.frame_from_u(metric_at(jnp.asarray(X[k])), jnp.asarray(U[k]))
        rad = s - abs(tau[k] - tc)   # spatial half-width of the causal diamond at this time
        offs = [np.zeros(4)] + [f * rad * np.asarray(E[a]) for a in (1, 2, 3) for f in (0.5, -0.5, 0.95, -0.95)]
        for o in offs:
            Rm = np.maximum(Rm, np.asarray(derivs(jnp.asarray(X[k] + o), E)))
    t0 = 0.46 * s
    return 0.70 * Rm[0] * t0**2 + (0.91 + 52.6 * A) * Rm[1] * t0**4 + 1.86 * Rm[2] * t0**5, s

order = np.argsort(Q, axis=None)[::-1]
best, nchk, t = 0.0, 0, time.time()
seen = {}
for flat in order:
    q = Q.flat[flat]
    if q <= best or q == 0: break
    i, js, jc = np.unravel_index(flat, Q.shape)
    key = (i, js, jc // 4)   # neighbouring centres share the diamond test
    if key not in seen:
        seen[key] = corr(i, js, jc); nchk += 1
    c, s = seen[key]
    if c <= CMAX: best = max(best, q / (1 + c))
    if nchk > 3000: print("check budget hit"); break
L0 = float(r.Lambda); L1 = lmin / np.sqrt(best)
print(json.dumps(dict(case=case, A=A, CMAX=CMAX, Lambda_flat=L0, Lambda_KO=L1, ratio=L1 / L0, checks=nchk, sec=round(time.time() - t))))
