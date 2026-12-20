"""KO corrections at the theorem-A point (equator, max -f') for Alcubierre-type R-Warp walls,
sampling tau0 = eps*ell_u(p) (compact sampler; Gaussian-equivalent t0 = 0.46 tau0).
Ricci and its 2nd/3rd frame derivatives are maximised over the diamond (radius tau0) around p.
Prints c1, c2, c3 and A_max = (24|a|+11|b|) for which the ambiguity term reaches 1."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
from ftlkit import metrics, frames
from ftlkit.geometry import curvature
for v in (0.5, 2.0, 5.0):
  for sig in (2.0, 8.0):
    prof = metrics.alcubierre_profile(1.0, sig); g = metrics.alcubierre(v, 1.0, sig)
    rs = np.linspace(0.3, 2.5, 4001); fp = np.gradient(np.asarray(prof(jnp.asarray(rs))), rs)
    r0 = rs[np.argmin(fp)]; X = jnp.array([0.0, 0.0, r0, 0.0])
    c = curvature(g, X); n = jnp.array([1.0, v * float(prof(r0)), 0, 0]); E0 = frames.adm_frame(n)
    for k, z in ((1, 0.0), (1, 0.25), (3, 0.25)):
        E = frames.boost(E0, k, z); ell = float(frames.riemann_frame_norm(c.riemann, E)) ** -0.5
        def Rf(Z): return jnp.einsum("ab,ia,jb->ij", curvature(g, Z).ricci, E, E)
        D2f = jax.jit(lambda Y: jnp.max(jnp.abs(jnp.einsum("abcd,ic,jd->abij", jax.jacfwd(jax.jacfwd(Rf))(Y), E, E))))
        D3f = jax.jit(lambda Y: jnp.max(jnp.abs(jnp.einsum("abcde,ic,jd,ke->abijk", jax.jacfwd(jax.jacfwd(jax.jacfwd(Rf)))(Y), E, E, E))))
        R0f = jax.jit(lambda Y: jnp.max(jnp.abs(Rf(Y))))
        for eps in (0.1, 0.3):
            tau0 = eps * ell; pts = [X] + [X + f * tau0 * E[a] for a in range(4) for f in (1.0, -1.0, 0.5, -0.5)]
            R0 = max(float(R0f(p)) for p in pts); R2 = max(float(D2f(p)) for p in pts); R3 = max(float(D3f(p)) for p in pts)
            t0 = 0.46 * tau0
            c1, c2, c3, ca = 0.70*R0*t0**2, 0.91*R2*t0**4, 1.86*R3*t0**5, 52.6*R2*t0**4
            print(f"v={v} sigma={sig} boost(axis{k},{z}) eps={eps}: ell={ell:.3g} c1={c1:.2e} c2={c2:.2e} c3={c3:.2e} A_max={1/ca:.3g}")
