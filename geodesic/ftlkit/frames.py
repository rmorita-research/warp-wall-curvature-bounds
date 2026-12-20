"""Observer frames, boosts and frame-component diagnostics.

A frame is a (D, D) array whose ROWS are contravariant vectors E_i^a, row 0 = u.
"""
from __future__ import annotations

import jax.numpy as jnp


def normalize(gm, u):
    return u / jnp.sqrt(jnp.abs(u @ gm @ u))


def frame_from_u(gm, u):
    """Orthonormal frame with e0 = u, Gram-Schmidt on coordinate axes 1..D-1."""
    D = gm.shape[0]
    u = normalize(gm, u)
    basis = [u]
    sgns = [-1.0] + [1.0] * (D - 1)
    for k in range(1, D):
        e = jnp.zeros(D).at[k].set(1.0)
        for b, s in zip(basis, sgns):
            e = e - s * (b @ gm @ e) * b
        e = e / jnp.sqrt(jnp.abs(e @ gm @ e))
        basis.append(e)
    return jnp.stack(basis)


def adm_frame(n, spatial_scale=None):
    """Eulerian frame (n, e_i) for metrics whose spatial metric is psi^4 delta:
    e_i = d_i / psi^2.  spatial_scale = psi^2 (default 1)."""
    D = n.shape[0]
    s = 1.0 if spatial_scale is None else spatial_scale
    es = jnp.concatenate([jnp.zeros((D - 1, 1)), jnp.eye(D - 1) / s], axis=1)
    return jnp.concatenate([n[None], es], axis=0)


def boost(E, k: int, zeta):
    """Boost frame E with rapidity zeta in the (e0, e_k) plane (zeta<0 = -e_k)."""
    ch, sh = jnp.cosh(zeta), jnp.sinh(zeta)
    u = ch * E[0] + sh * E[k]
    ek = sh * E[0] + ch * E[k]
    return E.at[0].set(u).at[k].set(ek)


def boosted_family(E, zetas=(0.5, 1.0, 1.5), axes=(1, 2)):
    """E plus boosts along +-e_k for each zeta. Order matches path3 boosted_frames:
    for zeta: for (+e1, -e1, +e2, -e2)."""
    out = [E]
    for z in zetas:
        for k in axes:
            for s in (1.0, -1.0):
                out.append(boost(E, k, s * z))
    # path3 order is (+x,-x,+y,-y) per zeta: already the case for axes=(1,2)
    return jnp.stack(out)


def components(T, E):
    """Rank-2 or rank-4 tensor (all indices down) in frame E."""
    if T.ndim == 2:
        return jnp.einsum("ab,ia,jb->ij", T, E, E)
    return jnp.einsum("abcd,ia,jb,kc,ld->ijkl", T, E, E, E, E)


def energy_density(T, u):
    return u @ T @ u


def riemann_frame_norm(Rdn, E):
    """Euclidean norm of frame components |Riem|_E (observer-dependent)."""
    return jnp.sqrt(jnp.sum(components(Rdn, E) ** 2) + 1e-300)


def curvature_radius(Rdn, E, cap=None):
    """ell = |Riem|_E^{-1/2}, optionally capped (e.g. at system size)."""
    ell = riemann_frame_norm(Rdn, E) ** -0.5
    return ell if cap is None else jnp.minimum(ell, cap)


def eta(T, Rdn, E):
    """Negative-energy / curvature ratio eta_u = 8 pi max(-rho_u, 0) / |Riem|_E."""
    return 8 * jnp.pi * jnp.maximum(-energy_density(T, E[0]), 0.0) / riemann_frame_norm(Rdn, E)
