"""Cross-check against warpax (https://arxiv.org/abs/2602.18023).

warpax returns R^a_{bcd} (first index up); we compare after lowering.
"""
from __future__ import annotations

import jax.numpy as jnp

from .geometry import MetricFn, curvature


def available() -> bool:
    try:
        import warpax  # noqa: F401
        return True
    except ImportError:
        return False


def compare(g: MetricFn, X) -> dict:
    """Max abs differences between ftlkit and warpax curvature chains at X."""
    from warpax.geometry.geometry import compute_curvature_chain
    w = compute_curvature_chain(g, jnp.asarray(X, float))
    c = curvature(g, X)
    Rdn_w = jnp.einsum("ae,ebcd->abcd", w.metric, w.riemann)
    return dict(riemann=float(jnp.max(jnp.abs(Rdn_w - c.riemann))),
                einstein=float(jnp.max(jnp.abs(w.einstein - c.einstein))),
                stress_energy=float(jnp.max(jnp.abs(w.stress_energy - c.stress_energy))))


def warpax_metric(m) -> MetricFn:
    """Turn a warpax MetricSpecification (e.g. warpax.metrics.NatarioMetric(...))
    into a plain callable usable by ftlkit."""
    return lambda X: m(X)
