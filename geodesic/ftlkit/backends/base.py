from __future__ import annotations

from abc import ABC, abstractmethod


class SymbolicBackend(ABC):
    """Interface every symbolic engine implements.

    Inputs are always SymPy objects (a sympy.Matrix metric and a list of coordinate
    symbols), so the user writes the metric once; a backend may translate it to
    another language (Wolfram/xAct, Sage) internally.
    """
    name: str = "abstract"

    @abstractmethod
    def curvature(self, metric, coords, simplify: bool = False) -> dict:
        """Return dict with keys christoffel, riemann_down, ricci, ricci_scalar, einstein
        (SymPy expressions / nested lists / Matrices, same index conventions as
        ftlkit.geometry)."""

    def to_jax_metric(self, metric, coords, params=None):
        """Compile the metric matrix to a JAX callable g(X) for the numeric pipeline."""
        import jax.numpy as jnp
        import sympy as sp
        params = params or {}
        M = sp.Matrix(metric).subs(params)
        fn = sp.lambdify([list(coords)], M, modules="jax")
        return lambda X: jnp.asarray(fn(X), dtype=jnp.float64)

    def to_jax(self, expr, coords, params=None):
        import jax.numpy as jnp
        import sympy as sp
        params = params or {}
        e = sp.sympify(expr).subs(params) if not isinstance(expr, sp.MatrixBase) else expr.subs(params)
        fn = sp.lambdify([list(coords)], e, modules="jax")
        return lambda X: jnp.asarray(fn(X), dtype=jnp.float64)
