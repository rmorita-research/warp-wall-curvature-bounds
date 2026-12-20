"""Symbolic backends behind one interface.

    be = get_backend("sympy")        # works now
    be = get_backend("xact")         # writes a Wolfram/xAct script; runs it if wolframscript exists
    be = get_backend("sage")         # writes a SageManifolds script; runs it if sage exists

    res = be.curvature(metric_matrix, coords)   # dict of symbolic objects
    g_num = be.to_jax_metric(metric_matrix, coords, params)  # -> callable for the numeric pipeline

Every backend implements SymbolicBackend. Replace sympy by xAct/Sage by changing
the name only; numeric code never depends on which backend produced the metric.
"""
from .base import SymbolicBackend
from .sympy_backend import SympyBackend
from .script_backends import XActBackend, SageBackend

_REG = {"sympy": SympyBackend, "xact": XActBackend, "sage": SageBackend}


def get_backend(name: str = "sympy", **kw) -> SymbolicBackend:
    return _REG[name.lower()](**kw)


__all__ = ["SymbolicBackend", "SympyBackend", "XActBackend", "SageBackend", "get_backend"]
