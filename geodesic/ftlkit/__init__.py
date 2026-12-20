"""ftlkit — common computation kit for the FTL-feasibility project.

Pipeline:  metrics (g)  ->  geometry.curvature (Gamma, Riemann, Ricci, G, T)
           ->  frames (observers, boosts, eta)  ->  geodesics (RK4)
           ->  qei (Fewster-Eveson / Ford-Roman worldline functional, Lambda)
           ->  pipeline.anec (null-line ANEC)
Symbolic side: ftlkit.backends.get_backend("sympy" | "xact" | "sage").
"""
import jax

jax.config.update("jax_enable_x64", True)

from . import frames, geodesics, geometry, metrics, pipeline, qei, twod  # noqa: E402
from .geometry import curvature, kretschmann  # noqa: E402

__version__ = "0.1.0"
