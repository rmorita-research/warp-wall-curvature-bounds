from __future__ import annotations

import itertools

import sympy as sp

from .base import SymbolicBackend


class SympyBackend(SymbolicBackend):
    """Pure-SymPy curvature (dimension-generic). Same conventions as ftlkit.geometry."""
    name = "sympy"

    def curvature(self, metric, coords, simplify: bool = False) -> dict:
        g = sp.Matrix(metric)
        D = g.shape[0]
        X = list(coords)
        S = sp.simplify if simplify else (lambda e: e)
        gi = S(g.inv())
        Gam = [[[S(sum(gi[a, d] * (sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d]))
                       for d in range(D)) / 2) for c in range(D)] for b in range(D)] for a in range(D)]

        def Rup(a, b, c, d):  # R^a_{bcd}
            return (sp.diff(Gam[a][d][b], X[c]) - sp.diff(Gam[a][c][b], X[d])
                    + sum(Gam[a][c][e] * Gam[e][d][b] - Gam[a][d][e] * Gam[e][c][b] for e in range(D)))

        Rm = [[[[Rup(a, b, c, d) if c < d else None for d in range(D)] for c in range(D)] for b in range(D)] for a in range(D)]
        for a, b, c, d in itertools.product(range(D), repeat=4):
            if c > d:
                Rm[a][b][c][d] = -Rm[a][b][d][c]
            elif c == d:
                Rm[a][b][c][d] = sp.Integer(0)
        Rdn = [[[[S(sum(g[a, e] * Rm[e][b][c][d] for e in range(D))) for d in range(D)] for c in range(D)]
                for b in range(D)] for a in range(D)]
        Ric = sp.Matrix(D, D, lambda b, d: S(sum(Rm[a][b][a][d] for a in range(D))))
        Rs = S(sum(gi[a, b] * Ric[a, b] for a in range(D) for b in range(D)))
        G = sp.Matrix(D, D, lambda a, b: S(Ric[a, b] - Rs * g[a, b] / 2))
        return dict(christoffel=Gam, riemann_down=Rdn, ricci=Ric, ricci_scalar=Rs, einstein=G,
                    stress_energy=G / (8 * sp.pi))
