# Provenance of verify/r47

`nvar27.py`, `diamond24.py`, `safe_load.py` and `tests/` were written by a separate Claude session (Claude Opus 5.5)
in the course of the twenty-seventh AI-generated referee-style critique of an earlier draft (see the AI Use
Disclosure of the manuscript). They are included unchanged except for the import path in `tests/` (`..` in place of
`../scripts`).

We read the code, re-ran all 21 rows of Table II (2000 rays, 100 time slices; `nvar27.log`, `nvar27.json`) and both
tests (`tests/test_fronts27.log`, `tests/test_rays27.log`); the output agrees with the critique's logs to all printed
digits. The reviewer's convergence check (4000 rays, 200 slices, four rows) changed the values by at most 0.03%.

What it computes: for each pair of Table II (from `verify/r45/table_pairs.json`), the end points of the sampling
segment, the ellipsoid bound of `verify/r46/nvar_ball.py` (densely), the exact causal diamond J+(a) ∩ J-(b) from the
null cones of the end points with N and the shift v(1-f) varying, and the flat image of Sec. II for comparison.
The curvature pickle `curvature/RG.pkl` is read with an allow-list unpickler (sympy classes only).

Usage (from the top directory):
    python -I verify/r47/nvar27.py curvature/RG.pkl verify/r45/table_pairs.json 2000 100 ["row,row,..."] [out.json]
    python -I verify/r47/tests/test_fronts27.py curvature/RG.pkl
    python -I verify/r47/tests/test_rays27.py curvature/RG.pkl verify/r45/table_pairs.json
About 2-3 minutes per row on one core.
Result: true diamond / flat image = 0.9961 ... 1.0033 over all rows and both half-lengths; at the lapse bumps the
factor is at most 1.636 (tau0) and 1.705 (tau_E).
