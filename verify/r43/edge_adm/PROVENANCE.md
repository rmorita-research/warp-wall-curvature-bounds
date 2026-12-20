# Provenance

`edge_adm.py`, `curvlib.py` and `edge_adm.log` were written by an independent AI-generated critique of an earlier
version of the paper (review 23), separately from the authors' code, and are included unchanged. The authors re-ran
`edge_adm.py` in a separate working directory and reproduced `edge_adm.log` exactly.

`edge_adm.py` integrates, for a thin spherical wall with the cosine-squared profile (unit lapse unless stated), the
geodesic of the maximizing observer at wall-edge points (n_x = 0, equator) and prints the ratio, l_E/W, the
admissibility ratio kappa_adm of Assumption 1, C_2, the bound of Lemma 1 and the curvature factor at depth tau0 into
the wall (a one-directional estimate of the causal diamond). `curvlib.py` holds the frame components of Lemma 2.
Run from the repository root: `python verify/r43/edge_adm/edge_adm.py` (about one minute).
