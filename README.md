# Code for "Shape-independent quantum-inequality bounds on the curvature radius of warp-drive walls"

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25453560.svg)](https://doi.org/10.5281/zenodo.25453560)

Author: Ryosuke Morita (Independent Researcher, ORCID [0009-0004-1984-8981](https://orcid.org/0009-0004-1984-8981)). Each release is archived on Zenodo: version 1.0.0, the version cited in the paper, is https://doi.org/10.5281/zenodo.25453560; https://doi.org/10.5281/zenodo.25453559 always resolves to the latest version.

This repository contains the symbolic and numerical checks behind the paper's theorems and its numerical section.

## Quick start
Python 3.10+ with numpy, scipy, sympy, mpmath, matplotlib (`pip install -r requirements.txt`). The exact versions used for the logs (Python 3.13.18) are pinned in `requirements-lock.txt`.
**Run everything from the repository root**:

    python run_all.py --quick     # all checks except the slow numerical runs
    python run_all.py             # everything, including Table III, Figs. 1-2 and the geodesic run (if jax is installed)

One log per script is written to `logs/`. A single check: `python verify/thmF_r29/f6new.py`.
(On Linux/macOS the command may be `python3`.) The Lean proof is separate, see `lean/README.md`.

## Computer-assisted proofs (Corollary 5(a))
Run from the repository root; each command exits with code 0 only if every check passes.

    sha256sum -c SHA256SUMS
    python verify/r40/derive_T.py verify/r40/T_regen.pkl && python verify/r40/compare_T.py verify/r40/T_regen.pkl
    python verify/r40/tail_moving_rigorous.py --recheck verify/r40/result_10.pkl > recheck.log   # about 2 min on 8 cores; 1120/1120 boxes
    python verify/r38/derive_P.py verify/r38/P_regen.pkl && python verify/r38/compare_P.py verify/r38/P_regen.pkl
    python verify/r38/tail_rigorous.py -v > run_v.log                                         # 193 boxes

## Lean
Lean `leanprover/lean4:v4.36.0` and Mathlib pinned in `lean/lake-manifest.json`:

    cd lean
    lake exe cache get && lake build    # 15-20 min with the Mathlib cache

The top-level statements are `WarpF.thmF_paper'` and `WarpF.thmF_paper`; `lean/STATEMENTS.md` lists each Lean statement next to its counterpart in the paper, and Part D of `lean/REVIEW-PACKAGE.md` gives the axiom check (only `propext`, `Classical.choice`, `Quot.sound`; no `sorry`).

## Layout
| Folder | Contents |
|---|---|
| `curvature/` | Independent curvature of the lapse–shift metric at a point (`curv.py` → `Rf.pkl`, `einst.py` → `RG.pkl`; Lemma 2). All other scripts read `curvature/RG.pkl`. |
| `verify/headline.py` | Headline numbers of Theorem 1 and Corollaries 2–4 from their formulas |
| `verify/` | Checks of the appendix results (Theorems 2–5, Lemma 3): `thmA_numeric.py` (Theorem 2 at inflection points), `localA.py`, `testB.py`, `testC.py`, `constC.py`, `compC.py`, `sampled.py`, ... |
| `verify/thmF_r29/` | Main theorem (Theorem 1): identities and planar corollary (`checkF.py`, `planar.py`), analytic pointwise inequality (`f6new.py`), constants `c_F`, `d_F` (**`constF4.py`**). `constF2.py`, `constF3.py` and `f6adv.py` belong to earlier, weaker versions of the bound and are kept only for the history described in Appendix "Verification". |
| `verify/thmD_r25/`, `verify/thmE_r27/` | Theorems S1 and S2 (Supplemental Material): pointwise inequalities, the chain, the computer-assisted bound C_s ≤ 3.339 (`cs_cert2.py`). C_s is an argument where it matters, e.g. `run26b.py 1 3.339`. |
| `verify/timedep/` | Proposition on time-dependent bubbles: formula for Δ_ab (`delta.py`, exact SymPy) and the closed form for η̃_g(θ) (`pureg.py`) |
| `verify/r33/` | Checks added for the fifth review: certified constant C_s (`cs_rigorous.py`), curvature along the sampling segments (`segment_curv.py`) |
| `verify/r35/` | Checks added for the seventh review: admissibility with a lapse, monopole tails, edge-layer shares, J_wall |
| `verify/r36/` | Closed-form x→∞ limit of the monopole-tail corollary |
| `verify/r38/` | Interval-arithmetic proof of part (a) of the monopole-tail corollary for a static exterior (v = 0), all x ≥ 2 (incl. x→∞); closed form of the boosted Riemann norm; cross-checks; `tail_rigorous.py -v` prints all 193 boxes (summary `run.log`, complete output `run_v.log`); `derive_P.py verify/r38/P_regen.pkl` then `compare_P.py verify/r38/P_regen.pkl` regenerates the closed form of the boosted Riemann norm and checks it against `P.pkl` and the formula in the code (log `derive_compare.log`), outward rounding throughout; each stated threshold (ρ_min > 1/1.06, ε ≤ 0.108 κ_adm, C₂ε²/38 ≤ (49/1000) η₀, final bound) is part of the pass/fail test; printed bounds are exact decimal roundings of the binary64 values; nonzero exit code on failure |
| `verify/r40/` | Computer-assisted proof of part (a) of the monopole-tail corollary for the moving lapse (0 ≤ v ≤ 10): symbolic covariant Hessian of G (`derive_T.py`), its check against geodesic finite differences (`check_T.py`), interval-arithmetic a priori bounds. `tail_moving_rigorous.py 10 40` searches τ₀ for each of the 1120 boxes (log `run_v10.log`, result `result_10.pkl`); the proof is run in this order: (1) `python verify/r40/derive_T.py verify/r40/T_regen.pkl` regenerates the symbolic Hessian from the metric, (2) `python verify/r40/compare_T.py verify/r40/T_regen.pkl` checks exact agreement with `T.pkl` (272 entries, log `derive_compare.log`), (3) `tail_moving_rigorous.py --recheck verify/r40/result_10.pkl`: it regenerates the u-scaled expressions from the symbolic `T.pkl` (and stops if a cached `Tu.pkl` differs), then re-verifies every box with its stored τ₀ (coverage of [0,1/2]×[0,10] for both signs, and separately the exterior, admissibility, correction-term (≤ (78/100) η₀, exact rational) and final-bound conditions, with the final bound ℓ_E/x ≤ (1+v²)max(1.76e4 u, 990)), entirely in interval arithmetic with outward rounding, stores outward-rounded binary64 bounds (`recheck_10.pkl`, log `recheck_v10.log`) and exits with a nonzero code on any failure (about 2 min on 8 cores) |
| `verify/r41/` | Review 21: `flux_check.py` checks Corollary 6 (sphere cutoff): cutoff integrals → sphere fluxes, a harmonic exterior with multipoles gives the monopole values −(8π/3)c and −(4π/3)c, a non-harmonic anisotropic lapse, the spherical formula, and the thin-shell constants quoted after the corollary (log `flux_check.log`); `diamond_estimate.py` gives the flat-space estimate of the causal diamonds of the sampling segments of Corollary 5(a) from the stored τ₀ and ζ_M (log `diamond_estimate.log`; an estimate, not interval arithmetic; the pickle is read with an allow-list unpickler) |
| `verify/r42/` | Review 22, corrected after review 23: `edge_direct.py` computes the curvature directly from the metric in comoving coordinates (shift v(1−f), SymPy, without Lemma 2) at wall-edge points with physical signs (outer edge f = 0, f'' > 0; inner edge f = 1, f'' < 0) and the supremum over boosted observers; 0.03286 for n_x = 0 at both edges (Appendix D, "Edges of the wall"; log `edge_direct.log`). An earlier version used the lab-form shift with a static f and swapped the edge labels |
| `verify/r43/` | Review 23: `diamond_bestpair.py` gives, at the best pointwise pair of each numerical configuration of Sec. VII, the largest \|Riem\|_E within cosh ζ·ε·ℓ_E(p) (ε = 0.1 … 0.02) relative to \|Riem\|_E(p) (flat-space estimate of the causal diamond; diamond condition of Sec. II and Appendix B; log `diamond_bestpair.log`, about 3 min); `edge_adm/` holds the independent check of the admissibility of wall-edge pairs written by the review-23 critique (see `edge_adm/PROVENANCE.md`; log `edge_adm/edge_adm.log`) |
| `verify/r44/` | Review 24: `table_diamond.py` checks the diamond condition (τ_E² max_D \|Riem\|_E ≤ 0.02, τ_E = ε ℓ_E) for every configuration of Table III and Figs. 1–2, finds the best pair that satisfies it, and the ε needed with ε_D = 0.11 (log `table_diamond.log`, data `table_diamond.json` used by Fig. 2; about 15 min); `edge_threshold.py` gives the depth below the inner edge at which edge pairs start to satisfy it and the bound of Lemma 1 there (log `edge_threshold.log`); `tail_diamond.py` gives the curvature in the diamonds of the segments of Corollary 5(a) per box (log `tail_diamond.log`) |
| `verify/r45/` | Review 25: `table_pairs.py` reselects the pairs of Table III with the diamond condition on the ball and on its comoving image (drift −(β/N)T), admissibility κ_adm ≥ 0.1/0.114, and reports the one- and two-sided C2 (log `table_pairs.log`, data `table_pairs.json`; about 15 min); `edge_shallow.py` gives the ε and the bound of Lemma 1 for edge pairs shallower than the threshold depth (log `edge_shallow.log`); `tight_selected.py` gives the ε needed with ε_D = 0.11 at the selected pairs (log `tight_selected.log`) |
| `verify/r46/` | Review 26: `nvar_ball.py` bounds the causal diamond of the sampling segment at the lapse-bump pairs of Table III including the variation of N (ellipsoid with foci at the end points, inside a ball fixed by the causal speed bound \|dξ/dt\| ≤ N + v(1−f), densely sampled with local refinement; log `nvar_ball.log`); `r44_pairs.py` evaluates the pairs selected by r44 for the oblate wall (axis ratio 20) and the ripple (8a=4) with the checks of r45 (log `r44_pairs.log`) |
| `verify/r47/` | Review 27: a numerical estimate of the causal diamond of the sampling segment from finitely many rays of the null cones of its end points (not a certified bound), with N and the shift varying, for all rows of Table III (`nvar27.py`, log `nvar27.log`, data `nvar27.json`; about 1 h), and its tests (`tests/`). Written by the twenty-seventh AI-generated critique and included unchanged, see `PROVENANCE.md` |
| `verify/r48/` | Review 28: `r28_tail_local.py`, interval check that the causal diamonds of the Corollary 5(a) segments stay at y > 0.68 r(p) (y-speed bound; written by the twenty-eighth AI-generated critique, input path changed only, original `r28_tail_original.py`, see `PROVENANCE.md`; log `r28_tail_local.log`); `table_pairs_even.py`, the selection of r45 repeated with the even lapse bump of Fig. 1 and Table III (r44–r47 use the single term; identical results) |
| `verify/r49/` | Review 31: `tail_eta.py` (the ratio far out in the exponential tail of the Table III profile tends to the edge value 0.0329, so the tabulated values are sample maxima, not the supremum), `edge_depth.py` (direction dependence of the edge limit; finite-depth example with a lapse gradient), `tail_frozen_D.py` (the frozen set D of the diamond condition, exactly as defined, for the 1120 boxes of Corollary 5(a)); written by Claude for this revision. `verify/r36/monopole_limit.py` now prints the one-sided C2 (308.35 for c>0; exact limit 308.354) besides the two-sided bound (309.51). |
| `verify/r50/` | Review 32: `edge_cont.py` (continuous maximization over observers at the edges: outer edge on the axis of motion → 0, inner edge on the axis → 0.04648 for every v, R/W and constant N, equator 0.03286, planar wall 1/(2K₈) and 0; finite-depth examples), `tail_seg.py` (segments of the maximizing observers at the tail points are admissible, |Riem|_u largest at the centre), `phik_chain.py` (η_D, η_E of Theorems S1–S2 for the profiles φ_k, with the chains of `verify/thmD_r25`, `verify/thmE_r27` unchanged except the profile and the τ quadrature; slow, about 8 min for k=0–100) |
| `verify/r51/` | (In the code, the configuration name `ripple ak=n` means the ripple F(r+a sin 8x) with 8a=n, as in the paper.) Review 33: `conv_all.py` (grid doubling for all 21 configurations of Table III: sample maxima change by −0.07% to +4.55%, largest for the ripple ak=4; about 20 min), `witnesses.py` (single points above the tabulated sample maxima: 0.0547 for the ripple ak=4, Eulerian 0.0283 for the ripple ak=8), `axis_jets.py` (on the axis of motion the edge limit is 1/(2K₈), 0 or 0.04648 according to which of E=V²[(1−f)f_rr−f_r²] and G_nx dominates and the sign of E). Also: `verify/r50/tail_seg.py` orients the maximizing direction, `verify/r36/monopole_limit.py` uses √(8πK) unrounded (308.3541, 309.5133, 437.0382) |
| `verify/r52/` | Review 34: `cert_full.py` (Corollary S1, the configuration-wise certificate, over all of space for axisymmetric walls; weakest value 1.51×10⁻⁴ for the oblate wall with aspect ratio 4, Λ≲2.63×10⁴), `axis_inside.py` (points on the axis of symmetry inside the bubble: 0.04647–0.04648 for all 13 unit-lapse configurations of Table III), `ripple4_cont.py` (continuous maximization over points and observers, ripple ak=4: +5.0%, about 4 min), `conv_g257off.*` and `conv_g769.*` (outputs of `GRID=g257off` and `GRID=g769 python verify/r51/conv_all.py`: half-cell-shifted and tripled grids). Review 35: `cert_full.py` now uses profiles even in the radius (smooth at the centre) with a C² cutoff of grad f, and the even lapse (`raw` reproduces the earlier, non-smooth forms; same values to the digits quoted); `axis_inside.py` uses the even lapse and labels the points by x; `conv_lapse_even_*` are the lapse bumps with `BUMP=even` on the doubled, shifted and tripled grids (tripled: up to +0.21% for A=10, 30). Also: the table of Theorem S1 (Supplemental Material, Table S1) is computed with the weight N² (ψ≡1, no factor 2/√3; `run26b.py 0 3.339`, `gen26.py 3.339`) |
| `verify/r53/` | Review 37, section G (reviewer's argument): profiles with exponential tails are excluded by Assumption 1 taken over all admissible segments; `tail_allsegments.py` integrates the comoving geodesic from (0,b,0) with T = F(b)^(-2/5) and prints T^2 max|Riem|_E (to 0) and T^2 max|Riem|_u (the admissibility norm) and T^3 ∫ -G g^2 (diverging like m^(-1/5) sqrt b) at b = 3, 4, 5, 6, 8, 10 only, and the large-b limit 65.55 of the ratio; it stops with an error unless both half-segments are integrated successfully to their end points with finite values (review 40); log `tail_allsegments.log` |
| `verify/r39/` | Monopole tail with the lapse moving with the bubble (comoving shift): geodesics on and off the axis of motion (`moving_tail.py`; exploratory, exterior formula continued formally, printed `C2` two-sided; review 37), and the numerical cross-check of part (a) at the equatorial point for 0.1 ≤ v ≤ 10 (`equator_bound.py`, not certified; argument `ez` for the observer of the proof, logs `equator_bound_ex.log`/`equator_bound_ez.log`, review 38) |
| `verify/r37/` | Counterexample showing why Proposition S2(iv) needs the bound on the steady curvature |
| `verify/r32/` | Corollaries 3 and 4 (wall thickness, regular part): curvature re-implementation (`riem.py`, `check.py`), piece norms (`pieces.py`), the bound √3/2 (`etastar.py`); smooth-lapse reruns for Figs. 1–2 (`even.py`, then `even2.py`); Theorem S2 at small and large v (`thmE_v.py`); random check of Corollary 3 (`smoothcheck.py`); the identity of Proposition S1 on a 3D grid (`ident3d_grid.py`) |
| `numerics/` | Section VII, Table III and Figs. 1–2: sample maxima of the ratio (η̂, not the supremum η̃; see verify/r49) with the e^{-8ζ} penalty on axisymmetric configurations (`lam.py`, `runs.py`, `more.py`, `conv.py`) |
| `figures/` | `makefigs.py` builds Figs. 1–2 from `numerics/runs.json`, `numerics/more.json`, `figures/even.json`, `figures/figdata.json` |
| `geodesic/` | Section VII, geodesic observers: `geodesic_lambda_refine.py` gives the values of the paper (review 19): the finite-search diagnostic Λ_S = 241.87 and 174.63 on the 184-geodesic set S₀ (largest admissible half-width at every centre; discarded geodesics and drifts reported), the local refinement (61.7, 154.6) and the grazing geodesics at the outer edge (574 … 22, 544 … 25), about 20 min; `geodesic_pointwise_compare.py` gives Λ_pt = 860 and 849 of the same profiles. `geodesic_lambda_refine.py --selfcheck` runs only the sign checks (a constant negative energy density gives Q > 0 and a positive one Q = 0; the Eulerian T(n,n) on the equator of the wall equals the analytic −v²f′²/(32π)), in about 30 s; a full run performs them first. In this script ρ = T(u,u) = G(u,u)/(8π) is the matter energy density, not the curvature quantity ρ of the paper. The profile f uses exact per-bump primitives (`ftlkit/models/path3_bump.py`). `geodesic_lambda_dense.py` (grid half-widths only; earlier quadrature) and `geodesic_lambda.py` (decimated admissibility) produced the withdrawn values 248/184 and 9.3/4.2 and are kept for the history. All use the bundled package `ftlkit` and need `jax` |
| `lean/` | Lean 4 proof of Theorem 1 |

## Where each number comes from
| Paper | Script | Expected output |
|---|---|---|
| Theorem 1: c_F = 18.63, d_F = 74.2 | `verify/thmF_r29/constF4.py` | `c=18.6227 d=74.2599` at the c-optimal ζ = 0.0709; at e^{2ζ} = 1.153 (the point of Appendix C and of Lean): `c=18.622734 d=74.266622 a_F=17.2807` |
| ℓ_min ≤ 1.51×10⁴, W ≤ 1.84×10⁵, 2.33×10⁴ | `verify/headline.py` | 15000.9 (rounded up), 1.84–1.85e5, 2.33e4 |
| Inequality (C4) (step (P6); F6 in the code and in Lean), max. ratio 0.9985 | `verify/thmF_r29/f6new.py` | `0.99854` |
| Table III | `numerics/runs.py`, `numerics/more.py` | `numerics/runs.json`, `numerics/more.json` |
| Figs. 1–2, curves | `figures/figdata.py`, `verify/r32/even.py`, `even2.py` | `figures/*.json` |
| Theorem 5 table | `verify/constC.py` | |
| Theorem S1 tables | `verify/thmD_r25/run26b.py 0 3.339`, `gen26.py 3.339`, `run26b.py 1 3.339` | the paper lists about 2% less (stated margin), rounded down |
| Corollary 3 random check, max ratio 0.47 | `verify/r32/smoothcheck.py` | `0.4697` |
| Proposition S1 on a 3D grid | `verify/r32/ident3d_grid.py` | relative differences ≤ 3e-8 |
| C_s ≤ 3.339 with explicit error bounds (Supplemental Material, Sec. S3) | `verify/r33/cs_rigorous.py` | `C_s <= 3.3390  PASS` |
| Admissibility of the sampling segments (Assumption 1), κ_adm ≥ 0.9995 (Alcubierre walls) | `verify/r33/segment_curv.py` | table of 9 lines |
| Admissibility and C2 with the lapse bump A=100 (boosted maximizer): κ_adm ≥ 0.90, sampled one-sided C2 = 0 (finite differences at interior sample points; observers from 200 directions, so not the pairs of Table III; the sampled two-sided maximum ℓ_E⁴\|d²G/dτ²\| is 6.8–6.9, reported as C2 before review 25); unit lapse C2 = 0.003 | `verify/r35/adm_lapse.py` | 4 lines (slow) |
| Corollary (monopole tails): C2, κ_adm and the bound on ℓ_E at tail points, x=r/|c| | `verify/r35/monopole.py scaled` (and `dense` for the 163-point scan, r_min/r) | table, both signs of c |
| Wall curvature integral J_wall of the example | `verify/r35/jwall.py` | 2 lines |
| Monopole tails, x→∞ limit (straight line + linearized curvature): r_min/r→0.95210, κ_adm→0.92902, ℓ_E/x→309.51 (c>0), 437.04 (c<0) | `verify/r36/monopole_limit.py` | 6 lines |
| Edge-layer share δ(C2 > C̄2) for smooth profiles (Corollary 3 / Corollary 4, regular part), with the one-sided C2 and, in brackets, the two-sided value | `verify/r35/edge_share.py` | 6 lines (slow, ~30 min each) |
| Kontou–Olum correction with discard threshold 0.1 | `geodesic/ko/ko_lambda.py bump2 0 0.1`, `alc2 0 0.1` | JSON line |
| Corollary (localization): cutoff boundary terms → −(8π/3)c, −(4π/3)c | `verify/r34/cutoff_flux.py` | table, both signs of c |
| Curvature corrections (Sec. VI and Appendix G): Λ 9.27→9.35, 1.13→3.45; c₁ ≤ 1.1e-3 | `geodesic/ko/ko_lambda.py bump2`, `alc2`; `geodesic/ko/ko_point.py` (jax) | JSON lines, table |
| Nonminimal coupling (Supplemental Material, Sec. S4): x_req 0.66–0.93; 28/46/37 % negative ∫G_kk | `geodesic/nonminimal/local_xreq.py`, `anec_scan.py` (jax; results bundled as JSON) | JSON files |
| Theorem 2, worst Λ_pt at inflection points 4.92×10³ | `verify/thmA_numeric.py` | `4915.8` |
| Geodesic finite-search Λ_S = 242 and 175, refinement 62/155, grazing 574…22 / 544…25 | `geodesic/geodesic_lambda_refine.py` (jax) | `Lambda_S=241.87`, `174.63`; `geodesic/data/geodesic_lambda_refine.json` |
| Withdrawn earlier geodesic values 248/184 and 9.3/4.2 | `geodesic/geodesic_lambda_dense.py`, `geodesic/geodesic_lambda.py` (jax; with the present exact quadrature the first gives slightly different values) | history only |
| Theorem S2 table | `verify/thmE_r27/thmE_ind.py c_nu 3.339` (c_nu = 1, 2, 5, 30) | same |

## Checksums
`SHA256SUMS` lists the SHA-256 of the bundled logs, pickles and result files (`sha256sum -c SHA256SUMS`).

## How to cite
Please cite the paper and the Zenodo archive of the release you used. `CITATION.cff` contains the metadata; GitHub shows it under "Cite this repository".

## License
MIT (see LICENSE).
