# Lean 4 verification of Theorem F (warpwall.tex, `thm:F`)

Lean `v4.36.0`, Mathlib `v4.36.0`. Build: `lake exe cache get && lake build` (about 15–20 min with the Mathlib cache; `Lemma2Alg.lean` takes most of it).
No `sorry`; `#print axioms` for `WarpF.Config.thmF_metric`, `WarpF.Config.lemma2`, `WarpF.thmF_lemma2`
gives only `propext, Classical.choice, Quot.sound`.
Pinned dependencies, rebuild and axiom-check commands, the verbatim top-level statements and their
correspondence with the paper are in `STATEMENTS.md`.

## Top-level statement (2026-12-11): Theorem F from the metric itself
`WarpF.Config.thmF_metric` (WarpF/MainMetric.lean). Input: `f, N : ℝ⁴ → ℝ`, `C²`, independent of `t`
in comoving coordinates `(t, ξ = x − vt, y, z)`, `N > 0`, `v ≥ 0`; the metric
`ds² = −N²dt² + (dξ + v(1−f)dt)² + dy² + dz²` (= eq:metric). Christoffel symbols, Riemann tensor
(MTW convention), Ricci/Einstein tensor and `ρ = |Riem|` are computed from this metric with genuine
(Fréchet) derivatives and the matrix inverse of `g`; the observer hypothesis `H ≥ η̃` is stated for
these. Conclusion: the same bound as `thmF_lemma2`. **Lemma 2 is no longer an assumption**:
`WarpF.Config.lemma2` proves that the Eulerian-frame components of the actual metric equal the
formulas `Jet.R` of the paper (all 256 components; no discrepancy found).


## Main statement
`WarpF.thmF_lemma2` (WarpF/Main.lean): for a measure `μ` and a field of 2-jets `J x` of
`f, N` that have the thin-wall form on the transverse block, if `H` satisfies
`-G(u,u) ≤ H ρ e^{8ζ}` for every boosted observer `u = cosh ζ n + sinh ζ e` at every point
(i.e. `H ≥ η̃`), then

    1/(18.63 K₈ + 4 (𝓡/X − 74.2)₊ + 4 a δ / X) ≤ H,

where `X = ∫ v²|∇⊥f|²/N`, `𝓡 = ∫ (2√2 v|∇⊥f×∇⊥N|/N + √2 v |φ'|/W κ⊥)`,
`δ` bounds the boundary terms `∫ (N_yy+N_zz) ≤ δ`, `∫ ∂ₓΦ ≤ δ`, and `a = aF(1153/1000)`.
`WarpF.thmF_limit` takes `L → ∞` (`X_L → X > 0`, `𝓡_L → 𝓡`, `δ_L → 0`) and gives
`η̃ ≥ 1/(18.63 K₈ + 4(𝓡/X − 74.2)₊)`; `WarpF.value`: `1/(18.63 K₈) ≥ 4.63e-4`.

## Boundary terms removed (2026-12-11): `WarpF.Config.thmF_falloff` (WarpF/Boundary.lean)
The hypothesis `δ` is gone. On the slice `t = 0`, integrals are over boxes `[-L,L]³`; the
divergence theorem (Mathlib, `integral_divergence_of_hasFDerivAt_off_countable'`) turns
`∫(N_yy+N_zz)` and `∫∂ₓΦ` (`Φ = v²(1−f)f_x/N + N_x`, `∂ₓΦ = dPhi` proved) into face fluxes.
Falloff hypothesis (`Config.Falloff L ε`): on the faces of `[-L,L]³` the outward normal derivative of
`N` is `≤ ε/L²`, and `∂ₓf = 0` on the faces `x = ±L`. Then the boundary terms are `≤ 16ε` and `≤ 8ε`
(`sx_bound`, `dPhi_bound`); `thmF_box` is Theorem F on one box with `δ = 16ε(L)`.
`thmF_falloff`: if `ε(L) → 0` (e.g. `N = 1 + c/r + O(r⁻²)` with `c ≥ 0` and remainder gradient
`O(r⁻³)`, and the bubble bounded), `X`, `𝓡` integrable over ℝ³ with `X > 0`, and `Nρ` integrable on
every box, then `1/(18.63 K₈ + 4(𝓡/X − 74.2)₊) ≤ H`. The case `c < 0` (outward derivative positive)
is **not** covered by this theorem.

## Localized form (2026-12-11): `WarpF.Config.thmF_local` (WarpF/Local.lean)
Weight `χ ≥ 0` (measurable, `χ = 0` off a measurable `K`); the measure is `χ d³x` restricted to `K`,
so `H ≥ η̃` is needed **only on `K`**. Conclusion
`1/(18.63K₈ + 4(𝓡_χ/X_χ − 74.2)₊ + 4aδ/X_χ) ≤ H` with `X_χ = ∫χ v²P2/N`, `𝓡_χ = ∫χ r`, for any
`δ ≥ ∫χ(N_yy+N_zz)` and `δ ≥ ∫χ ∂ₓΦ` (any sign of `c`). The integration by parts
`∫χ s_x = −∫∇⊥χ·∇⊥N`, `∫χ∂ₓΦ = −∫N_x∂ₓχ` (Lipschitz χ) is not formalized: `δ` is a hypothesis here.
`Jet.Wall.flat`: where `∇⊥f = 0` and `(Hess f)⊥ = 0` (e.g. off the closed support of `∇f`) the wall
structure holds with `α = β = 0`, and the `𝓡` integrand is `0` there (`Jet.Wall.flat_r`).

## What is assumed
* (For `thmF_metric`) only the metric form above with `C²`, `t`-independent `f, N`, `N > 0`.
  (For the older `thmF_lemma2`) the Lemma 2 formulas, which are the *definition* of `Jet.R`
  (WarpF/Riemann.lean); everything else is derived: all 256 components with
  index symmetries, Ricci/Einstein tensor by contraction (reproduces `eq:einstein`),
  `ρ = |Riem|_E` as the Frobenius norm over all components.
* Wall structure (`Jet.Wall`): `∇⊥f = α ν n̂`, `(Hess f)⊥ = β ν² n̂n̂ᵀ + α (Hess s)⊥`, `|n̂| = 1`.
* `N > 0`, `v ≥ 0`, integrability of the five integrands, and the boundary-term bounds.
  The asymptotics `∫(N_yy+N_zz) = −8πc/3+o(1)`, `∫∂ₓΦ = −4πc/3+o(1)` are not formalized.

## What is proved
* `Jet.fid`: the identities (eq:Fid) from Lemma 2.
* `Jet.f6`: the pointwise inequality (C4), step (P6) of the paper's Appendix C (called F6 here), from Lemma 2 (Frobenius counting, E/B/S split,
  trace-free decomposition, the transverse magnetic block for a wall).
* `Pt.master`: observers (F0)–(F5) (steps (P0)–(P5) of the paper) (new F5: `Σ_e ∫N(G_ee)₊ ≤ 4A − 16.75X`) combined with (F6)
  into one pointwise inequality; `chain`/`thmF_b` integrate it and close; `cF_le`, `dF_ge`
  check `c(ζ) ≤ 18.63`, `d(ζ) ≥ 74.2` at `e^{2ζ} = 1153/1000` (`ζ ≈ 0.0712`) exactly.

## How Lemma 2 is proved
* `Lemma2Alg.lean`: from the metric 2-jet, the standard coordinate formulas (inverse metric,
  `Γ^r_{mn}`, `∂_kΓ`, `R^r_{smn}`, lowering, projection on `n = N⁻¹(∂_t − v w ∂_ξ)`, `e_x,e_y,e_z`)
  give exactly `Jet.R` (`Jet.frame_eq`, 256 cases, closed forms generated by SymPy and checked by Lean).
* `Calc.lean`, `Bridge.lean`: partial derivatives `pd i F X = fderiv ℝ F X (eᵢ)`; product/sum/inverse
  rules, symmetry of second derivatives for `C²`; `∂g`, `∂²g`, `∂(g⁻¹) = −g⁻¹(∂g)g⁻¹` (from
  `g·g⁻¹ = 1`), `∂Γ` of the actual metric equal the jet expressions, hence `Config.lemma2`.

## Not formalized
* (Only in `thmF_metric`/`thmF_lemma2`) the boundary terms as a hypothesis `δ`; `thmF_falloff`
  replaces it by the falloff condition above. Lapse with `c < 0` is not covered.
* The QEI step (assumption Q:
  sampled negative energy ≤ η̃·curvature), and the reduction of `H ≥ η̃` from the field theory.

## Files
Norms.lean (Minkowski etc.), Pointwise.lean (observers, F0–F5, master inequality),
TheoremF.lean (integration, constants, limit), Riemann.lean (Lemma 2, contraction, ρ),
F6.lean (Fid and F6 from Lemma 2), Main.lean (combined theorem from Lemma 2),
Lemma2Alg.lean (Lemma 2 from the metric jet), Calc.lean (derivative rules), Bridge.lean (actual
derivatives = jet; `Config.lemma2`), MainMetric.lean (`Config.thmF_metric`), Boundary.lean (divergence theorem on boxes,
`Config.thmF_box`, `Config.thmF_falloff`), Local.lean (`Config.thmF_local`, `Jet.Wall.flat`).

## Review package and a fix (2026-12-11)
`REVIEW-PACKAGE.md` collects the statements, definitions, paper excerpts and axiom output for an
independent check of statement fidelity. While preparing it, the observer hypotheses (`Pt.Boost`,
`Jet.BoostG`, `Config.BoostM`) were found to quantify over all real ζ; a negative ζ gave the weight
e^{−8|ζ|}, a hypothesis much stronger than the paper's η̃ (it would force the null energy
condition). They now require `0 ≤ ζ`, matching the paper; all proofs rebuild unchanged.

## Top-level statement from the paper's input (2026-12-11): `WarpF.thmF_paper` (WarpF/WallBridge.lean)
Inputs: `Config` (f, N ∈ C², t-independent, N > 0) with `v > 0`; a `WallInput`: `f = φ(s/W)`, `φ ∈ C²`,
`φ = 0` on `(-∞,-1/2]`, `φ = 1` on `[1/2,∞)`, `s` continuous and `C²` on the tube `|s| < R'` with
`R' > W/2`; a point with `s ≥ W/2`; `s < −W/2` outside a ball; `∇N = −c x/r³ + o(r⁻²)` with `c ≥ 0`
(remainder `≤ g(r)/r²`, `g` nonincreasing, `g → 0`); `H ≥ e^{-8ζ}η` for all observers (`ζ ≥ 0`).
Derived in Lean: the wall decomposition at every point (`WallInput.wall`, including points where
`∇⊥s = 0`), `X > 0`, integrability of the `X`, `𝓡` integrands and of `Nρ` on boxes, and `Falloff`.
Conclusion: `X > 0` and `1/(18.63K₈ + 4(𝓡/X − 74.2)₊) ≤ H` with the paper's `X` and `𝓡`
(`𝓡` integrand `2√2 v|∇⊥f×∇⊥N|/N + √2 v|φ'(s/W)|/W κ⊥(Hess s)`).
Not formalized: that the signed distance to a compact C² surface with reach > W/2 has the properties
assumed of `s` (C² on the tube, interior point at depth W/2, bounded).

## thmF_paper' (WallData, 2026-12-11)
`WarpF.thmF_paper'` (WallBridge.lean) no longer takes `Config.cf`/`Config.tf` as inputs:
f := φ(s/W) is defined from the wall data, and f ∈ C² and ∂ₜf = 0 are derived (`WallData.contDiff_f`, `WallData.pd0_f`).
The only extra input is `st`: s is t-independent on the tube |s| < R'. Axioms: propext, Classical.choice, Quot.sound only.

## Exponential tails versus Assumption 1 (2026-12-14)
`TailQ.lean`, `TailJet.lean`, `TailMetric.lean` formalize the argument "Exponential tails" of Appendix `app:tails` (summarized after Proposition `prop:grazing`).
`WarpF.Tail.Family.not_assQ`: with m = e^{-λb}, T = m^{-2/5}, Assumption 1 on all admissible segments (hypothesis `AssQ`) and the
far-field estimates as hypotheses (|Riem| ≤ C_R m along the segment; -G(γ̇,γ̇) ≥ c₁m − C_E m²(1+T) − tail near τ = 0 and ≥ −C_E m²(1+T) − tail
elsewhere, ∫tail ≤ C_T m), the segments are admissible for large b and T³∫−G g² → ∞: contradiction for every ε₀ > 0 and every K_Q.
`WarpF.Tail.JetFamily.not_assQ` derives the energy estimate from Lemma 2 at unit lapse (`Guu_unit`: −G(u,u) = −vγP_xΔ⊥f + 19 explicit monomials;
`negGuu_lower`), from bounds on the 2-jet of f, on u, and on Δ⊥f. `unit_jet` shows that the jets of a `Config` with N ≡ 1 qualify.
`TailAssembly.lean` (with `FarField.lean`, `Bootstrap.lean`, `GeoUnit.lean`, `Boost.lean`, `TailInt.lean`) removes those inputs: `WarpF.Tail.Setup.not_assumption1`
takes a metric with N ≡ 1 whose f is F(q) far out (q = √(ξ²/a²+y²+z²) + B(ξ), F, F′, F″ = O(e^{−λq}), F″ ≥ c_l e^{−λq}), the solutions of Hamilton's equations
through (0,b,0) with P = (−a,0,0), and Assumption 1 for b ≥ B, and proves False. Derived in Lean: the 2-jet and Δ⊥f estimates from f = F(q), the geodesic
bootstrap (continuity argument), the curvature norm in the boosted frame, the tail integral, and conservation of γ² = 1 + |P|² (`norm_conserved`).
Not formalized: that Hamilton's equations are the geodesic equations (an input), existence of the solution, the Gaussian lapse.
Axioms: propext, Classical.choice, Quot.sound only.
