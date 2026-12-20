# Lean statements and their counterparts in the paper (warpwall.tex)

Toolchain: `leanprover/lean4:v4.36.0` (file `lean-toolchain`). Dependencies are pinned in
`lake-manifest.json`; Mathlib is at commit `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`.

## Rebuild
```
curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh   # installs elan
lake exe cache get      # downloads the Mathlib build cache for the pinned commit
lake build              # about 15–20 min with the cache; Lemma2Alg.lean takes most of it
```
## Axiom check
```
printf 'import WarpF\n#check @WarpF.thmF_paper\n#check @WarpF.thmF_paper'"'"'\n#print axioms WarpF.thmF_paper\n#print axioms WarpF.thmF_paper'"'"'\n#print axioms WarpF.Config.thmF_falloff\n#print axioms WarpF.Config.thmF_local\n#print axioms WarpF.Config.thmF_metric\n#print axioms WarpF.Config.lemma2\n#print axioms WarpF.Tail.Family.not_assQ\n#print axioms WarpF.Tail.JetFamily.not_assQ\n#print axioms WarpF.Tail.Setup.not_assumption1\n#print axioms WarpF.Tail.Setup.norm_conserved\n' > Axioms.lean
lake env lean Axioms.lean
```
Expected output for each `#print axioms`: `propext`, `Classical.choice`, `Quot.sound` (no `sorryAx`); checked on 2026-12-12 for all six,
including the two final declarations `WarpF.thmF_paper` and `WarpF.thmF_paper'` (WallBridge.lean); the exponential-tail declarations (including `Setup.not_assumption1` and `Setup.norm_conserved`) checked on 2026-12-14. The `#check` lines print their full types.

## Correspondence
| Paper | Lean | Note |
|---|---|---|
| Lemma 2 (curvature of the metric, all 256 frame components) | `WarpF.Config.lemma2` (Bridge.lean) | from Fréchet derivatives of the metric |
| Eq. (C2), identities | `Jet.fid` | |
| Eq. (C4), pointwise inequality, step (P6) of Appendix C (F6 in the Lean names) | `Jet.f6` | |
| Steps (P0)–(P5) of Appendix C (F0–F5 in the Lean names) and closing constants c_F = 18.63, d_F = 74.2 | `Pt.master`, `chain`, `cF_le`, `dF_ge` | exact rational arithmetic at e^{2ζ} = 1153/1000 |
| Theorem 1, the part for c ≥ 0 (X > 0 and Eq. (17)), general wall function s (final form) | `WarpF.thmF_paper'` (WallBridge.lean, namespace `WarpF`) | input: `WallData` (s ∈ C² on the tube \|s\| < R′, R′ > W/2, s t-independent there), N ∈ C², N > 0, ∇N = −c x/r³ + o(r⁻²), c ≥ 0, the observer bound; derived in Lean: f = φ(s/W) ∈ C², the wall structure of ∇f and Hess f, **X > 0**, integrability, fall-off, Eq. (17) |
| Same part of Theorem 1, with f given as a field of `Config` | `WarpF.thmF_paper` (WallBridge.lean) | as above, with f ∈ C² and ∂ₜf = 0 as inputs |
| Eq. (17) for c ≥ 0, from the wall structure | `WarpF.Config.thmF_falloff` (Boundary.lean) | boundary terms from Mathlib's divergence theorem on boxes |
| Eq. (17) with boundary terms as a hypothesis δ | `WarpF.Config.thmF_metric` (MainMetric.lean) | |
| Corollary 1 (localization) | `WarpF.Config.thmF_local` (Local.lean) | δ_χ is a hypothesis; the integration by parts that evaluates it is not formalized |
| L → ∞ limit | `WarpF.thmF_limit` (TheoremF.lean) | |
| Exponential tails vs. Assumption 1 over all admissible segments (Appendix app:tails), final step | `WarpF.Tail.Family.not_assQ` (TailQ.lean) | inputs: Assumption 1 on the segments τ ∈ [−T,T], T = m^{−2/5}, m = e^{−λb} (hypothesis `AssQ`: admissible ⇒ T³∫−G g² ≤ K_Q); far-field estimates |Riem|_γ̇ ≤ C_R m, −G ≥ −C_E m²(1+T) − tail, −G ≥ c₁m − C_E m²(1+T) − tail for |τ| ≤ c₂√b, ∫tail ≤ C_T m; derived in Lean: admissibility for large b, the exponent balance T²m = m^{1/5}, T³m = m^{−1/5}, T⁵m² = 1, and the contradiction for every ε₀ > 0 and every K_Q |
| Same, energy estimate from Lemma 2 at unit lapse | `WarpF.Tail.JetFamily.not_assQ` (TailJet.lean); `WarpF.Tail.Guu_unit`, `negGuu_lower`; `WarpF.Tail.unit_jet` (TailMetric.lean) | −G(u,u) = −vγP_xΔ⊥f + (19 explicit monomials), bounded by 10V₂L(LA² + δA); inputs: N ≡ 1, bounds on the 2-jet of f (C_M m), on u (L, P_x ≤ −a₀, |P_y|,|P_z| ≤ C_P mT), Δ⊥f ≥ c₁m on |τ| ≤ c₂√b and ≥ −tail, |Riem|_γ̇ ≤ C_R m, integrability. The inputs on jets, u, Δ⊥f and |Riem| are derived in the next row |
| Same, from the metric and the geodesics (unit lapse, final form) | `WarpF.Tail.Setup.not_assumption1` (TailAssembly.lean); `Setup.norm_conserved`; `FarProfile.InTube.lap_mid`, `lap_tail` (FarField.lean); `GeoUnit.boot_all`, `in_tube`, `ξ_lin` (GeoUnit.lean, Bootstrap.lean); `UnitJet.Rmu_le` (Boost.lean); `int_tail` (TailInt.lean) | inputs: a `Config` with N ≡ 1 whose f equals F(q) on the half-space y > R₀, q = √(ξ²/a² + y² + z²) + B(ξ), |F|,|F′|,|F″| ≤ C_u e^{−λq} and F″ ≥ c_l e^{−λq} for q ≥ q₀, B ∈ C² with bounded B, B′, B″; for each large b a solution of Hamilton's equations (ξ̇ = P_x − γvw, ẏ = P_y, ż = P_z, Ṗ_i = −γvP_x∂_i f, γ = E + vwP_x) on [−T,T] through (0,b,0) with P = (−a,0,0); Assumption 1 (T²|Riem|_u ≤ ε₀² on the segment ⇒ T³∫−G(u,u)g² ≤ K_Q, |Riem|_u the Frobenius norm in the boosted frame) for b ≥ B. Derived in Lean: the bounds on f, ∇f, Hess f in the tube |y−b|, |z| ≤ 1/2, Δ⊥f ≥ c m for ξ² ≤ b and ≥ −C m e^{−λc₃|ξ|} everywhere (tangent bound, c₃ = √(1+1/a²) − 1), the bootstrap (the geodesic stays in the tube, |P_y|,|P_z| ≤ K m T, γ ∈ [γ₀/2, 3γ₀/2], (a/2)|τ| ≤ |ξ| ≤ S|τ|), the tail integral ≤ C m, |Riem|_u ≤ C_R m, integrability, and γ² = 1 + |P|² along the curve when γ₀ = √(1+a²) (`norm_conserved`). Conclusion: False for every ε₀ > 0, K_Q, B. Not formalized: that Hamilton's equations are the geodesic equations of the metric (stated as input), the existence of the solution, and the Gaussian-lapse case |

Not formalized (each a separate statement): the fact that the signed distance to a closed C² surface with reach > W/2
is a wall function s as in `WallData` (a standard geometric fact, cited in the paper); the unconditional strengthening η̃ ≥ 1/(c_F K₈) for c ≠ 0 (both signs; analytic proof only, via J₁ → ∞),
and hence the case c < 0 of Theorem 1;
the evaluation of δ_χ in Corollary 1, Corollaries 2–7, Theorems 2–5, Lemmas 3–4, Proposition 1, and Corollary S1, Theorems S1–S2, Propositions S1–S4 of the Supplemental Material,
Assumption 1 and Lemma 1 (the QEI step).

## Statements (verbatim, selected)

Only some declarations are reproduced below. The full declarations of every theorem named in the table above,
including `WarpF.thmF_paper`, `WarpF.thmF_paper'` and the theorems for exponential tails, are in `WarpF/*.lean`.

### `thmF_falloff` (WarpF/Boundary.lean)
```lean
theorem thmF_falloff {H L0 : ℝ} (ε : ℝ → ℝ) (hε0 : ∀ L, 0 ≤ ε L)
    (hεt : Tendsto ε atTop (𝓝 0)) (hFall : ∀ L, L0 ≤ L → C.Falloff L (ε L))
    (Wl : ∀ s : S, (C.jetAt (ι s)).Wall) (hB : ∀ s, C.BoostM H (ι s)) (hv : 0 ≤ C.v)
    (hH : 0 ≤ H)
    (i1 : ∀ L, IntegrableOn (fun s => C.N (ι s) * C.ρ (ι s)) (box L))
    (i2 : Integrable C.Xd) (i3 : Integrable (C.Rd Wl)) (hX : 0 < ∫ s, C.Xd s) :
    1 / (18.63 * Pt.K8 + 4 * max ((∫ s, C.Rd Wl s) / (∫ s, C.Xd s) - 74.2) 0) ≤ H := by
```

### `thmF_local` (WarpF/Local.lean)
```lean
theorem thmF_local (Wl : ∀ s : S, (C.jetAt (ι s)).Wall) {H δ : ℝ}
    (hB : ∀ s ∈ K, C.BoostM H (ι s)) (hv : 0 ≤ C.v) (hH : 0 ≤ H) (hδ : 0 ≤ δ)
    (i1 : Integrable (fun s => χ s • (C.N (ι s) * C.ρ (ι s))))
    (i2 : Integrable (fun s => χ s • C.Xd s)) (i3 : Integrable (fun s => χ s • C.Rd Wl s))
    (i4 : Integrable (fun s => χ s • ((C.jetAt (ι s)).myy + (C.jetAt (ι s)).mzz)))
    (i5 : Integrable (fun s => χ s • (C.jetAt (ι s)).dPhi))
    (hsx : ∫ s, χ s • ((C.jetAt (ι s)).myy + (C.jetAt (ι s)).mzz) ≤ δ)
    (hPhi : ∫ s, χ s • (C.jetAt (ι s)).dPhi ≤ δ)
    (hX : 0 < ∫ s, χ s • C.Xd s) :
    1 / (18.63 * Pt.K8 + 4 * max ((∫ s, χ s • C.Rd Wl s) / (∫ s, χ s • C.Xd s) - 74.2) 0
        + 4 * aF (1153/1000) * δ / (∫ s, χ s • C.Xd s)) ≤ H := by
```

### `thmF_metric` (WarpF/MainMetric.lean)
```lean
theorem thmF_metric (ι : α → P4) (Wl : ∀ x, (C.jetAt (ι x)).Wall) {H δ : ℝ}
    (hB : ∀ x, C.BoostM H (ι x)) (hv : 0 ≤ C.v) (hH : 0 ≤ H) (hδ : 0 ≤ δ)
    (i1 : Integrable (fun x => C.N (ι x) * C.ρ (ι x)) μ)
    (i2 : Integrable (fun x => (C.jetAt (ι x)).N * ((C.jetAt (ι x)).V ^ 2 * (C.jetAt (ι x)).P2)) μ)
    (i3 : Integrable (fun x => ((C.jetAt (ι x)).toPt (Wl x)).r) μ)
    (i4 : Integrable (fun x => (C.jetAt (ι x)).myy + (C.jetAt (ι x)).mzz) μ)
    (i5 : Integrable (fun x => (C.jetAt (ι x)).dPhi) μ)
    (hsx : ∫ x, (C.jetAt (ι x)).myy + (C.jetAt (ι x)).mzz ∂μ ≤ δ)
    (hPhi : ∫ x, (C.jetAt (ι x)).dPhi ∂μ ≤ δ)
    (hX : 0 < ∫ x, (C.jetAt (ι x)).N * ((C.jetAt (ι x)).V ^ 2 * (C.jetAt (ι x)).P2) ∂μ) :
    1 / (18.63 * Pt.K8
        + 4 * max ((∫ x, ((C.jetAt (ι x)).toPt (Wl x)).r ∂μ)
            / (∫ x, (C.jetAt (ι x)).N * ((C.jetAt (ι x)).V ^ 2 * (C.jetAt (ι x)).P2) ∂μ) - 74.2) 0
        + 4 * aF (1153/1000) * δ
            / (∫ x, (C.jetAt (ι x)).N * ((C.jetAt (ι x)).V ^ 2 * (C.jetAt (ι x)).P2) ∂μ)) ≤ H := by
```

### `thmF_lemma2` (WarpF/Main.lean)
```lean
theorem thmF_lemma2 (J : α → Jet) (Wl : ∀ x, (J x).Wall) {H δ : ℝ}
    (hB : ∀ x, (J x).BoostG H) (hN : ∀ x, 0 < (J x).N) (hv : ∀ x, 0 ≤ (J x).v)
    (hH : 0 ≤ H) (hδ : 0 ≤ δ)
    (i1 : Integrable (fun x => (J x).N * (J x).ρ) μ)
    (i2 : Integrable (fun x => (J x).N * ((J x).V ^ 2 * (J x).P2)) μ)
    (i3 : Integrable (fun x => ((J x).toPt (Wl x)).r) μ)
    (i4 : Integrable (fun x => (J x).myy + (J x).mzz) μ)
    (i5 : Integrable (fun x => (J x).dPhi) μ)
    (hsx : ∫ x, (J x).myy + (J x).mzz ∂μ ≤ δ) (hPhi : ∫ x, (J x).dPhi ∂μ ≤ δ)
    (hX : 0 < ∫ x, (J x).N * ((J x).V ^ 2 * (J x).P2) ∂μ) :
    1 / (18.63 * Pt.K8
        + 4 * max ((∫ x, ((J x).toPt (Wl x)).r ∂μ)
            / (∫ x, (J x).N * ((J x).V ^ 2 * (J x).P2) ∂μ) - 74.2) 0
        + 4 * aF (1153/1000) * δ / (∫ x, (J x).N * ((J x).V ^ 2 * (J x).P2) ∂μ)) ≤ H :=
```

### `thmF_limit` (WarpF/TheoremF.lean)
```lean
theorem thmF_limit {H X R a : ℝ} {Xn Rn δn : ℕ → ℝ}
    (hXn : Tendsto Xn atTop (𝓝 X)) (hRn : Tendsto Rn atTop (𝓝 R))
    (hδn : Tendsto δn atTop (𝓝 0)) (hX : 0 < X)
    (h : ∀ n, 1 / (18.63 * Pt.K8 + 4 * max (Rn n / Xn n - 74.2) 0 + 4 * a * δn n / Xn n) ≤ H) :
    1 / (18.63 * Pt.K8 + 4 * max (R / X - 74.2) 0) ≤ H := by
```

### `lemma2` (WarpF/Bridge.lean)
```lean
theorem lemma2 (X : P4) (a b c d : Option (Fin 3)) :
    C.Rframe X a b c d = (C.jetAt X).R a b c d := by
```
