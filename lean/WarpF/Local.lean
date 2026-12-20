import WarpF.Boundary

/-!
# Localized Theorem F (weight `N χ`)

The observer hypothesis `H ≥ η̃` is needed only on a measurable set `K` that carries the
cutoff `χ ≥ 0` (`χ = 0` off `K`); every integral carries the weight `χ`. The boundary terms are
the hypotheses `∫ χ (N_yy + N_zz) ≤ δ`, `∫ χ ∂ₓΦ ≤ δ` (any sign of `c`).
Outside the wall (`∇f` and the transverse Hessian of `f` vanish) the wall structure holds
trivially (`Jet.Wall.flat`), with `𝓡`-integrand `0` there.
-/

open Real MeasureTheory
open scoped ENNReal NNReal

namespace WarpF

/-- Wall structure where `f` is locally constant transversally. -/
def Jet.Wall.flat (j : Jet) (hy : j.py = 0) (hz : j.pz = 0) (h1 : j.hyy = 0) (h2 : j.hyz = 0)
    (h3 : j.hzz = 0) : j.Wall where
  α := 0
  β := 0
  ν := 0
  c1 := 1
  c2 := 0
  Hyy := 0
  Hyz := 0
  Hzz := 0
  unit := by norm_num
  py := by simp [hy]
  pz := by simp [hz]
  hyy := by simp [h1]
  hyz := by simp [h2]
  hzz := by simp [h3]

lemma Jet.Wall.flat_r (j : Jet) (hy : j.py = 0) (hz : j.pz = 0) (h1 : j.hyy = 0)
    (h2 : j.hyz = 0) (h3 : j.hzz = 0) : (j.toPt (Jet.Wall.flat j hy hz h1 h2 h3)).r = 0 := by
  simp [Jet.toPt, Jet.Wall.flat, hy, hz]

namespace Config
variable (C : Config)

section
variable {χ : S → ℝ≥0} (hχ : Measurable χ) {K : Set S} (hK : MeasurableSet K)
  (hχK : ∀ s, s ∉ K → χ s = 0)

/-- the measure `χ d³x`. -/
noncomputable def wμ (χ : S → ℝ≥0) : Measure S := volume.withDensity fun s => (χ s : ℝ≥0∞)

include hK hχK in
lemma wμ_restrict : (wμ χ).restrict K = wμ χ := by
  apply Measure.restrict_eq_self_of_ae_mem
  rw [ae_iff, wμ]
  have e : {a | ¬ a ∈ K} = Kᶜ := rfl
  rw [e, withDensity_apply _ hK.compl]
  have : ∫⁻ a in Kᶜ, (χ a : ℝ≥0∞) = ∫⁻ a in Kᶜ, (0 : ℝ≥0∞) :=
    setLIntegral_congr_fun hK.compl (fun s hs => by simp [hχK s hs])
  rw [this]; simp

include hχ hK hχK in
lemma intK (g : S → ℝ) :
    ∫ x : K, g x.1 ∂((wμ χ).comap Subtype.val) = ∫ s, χ s • g s := by
  rw [integral_subtype_comap hK g, wμ_restrict hK hχK, wμ,
    integral_withDensity_eq_integral_smul hχ]

include hχ hK hχK in
lemma intgK (g : S → ℝ) (h : Integrable (fun s => χ s • g s)) :
    Integrable (fun x : K => g x.1) ((wμ χ).comap Subtype.val) := by
  have : IntegrableOn g K (wμ χ) := by
    rw [IntegrableOn, wμ_restrict hK hχK, wμ]
    exact (integrable_withDensity_iff_integrable_smul hχ).2 h
  exact (integrableOn_iff_comap_subtypeVal hK).1 this

include hχ hK hχK in
/-- **Localized Theorem F.** `H` is needed only on `K ⊇ supp χ`; all integrals carry `χ`. -/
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
  have I := intK hχ hK hχK
  have G := intgK hχ hK hχK
  have eX : (∫ x : K, (C.jetAt (ι x.1)).N * ((C.jetAt (ι x.1)).V ^ 2 * (C.jetAt (ι x.1)).P2)
      ∂((wμ χ).comap Subtype.val)) = ∫ s, χ s • C.Xd s := I C.Xd
  have eR : (∫ x : K, ((C.jetAt (ι x.1)).toPt (Wl x.1)).r ∂((wμ χ).comap Subtype.val))
      = ∫ s, χ s • C.Rd Wl s := I (C.Rd Wl)
  have h := C.thmF_metric (μ := (wμ χ).comap Subtype.val) (fun x : K => ι x.1)
    (fun x => Wl x.1) (fun x => hB x.1 x.2) hv hH hδ
    (G _ i1) (G C.Xd i2) (G (C.Rd Wl) i3) (G _ i4) (G _ i5)
    ((I fun s => (C.jetAt (ι s)).myy + (C.jetAt (ι s)).mzz).trans_le hsx)
    ((I fun s => (C.jetAt (ι s)).dPhi).trans_le hPhi) (by rw [eX]; exact hX)
  rw [eX, eR] at h
  exact h

end
end Config
end WarpF
