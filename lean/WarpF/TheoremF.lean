import WarpF.Pointwise

/-!
# Theorem F: integration and the final bound

Integrals are over an arbitrary measure `μ` (in the paper: Lebesgue measure on a large
ball `B_L`). The boundary terms enter only through `∫ sx ≤ δ` and `∫ ∂ₓΦ ≤ δ`
(in the paper `δ = o(1)` as `L → ∞` when `c ≥ 0`); `thmF_limit` takes `L → ∞`.
-/

open Real MeasureTheory Filter Topology

namespace WarpF

/-- `cosh ζ sinh ζ` and `tanh ζ` in terms of `b = e^{2ζ}`. -/
noncomputable def cs (b : ℝ) : ℝ := (b - b⁻¹) / 4
noncomputable def tt (b : ℝ) : ℝ := ((b - 2 + b⁻¹) / 4) / cs b

/-- `c(ζ) = 6 + 8√2 + (√2/(cosh ζ sinh ζ)) (3 e^{8ζ}/K₈ + 4 sinh² ζ)`. -/
noncomputable def cF (b : ℝ) : ℝ := 6 + 8 * √2 + 4 * √2 * tt b + 3 * √2 * b ^ 4 / (cs b * Pt.K8)
/-- `d(ζ) = 25 + 2√2(8.75+4) + 9.5√2 − √2 − 1/2 + 16.75√2 tanh ζ`. -/
noncomputable def dF (b : ℝ) : ℝ := 49/2 + 34 * √2 + 67/4 * √2 * tt b
/-- coefficient of the boundary terms. -/
noncomputable def aF (b : ℝ) : ℝ := 4 + 9 * √2 + 11/2 * √2 * tt b

section
variable {α : Type*} [MeasurableSpace α] {μ : Measure α} {P : α → Pt} {H b δ : ℝ}

/-- Integrated chain: `J₁ ≤ c K₈ H J₁ − d X + 𝓡 + a δ`, and (F0) `X ≤ 4 H J₁`. -/
theorem chain
    (hB : ∀ x, (P x).Boost H) (hF : ∀ x, (P x).Fid) (h6 : ∀ x, (P x).F6)
    (hN : ∀ x, 0 < (P x).N) (hρ : ∀ x, 0 ≤ (P x).ρ) (hQ : ∀ x, 0 ≤ (P x).Q)
    (hH : 0 ≤ H) (hb : 1 < b)
    (i1 : Integrable (fun x => (P x).N * (P x).ρ) μ)
    (i2 : Integrable (fun x => (P x).N * (P x).Q) μ)
    (i3 : Integrable (fun x => (P x).r) μ)
    (i4 : Integrable (fun x => (P x).sx) μ)
    (i5 : Integrable (fun x => (P x).dPhi) μ)
    (hsx : ∫ x, (P x).sx ∂μ ≤ δ) (hPhi : ∫ x, (P x).dPhi ∂μ ≤ δ) :
    (∫ x, (P x).N * (P x).ρ ∂μ) ≤ cF b * Pt.K8 * H * (∫ x, (P x).N * (P x).ρ ∂μ)
        - dF b * (∫ x, (P x).N * (P x).Q ∂μ) + (∫ x, (P x).r ∂μ) + aF b * δ
    ∧ (∫ x, (P x).N * (P x).Q ∂μ) ≤ 4 * H * (∫ x, (P x).N * (P x).ρ ∂μ) := by
  have hcs : 0 < cs b := by
    have : b⁻¹ < 1 := inv_lt_one_of_one_lt₀ hb
    unfold cs; linarith
  have hK : Pt.K8 ≠ 0 := by unfold Pt.K8; norm_num
  have htt : 0 ≤ tt b := by
    have h1 : b * b⁻¹ = 1 := mul_inv_cancel₀ (by linarith)
    have h0 : 0 < b⁻¹ := by have : (0:ℝ) < b := by linarith
                            positivity
    have h2 : 0 ≤ (b - 1) * (1 - b⁻¹) := mul_nonneg (by linarith) (by linarith [inv_lt_one_of_one_lt₀ hb])
    unfold tt; apply div_nonneg _ hcs.le; nlinarith
  set A1 := 6 + 8*√2 + 4*√2*tt b
  set A2 := 3*√2*b^4/cs b
  set A3 := dF b
  set A4 := 2 + 5*√2 + 5/2*√2*tt b
  set A5 := 2 + 4*√2 + 3*√2*tt b
  have hm : ∀ x, (P x).N * (P x).ρ ≤ (A1 * Pt.K8 * H + A2 * H) * ((P x).N * (P x).ρ)
      + (-A3) * ((P x).N * (P x).Q) + (P x).r + A4 * (P x).sx + A5 * (P x).dPhi := by
    intro x
    have := Pt.master (hB x) (hF x) (h6 x) (hN x) (hρ x) hH (hQ x) hb
    simp only [A1, A2, A3, A4, A5, dF, tt, cs]
    linarith
  have j1 : Integrable (fun x => (A1 * Pt.K8 * H + A2 * H) * ((P x).N * (P x).ρ)) μ :=
    i1.const_mul _
  have j2 : Integrable (fun x => (-A3) * ((P x).N * (P x).Q)) μ := i2.const_mul _
  have j4 : Integrable (fun x => A4 * (P x).sx) μ := i4.const_mul _
  have j5 : Integrable (fun x => A5 * (P x).dPhi) μ := i5.const_mul _
  have j12 : Integrable (fun x => (A1 * Pt.K8 * H + A2 * H) * ((P x).N * (P x).ρ)
      + (-A3) * ((P x).N * (P x).Q)) μ := j1.add j2
  have j123 : Integrable (fun x => (A1 * Pt.K8 * H + A2 * H) * ((P x).N * (P x).ρ)
      + (-A3) * ((P x).N * (P x).Q) + (P x).r) μ := j12.add i3
  have j1234 : Integrable (fun x => (A1 * Pt.K8 * H + A2 * H) * ((P x).N * (P x).ρ)
      + (-A3) * ((P x).N * (P x).Q) + (P x).r + A4 * (P x).sx) μ := j123.add j4
  have hint : (∫ x, (P x).N * (P x).ρ ∂μ) ≤ ∫ x, ((A1 * Pt.K8 * H + A2 * H) * ((P x).N * (P x).ρ)
      + (-A3) * ((P x).N * (P x).Q) + (P x).r + A4 * (P x).sx + A5 * (P x).dPhi) ∂μ :=
    integral_mono i1 (j1234.add j5) hm
  rw [integral_add j1234 j5, integral_add j123 j4, integral_add j12 i3, integral_add j1 j2,
    integral_const_mul, integral_const_mul, integral_const_mul, integral_const_mul] at hint
  have hA4 : 0 ≤ A4 := by positivity
  have hA5 : 0 ≤ A5 := by positivity
  have e1 := mul_le_mul_of_nonneg_left hsx hA4
  have e2 := mul_le_mul_of_nonneg_left hPhi hA5
  constructor
  · have hc : cF b * Pt.K8 = A1 * Pt.K8 + A2 := by
      simp only [cF, A1, A2]; field_simp
    have ha : aF b = A4 + A5 := by simp only [aF, A4, A5]; ring
    rw [ha, show cF b * Pt.K8 * H = (A1 * Pt.K8 + A2) * H by rw [hc]]
    nlinarith
  · have h0 : ∀ x, (P x).N * (P x).Q ≤ (4 * H) * ((P x).N * (P x).ρ) := by
      intro x
      have := mul_le_mul_of_nonneg_left (Pt.F0 (hB x) (hF x)) (hN x).le
      linarith
    have := integral_mono i2 (i1.const_mul _) h0
    rwa [integral_const_mul] at this

/-- Closing step (pure algebra). -/
lemma closing {J X R H c d a δ K : ℝ} (hX : 0 < X) (hH : 0 ≤ H)
    (ha : 0 ≤ a) (hδ : 0 ≤ δ)
    (h1 : J ≤ c * K * H * J - d * X + R + a * δ) (h2 : X ≤ 4 * H * J) :
    1 / (c * K + 4 * max (R / X - d) 0 + 4 * a * δ / X) ≤ H := by
  have hD : 0 < c * K + 4 * max (R / X - d) 0 + 4 * a * δ / X ∨
      c * K + 4 * max (R / X - d) 0 + 4 * a * δ / X ≤ 0 := lt_or_ge _ _
  have hm : X * max (R / X - d) 0 = max (R - d * X) 0 := by
    rw [mul_max_of_nonneg _ _ hX.le, mul_zero, mul_sub, mul_div_cancel₀ _ hX.ne']; ring_nf
  rcases hD with hD | hD
  · rw [div_le_iff₀ hD]
    -- goal: 1 ≤ H * D ; multiply by X
    have key : X ≤ c * K * H * X + 4 * H * max (R - d * X) 0 + 4 * H * a * δ := by
      have hmax := le_max_left (R - d * X) 0
      have hm0 := le_max_right (R - d * X) 0
      by_cases hcase : 1 ≤ c * K * H
      · have : 0 ≤ H * max (R - d * X) 0 := mul_nonneg hH hm0
        nlinarith [mul_nonneg hH (mul_nonneg ha hδ)]
      · push Not at hcase
        have h3 : J * (1 - c * K * H) ≤ max (R - d * X) 0 + a * δ := by nlinarith
        have h4 : X * (1 - c * K * H) ≤ 4 * H * J * (1 - c * K * H) :=
          mul_le_mul_of_nonneg_right h2 (by linarith)
        nlinarith [mul_le_mul_of_nonneg_left h3 (by positivity : (0:ℝ) ≤ 4 * H)]
    have e : H * (c * K + 4 * max (R / X - d) 0 + 4 * a * δ / X) * X
        = c * K * H * X + 4 * H * (X * max (R / X - d) 0) + 4 * H * a * δ := by
      field_simp
    rw [hm] at e
    have : 1 * X ≤ H * (c * K + 4 * max (R / X - d) 0 + 4 * a * δ / X) * X := by
      rw [e]; linarith
    exact le_of_mul_le_mul_right this hX
  · have : 1 / (c * K + 4 * max (R / X - d) 0 + 4 * a * δ / X) ≤ 0 :=
      div_nonpos_of_nonneg_of_nonpos zero_le_one hD
    linarith

/-- **Theorem F** on a fixed domain, for any `b = e^{2ζ} > 1`. -/
theorem thmF_b
    (hB : ∀ x, (P x).Boost H) (hF : ∀ x, (P x).Fid) (h6 : ∀ x, (P x).F6)
    (hN : ∀ x, 0 < (P x).N) (hρ : ∀ x, 0 ≤ (P x).ρ) (hQ : ∀ x, 0 ≤ (P x).Q)
    (hH : 0 ≤ H) (hb : 1 < b) (hδ : 0 ≤ δ)
    (i1 : Integrable (fun x => (P x).N * (P x).ρ) μ)
    (i2 : Integrable (fun x => (P x).N * (P x).Q) μ)
    (i3 : Integrable (fun x => (P x).r) μ)
    (i4 : Integrable (fun x => (P x).sx) μ)
    (i5 : Integrable (fun x => (P x).dPhi) μ)
    (hsx : ∫ x, (P x).sx ∂μ ≤ δ) (hPhi : ∫ x, (P x).dPhi ∂μ ≤ δ)
    (hX : 0 < ∫ x, (P x).N * (P x).Q ∂μ) :
    1 / (cF b * Pt.K8
        + 4 * max ((∫ x, (P x).r ∂μ) / (∫ x, (P x).N * (P x).Q ∂μ) - dF b) 0
        + 4 * aF b * δ / (∫ x, (P x).N * (P x).Q ∂μ)) ≤ H := by
  obtain ⟨h1, h2⟩ := chain hB hF h6 hN hρ hQ hH hb i1 i2 i3 i4 i5 hsx hPhi
  have hcs : 0 < cs b := by
    have : b⁻¹ < 1 := inv_lt_one_of_one_lt₀ hb
    unfold cs; linarith
  have htt : 0 ≤ tt b := by
    have h1 : b * b⁻¹ = 1 := mul_inv_cancel₀ (by linarith)
    have h2 : 0 ≤ (b - 1) * (1 - b⁻¹) := mul_nonneg (by linarith) (by linarith [inv_lt_one_of_one_lt₀ hb])
    unfold tt; apply div_nonneg _ hcs.le; nlinarith
  have hJ : 0 ≤ ∫ x, (P x).N * (P x).ρ ∂μ :=
    integral_nonneg (fun x => mul_nonneg (hN x).le (hρ x))
  have hK : 0 ≤ Pt.K8 := by unfold Pt.K8; norm_num
  have hcF : 0 ≤ cF b := by unfold cF; positivity
  have haF : 0 ≤ aF b := by unfold aF; positivity
  exact closing hX hH haF hδ (by linarith [h1]) h2

/-! ### The constants at `b = 1153/1000` (`ζ ≈ 0.0712`) -/

lemma sqrt2_lt : √2 < 1.4142136 := by rw [Real.sqrt_lt' (by norm_num)]; norm_num
lemma sqrt2_gt : 1.4142135 < √2 := by rw [Real.lt_sqrt (by norm_num)]; norm_num

lemma cF_le : cF (1153/1000) ≤ 18.63 := by
  have e : cF (1153/1000) = 6 + √2 * (255223940657868937/28594531250000000) := by
    unfold cF tt cs Pt.K8; ring_nf
  rw [e]; nlinarith [sqrt2_lt]
lemma dF_ge : 74.2 ≤ dF (1153/1000) := by
  have e : dF (1153/1000) = 49/2 + √2 * (303059/8612) := by
    unfold dF tt cs; ring_nf
  rw [e]; nlinarith [sqrt2_gt]

/-- The bound with the paper's constants `c_F = 18.63`, `d_F = 74.2`. -/
lemma bound_mono {R X δ a c d : ℝ} (hX : 0 < X) (hδa : 0 ≤ a * δ) (hc : c ≤ 18.63)
    (hd : 74.2 ≤ d) (hc0 : 0 < c) :
    1 / (18.63 * Pt.K8 + 4 * max (R / X - 74.2) 0 + 4 * a * δ / X) ≤
      1 / (c * Pt.K8 + 4 * max (R / X - d) 0 + 4 * a * δ / X) := by
  have hK : 0 < Pt.K8 := by unfold Pt.K8; norm_num
  have h1 : 0 ≤ 4 * a * δ / X := by
    apply div_nonneg _ hX.le; linarith
  have h2 : 0 ≤ max (R / X - d) 0 := le_max_right _ _
  have hD : 0 < c * Pt.K8 + 4 * max (R / X - d) 0 + 4 * a * δ / X := by positivity
  apply one_div_le_one_div_of_le hD
  have : max (R / X - d) 0 ≤ max (R / X - 74.2) 0 := max_le_max (by linarith) le_rfl
  nlinarith

/-- **Theorem F** (fixed domain): `η̃ ≥ 1/(c_F K₈ + 4(𝓡/X − d_F)₊ + 4 a δ / X)`. -/
theorem thmF
    (hB : ∀ x, (P x).Boost H) (hF : ∀ x, (P x).Fid) (h6 : ∀ x, (P x).F6)
    (hN : ∀ x, 0 < (P x).N) (hρ : ∀ x, 0 ≤ (P x).ρ) (hQ : ∀ x, 0 ≤ (P x).Q)
    (hH : 0 ≤ H) (hδ : 0 ≤ δ)
    (i1 : Integrable (fun x => (P x).N * (P x).ρ) μ)
    (i2 : Integrable (fun x => (P x).N * (P x).Q) μ)
    (i3 : Integrable (fun x => (P x).r) μ)
    (i4 : Integrable (fun x => (P x).sx) μ)
    (i5 : Integrable (fun x => (P x).dPhi) μ)
    (hsx : ∫ x, (P x).sx ∂μ ≤ δ) (hPhi : ∫ x, (P x).dPhi ∂μ ≤ δ)
    (hX : 0 < ∫ x, (P x).N * (P x).Q ∂μ) :
    1 / (18.63 * Pt.K8
        + 4 * max ((∫ x, (P x).r ∂μ) / (∫ x, (P x).N * (P x).Q ∂μ) - 74.2) 0
        + 4 * aF (1153/1000) * δ / (∫ x, (P x).N * (P x).Q ∂μ)) ≤ H := by
  have hb : (1:ℝ) < 1153/1000 := by norm_num
  refine le_trans (bound_mono hX ?_ cF_le dF_ge ?_) (thmF_b hB hF h6 hN hρ hQ hH hb hδ
    i1 i2 i3 i4 i5 hsx hPhi hX)
  · apply mul_nonneg _ hδ; unfold aF tt cs; positivity
  · unfold cF tt cs Pt.K8; positivity

end

/-- **Theorem F**, limit `L → ∞`: if on domains `μ n` the bound holds with
`X_n → X > 0`, `𝓡_n → 𝓡`, `δ_n → 0`, then `η̃ ≥ 1/(c_F K₈ + 4(𝓡/X − d_F)₊)`. -/
theorem thmF_limit {H X R a : ℝ} {Xn Rn δn : ℕ → ℝ}
    (hXn : Tendsto Xn atTop (𝓝 X)) (hRn : Tendsto Rn atTop (𝓝 R))
    (hδn : Tendsto δn atTop (𝓝 0)) (hX : 0 < X)
    (h : ∀ n, 1 / (18.63 * Pt.K8 + 4 * max (Rn n / Xn n - 74.2) 0 + 4 * a * δn n / Xn n) ≤ H) :
    1 / (18.63 * Pt.K8 + 4 * max (R / X - 74.2) 0) ≤ H := by
  have hK : 0 < Pt.K8 := by unfold Pt.K8; norm_num
  have hD : 18.63 * Pt.K8 + 4 * max (R / X - 74.2) 0 + 4 * a * 0 / X ≠ 0 := by
    have : 0 ≤ max (R / X - 74.2) 0 := le_max_right _ _
    simp; positivity
  have ht : Tendsto (fun n => 1 / (18.63 * Pt.K8 + 4 * max (Rn n / Xn n - 74.2) 0
      + 4 * a * δn n / Xn n)) atTop
      (𝓝 (1 / (18.63 * Pt.K8 + 4 * max (R / X - 74.2) 0 + 4 * a * 0 / X))) := by
    apply Tendsto.div tendsto_const_nhds _ hD
    apply Tendsto.add
    · apply Tendsto.add tendsto_const_nhds
      apply Tendsto.const_mul
      apply Tendsto.max _ tendsto_const_nhds
      exact (hRn.div hXn hX.ne').sub tendsto_const_nhds
    · exact (tendsto_const_nhds.mul hδn).div hXn hX.ne'
  have := le_of_tendsto' ht h
  simpa using this

/-- Numerical value: `1/(c_F K₈) ≥ 4.63 × 10⁻⁴`. -/
lemma value : (4.63e-4 : ℝ) ≤ 1 / (18.63 * Pt.K8) := by unfold Pt.K8; norm_num

end WarpF
