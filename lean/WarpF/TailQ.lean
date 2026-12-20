import Mathlib

/-!
# Exponential tails versus Assumption 1 over all admissible segments

Abstract part of the argument after Proposition `prop:grazing` of the paper ("Exponential
tails"). For every large `b` we are given a geodesic segment of half-length
`T = m^{-2/5}`, `m = e^{-λ b}`, parametrized by proper time `τ ∈ [-T, T]`, together with

* `Rm b τ`, the curvature norm `|Riem|_{γ̇}` along it,
* `ρ b τ = -G(γ̇, γ̇)` along it (the energy density seen by the geodesic, `G` the Einstein
  tensor, `8π` times the energy density under the semiclassical equation).

Assumption 1 of the paper, taken over all admissible segments, is the hypothesis `hQ`:
if `T² |Riem|_{γ̇} ≤ ε₀²` along the whole segment, then
`T³ ∫_{-T}^{T} (-G(γ̇,γ̇)) g(τ/T)² dτ ≤ KQ`, with `g(s) = (1 - s²)⁴`
(`KQ = 8π K' ℓ_P² ∫_{-1}^{1} (1-s²)^8 ds`; its value plays no role).
(The condition `ε = T/ℓ_u(p) ≤ ε₀` is the case `τ = 0` of admissibility.)

The far-field estimates of the paper enter as hypotheses:

* `hR`: `|Riem|_{γ̇} ≤ C_R m` on the segment;
* `hlo`: `-G(γ̇,γ̇) ≥ -C_E m² (1+T) - tail(τ)` on the segment, with `tail ≥ 0` and
  `∫ tail ≤ C_T m` (the part `|ξ| > b`, where the paper has `O(m e^{-λ c₃ b})`);
* `hmid`: `-G(γ̇,γ̇) ≥ c₁ m - C_E m² (1+T) - tail(τ)` for `|τ| ≤ min(T, c₂ √b)`
  (where `Δ_⊥ f ≥ c₁' m`).

Conclusion: these are incompatible (`False`), i.e. no `ε₀ > 0` and no finite `KQ` work.
-/

open Real MeasureTheory intervalIntegral Filter

namespace WarpF
namespace Tail

/-- the sampling weight `g(s) = (1 - s²)⁴`. -/
def g (s : ℝ) : ℝ := (1 - s ^ 2) ^ 4

/-- `m = e^{-λ b}`. -/
noncomputable def mm (lam b : ℝ) : ℝ := exp (-(lam * b))
/-- `T = m^{-2/5}`. -/
noncomputable def TT (lam b : ℝ) : ℝ := exp (2 / 5 * (lam * b))

lemma TT_eq_rpow (lam b : ℝ) : TT lam b = mm lam b ^ (-(2 / 5 : ℝ)) := by
  unfold TT mm
  rw [← exp_mul]; congr 1; ring

lemma mm_pos (lam b : ℝ) : 0 < mm lam b := exp_pos _
lemma TT_pos (lam b : ℝ) : 0 < TT lam b := exp_pos _

lemma g_sq_le_one {s : ℝ} (hs : |s| ≤ 1) : g s ^ 2 ≤ 1 := by
  unfold g
  have h1 : 0 ≤ 1 - s ^ 2 := by nlinarith [abs_nonneg s, sq_abs s]
  have h2 : 1 - s ^ 2 ≤ 1 := by nlinarith [sq_nonneg s]
  rw [← pow_mul]
  exact pow_le_one₀ h1 h2

lemma g_sq_ge {s : ℝ} (hs : |s| ≤ 1 / 2) : (3 / 4 : ℝ) ^ 8 ≤ g s ^ 2 := by
  unfold g
  have h1 : 3 / 4 ≤ 1 - s ^ 2 := by nlinarith [abs_nonneg s, sq_abs s]
  rw [← pow_mul]
  exact pow_le_pow_left₀ (by norm_num) h1 _

lemma g_sq_nonneg (s : ℝ) : 0 ≤ g s ^ 2 := sq_nonneg _

/-- The data of the family of segments and the assumed far-field estimates. -/
structure Family where
  lam : ℝ
  c1 : ℝ
  c2 : ℝ
  CE : ℝ
  CR : ℝ
  CT : ℝ
  b0 : ℝ
  hlam : 0 < lam
  hc1 : 0 < c1
  hc2 : 0 < c2
  hCE : 0 ≤ CE
  /-- `-G(γ̇,γ̇)` along the segment of parameter `b`. -/
  ρ : ℝ → ℝ → ℝ
  /-- `|Riem|_{γ̇}` along the segment of parameter `b`. -/
  Rm : ℝ → ℝ → ℝ
  /-- contribution of `|ξ| > b`. -/
  tail : ℝ → ℝ → ℝ
  intρ : ∀ b, b0 ≤ b → IntervalIntegrable (ρ b) volume (-TT lam b) (TT lam b)
  inttail : ∀ b, b0 ≤ b → IntervalIntegrable (tail b) volume (-TT lam b) (TT lam b)
  tail_nonneg : ∀ b, b0 ≤ b → ∀ τ, |τ| ≤ TT lam b → 0 ≤ tail b τ
  tail_int : ∀ b, b0 ≤ b → ∫ τ in (-TT lam b)..(TT lam b), tail b τ ≤ CT * mm lam b
  hR : ∀ b, b0 ≤ b → ∀ τ, |τ| ≤ TT lam b → Rm b τ ≤ CR * mm lam b
  hlo : ∀ b, b0 ≤ b → ∀ τ, |τ| ≤ TT lam b →
    -(CE * mm lam b ^ 2 * (1 + TT lam b)) - tail b τ ≤ ρ b τ
  hmid : ∀ b, b0 ≤ b → ∀ τ, |τ| ≤ TT lam b → |τ| ≤ c2 * √b →
    c1 * mm lam b - CE * mm lam b ^ 2 * (1 + TT lam b) - tail b τ ≤ ρ b τ

/-- Assumption 1 over all admissible segments, for the segments of the family. -/
def AssQ (F : Family) (ε₀ KQ : ℝ) : Prop :=
  ∀ b, F.b0 ≤ b → (∀ τ, |τ| ≤ TT F.lam b → TT F.lam b ^ 2 * F.Rm b τ ≤ ε₀ ^ 2) →
    TT F.lam b ^ 3 * ∫ τ in (-TT F.lam b)..(TT F.lam b), F.ρ b τ * g (τ / TT F.lam b) ^ 2 ≤ KQ

namespace Family
variable (F : Family)

/-- Lower bound for the weighted integral on one segment. -/
lemma int_lower {b : ℝ} (hb : F.b0 ≤ b) (ha : F.c2 * √b ≤ TT F.lam b / 2) :
    F.c1 * mm F.lam b * (3 / 4) ^ 8 * (2 * (F.c2 * √b))
      - 2 * (F.CE * mm F.lam b ^ 2 * (1 + TT F.lam b)) * (2 * TT F.lam b)
      - 2 * (F.CT * mm F.lam b)
      ≤ ∫ τ in (-TT F.lam b)..(TT F.lam b), F.ρ b τ * g (τ / TT F.lam b) ^ 2 := by
  set T := TT F.lam b with hT
  set m := mm F.lam b with hm
  set E := F.CE * m ^ 2 * (1 + T) with hE
  set a := F.c2 * √b with ha'
  have Tpos : 0 < T := TT_pos _ _
  have mpos : 0 < m := mm_pos _ _
  have E0 : 0 ≤ E := by
    have : 0 ≤ 1 + T := by linarith
    exact mul_nonneg (mul_nonneg F.hCE (sq_nonneg m)) this
  have a0 : 0 ≤ a := mul_nonneg F.hc2.le (Real.sqrt_nonneg _)
  have gc : ContinuousOn (fun τ => g (τ / T) ^ 2) (Set.uIcc (-T) T) := by
    have : Continuous (fun τ : ℝ => ((1 - (τ / T) ^ 2) ^ 4) ^ 2) := by fun_prop
    exact this.continuousOn
  have iρ : IntervalIntegrable (fun τ => F.ρ b τ * g (τ / T) ^ 2) volume (-T) T :=
    (F.intρ b hb).mul_continuousOn gc
  have it := F.inttail b hb
  set h : ℝ → ℝ := fun τ => F.ρ b τ * g (τ / T) ^ 2 + 2 * E + 2 * F.tail b τ with hh
  have ih : IntervalIntegrable h volume (-T) T :=
    (iρ.add intervalIntegrable_const).add (it.const_mul 2)
  have key : ∫ τ in (-T)..T, h τ
      = (∫ τ in (-T)..T, F.ρ b τ * g (τ / T) ^ 2) + (T - -T) * (2 * E)
        + 2 * ∫ τ in (-T)..T, F.tail b τ := by
    simp only [hh]
    rw [intervalIntegral.integral_add (iρ.add intervalIntegrable_const) (it.const_mul 2),
      intervalIntegral.integral_add iρ intervalIntegrable_const,
      intervalIntegral.integral_const, intervalIntegral.integral_const_mul, smul_eq_mul]
  -- pointwise bounds
  have gbd : ∀ τ, |τ| ≤ T → 0 ≤ g (τ / T) ^ 2 ∧ g (τ / T) ^ 2 ≤ 1 := by
    intro τ hτ
    refine ⟨g_sq_nonneg _, g_sq_le_one ?_⟩
    rw [abs_div, abs_of_pos Tpos, div_le_one Tpos]; exact hτ
  have h_nonneg : ∀ τ, |τ| ≤ T → 0 ≤ h τ := by
    intro τ hτ
    obtain ⟨g0, g1⟩ := gbd τ hτ
    have lo := F.hlo b hb τ hτ
    have t0 := F.tail_nonneg b hb τ hτ
    simp only [hh]
    rcases le_or_gt 0 (F.ρ b τ) with hρ | hρ
    · nlinarith [mul_nonneg hρ g0]
    · nlinarith [mul_le_mul_of_nonpos_left g1 hρ.le]
  have h_mid : ∀ τ, |τ| ≤ a → F.c1 * m * (3 / 4) ^ 8 ≤ h τ := by
    intro τ hτ
    have hτT : |τ| ≤ T := by linarith
    obtain ⟨g0, g1⟩ := gbd τ hτT
    have g2 : (3 / 4 : ℝ) ^ 8 ≤ g (τ / T) ^ 2 := by
      apply g_sq_ge
      rw [abs_div, abs_of_pos Tpos, div_le_iff₀ Tpos]; linarith
    have mid := F.hmid b hb τ hτT hτ
    have t0 := F.tail_nonneg b hb τ hτT
    have c1m : 0 ≤ F.c1 * m := (mul_pos F.hc1 mpos).le
    simp only [hh]
    rcases le_or_gt 0 (F.ρ b τ) with hρ | hρ
    · have : F.ρ b τ * (3 / 4) ^ 8 ≤ F.ρ b τ * g (τ / T) ^ 2 := mul_le_mul_of_nonneg_left g2 hρ
      nlinarith
    · have := mul_le_mul_of_nonpos_left g1 hρ.le
      have : (3 / 4 : ℝ) ^ 8 ≤ 1 := by norm_num
      nlinarith
  -- integral over the middle piece
  have hsub : ∫ τ in (-a)..a, h τ ≤ ∫ τ in (-T)..T, h τ := by
    apply intervalIntegral.integral_mono_interval (by linarith) (by linarith) (by linarith) _ ih
    rw [Filter.EventuallyLE, ae_restrict_iff' measurableSet_Ioc]
    refine Filter.Eventually.of_forall (fun τ hτ => h_nonneg τ ?_)
    rw [abs_le]; exact ⟨hτ.1.le, hτ.2⟩
  have hmidint : (a - -a) * (F.c1 * m * (3 / 4) ^ 8) ≤ ∫ τ in (-a)..a, h τ := by
    rw [← smul_eq_mul, ← intervalIntegral.integral_const]
    apply intervalIntegral.integral_mono_on (by linarith) intervalIntegrable_const
      (ih.mono_set (by
        rw [Set.uIcc_of_le (by linarith), Set.uIcc_of_le (by linarith)]
        exact Set.Icc_subset_Icc (by linarith) (by linarith)))
    intro τ hτ
    exact h_mid τ (by rw [abs_le]; exact hτ)
  have tl := F.tail_int b hb
  nlinarith

lemma pow_TT_mm (lam b : ℝ) (k l : ℕ) :
    TT lam b ^ k * mm lam b ^ l = exp ((2 / 5 * k - l) * (lam * b)) := by
  unfold TT mm
  rw [← Real.exp_nat_mul, ← Real.exp_nat_mul, ← exp_add]; congr 1; ring

/-- **Exponential tails are incompatible with Assumption 1 over all admissible segments.**
For no `ε₀ > 0` and no finite `KQ` does Assumption 1 hold on the segments of the family. -/
theorem not_assQ {ε₀ KQ : ℝ} (hε : 0 < ε₀) : ¬ AssQ F ε₀ KQ := by
  intro hQ
  have lam := F.hlam
  set g0 : ℝ := (3 / 4) ^ 8 with hg0
  have g0pos : 0 < g0 := by norm_num [hg0]
  set K : ℝ := 2 * F.c1 * F.c2 * g0 with hK
  have Kpos : 0 < K := by have := F.hc1; have := F.hc2; positivity
  set M : ℝ := |KQ| + 8 * F.CE + 2 * |F.CT| + 1 with hM
  set B : ℝ := M / K with hB
  set b : ℝ := max (max F.b0 1) (max (50 * F.c2 / F.lam ^ 2) (max (B ^ 2)
    (5 * |F.CR| / (F.lam * ε₀ ^ 2)))) with hbdef
  have hb0 : F.b0 ≤ b := le_trans (le_max_left _ _) (le_max_left _ _)
  have hb1 : 1 ≤ b := le_trans (le_max_right _ _) (le_max_left _ _)
  have hb2 : 50 * F.c2 / F.lam ^ 2 ≤ b := le_trans (le_max_left _ _) (le_max_right _ _)
  have hb3 : B ^ 2 ≤ b :=
    le_trans (le_max_left _ _) (le_trans (le_max_right _ _) (le_max_right _ _))
  have hb4 : 5 * |F.CR| / (F.lam * ε₀ ^ 2) ≤ b :=
    le_trans (le_max_right _ _) (le_trans (le_max_right _ _) (le_max_right _ _))
  set T := TT F.lam b with hT
  set m := mm F.lam b with hm
  have Tpos : 0 < T := TT_pos _ _
  have mpos : 0 < m := mm_pos _ _
  have y0 : 0 ≤ F.lam * b := by positivity
  -- (1) the sampling length exceeds `2 c₂ √b`
  have ha : F.c2 * √b ≤ T / 2 := by
    have s1 : √b ≤ b := by
      rw [Real.sqrt_le_left (by linarith)]; nlinarith
    have e1 : F.lam * b / 5 ≤ exp (F.lam * b / 5) := by
      have := Real.add_one_le_exp (F.lam * b / 5); linarith
    have e2 : T = exp (F.lam * b / 5) ^ 2 := by
      rw [hT, TT, ← Real.exp_nat_mul]; congr 1; push_cast; ring
    have e3 : (F.lam * b / 5) ^ 2 ≤ T := by
      rw [e2]; exact pow_le_pow_left₀ (by positivity) e1 2
    have e4 : 50 * F.c2 ≤ F.lam ^ 2 * b := by
      rw [div_le_iff₀ (by positivity)] at hb2; linarith
    have := F.hc2
    nlinarith [mul_le_mul_of_nonneg_left s1 this.le]
  -- (2) admissibility
  have adm : ∀ τ, |τ| ≤ T → T ^ 2 * F.Rm b τ ≤ ε₀ ^ 2 := by
    intro τ hτ
    have r := F.hR b hb0 τ hτ
    have p1 : T ^ 2 * (F.CR * m) = F.CR * exp (-(F.lam * b) / 5) := by
      have := pow_TT_mm F.lam b 2 1
      rw [pow_one] at this
      rw [mul_comm F.CR, ← mul_assoc, ← hT, ← hm] at *
      rw [this]; ring_nf
    have e1 : F.lam * b / 5 ≤ exp (F.lam * b / 5) := by
      have := Real.add_one_le_exp (F.lam * b / 5); linarith
    have e5 : |F.CR| ≤ ε₀ ^ 2 * (F.lam * b / 5) := by
      rw [div_le_iff₀ (by positivity)] at hb4; nlinarith
    have e6 : F.CR * exp (-(F.lam * b) / 5) ≤ ε₀ ^ 2 := by
      have ex : exp (-(F.lam * b) / 5) * exp (F.lam * b / 5) = 1 := by
        rw [← exp_add]; ring_nf; exact exp_zero
      have ep := exp_pos (-(F.lam * b) / 5)
      have : F.CR * exp (-(F.lam * b) / 5) ≤ |F.CR| * exp (-(F.lam * b) / 5) :=
        mul_le_mul_of_nonneg_right (le_abs_self _) ep.le
      nlinarith [mul_le_mul_of_nonneg_left e1 (sq_nonneg ε₀),
        mul_le_mul_of_nonneg_right e5 ep.le]
    calc T ^ 2 * F.Rm b τ ≤ T ^ 2 * (F.CR * m) := mul_le_mul_of_nonneg_left r (by positivity)
      _ = F.CR * exp (-(F.lam * b) / 5) := p1
      _ ≤ ε₀ ^ 2 := e6
  have hq := hQ b hb0 adm
  have low := F.int_lower hb0 ha
  rw [← hg0] at low
  simp only [← hT, ← hm] at low hq
  -- (3) exponents
  have X1 : T ^ 3 * m = exp (F.lam * b / 5) := by
    have := pow_TT_mm F.lam b 3 1; rw [pow_one] at this; rw [this]; congr 1; push_cast; ring
  have X2 : T ^ 4 * m ^ 2 ≤ 1 := by
    rw [pow_TT_mm]; apply exp_le_one_iff.mpr; push_cast; nlinarith
  have X3 : T ^ 5 * m ^ 2 = 1 := by rw [pow_TT_mm]; push_cast; norm_num
  have X1ge : 1 ≤ T ^ 3 * m := by rw [X1]; exact one_le_exp (by positivity)
  have sb : B ≤ √b := by
    calc B ≤ |B| := le_abs_self B
      _ = √(B ^ 2) := (Real.sqrt_sq_eq_abs B).symm
      _ ≤ √b := Real.sqrt_le_sqrt hb3
  have KB : M ≤ K * √b := by
    have : K * B = M := by rw [hB]; field_simp
    nlinarith
  -- T³ × (lower bound)
  have expand : T ^ 3 * (F.c1 * m * g0 * (2 * (F.c2 * √b))
      - 2 * (F.CE * m ^ 2 * (1 + T)) * (2 * T) - 2 * (F.CT * m))
      = (T ^ 3 * m) * (K * √b - 2 * F.CT) - 4 * F.CE * (T ^ 4 * m ^ 2 + T ^ 5 * m ^ 2) := by
    rw [hK]; ring
  have CE0 := F.hCE
  have big : KQ < T ^ 3 * (F.c1 * m * g0 * (2 * (F.c2 * √b))
      - 2 * (F.CE * m ^ 2 * (1 + T)) * (2 * T) - 2 * (F.CT * m)) := by
    rw [expand, X3]
    have t1 : K * √b - 2 * F.CT ≥ |KQ| + 8 * F.CE + 1 := by
      have := le_abs_self F.CT; rw [hM] at KB; linarith
    have t2 : 0 ≤ K * √b - 2 * F.CT := by have := abs_nonneg KQ; linarith
    have t3 : K * √b - 2 * F.CT ≤ (T ^ 3 * m) * (K * √b - 2 * F.CT) :=
      le_mul_of_one_le_left t2 X1ge
    have t4 : 4 * F.CE * (T ^ 4 * m ^ 2 + 1) ≤ 8 * F.CE := by
      have h2 : T ^ 4 * m ^ 2 + 1 ≤ 2 := by linarith
      have := mul_le_mul_of_nonneg_left h2 (by linarith : (0:ℝ) ≤ 4 * F.CE)
      linarith
    have := le_abs_self KQ
    linarith
  have : T ^ 3 * (F.c1 * m * g0 * (2 * (F.c2 * √b))
      - 2 * (F.CE * m ^ 2 * (1 + T)) * (2 * T) - 2 * (F.CT * m))
      ≤ T ^ 3 * ∫ τ in (-T)..T, F.ρ b τ * g (τ / T) ^ 2 :=
    mul_le_mul_of_nonneg_left low (by positivity)
  exact absurd (lt_of_lt_of_le big (this.trans hq)) (lt_irrefl _)

end Family
end Tail
end WarpF
