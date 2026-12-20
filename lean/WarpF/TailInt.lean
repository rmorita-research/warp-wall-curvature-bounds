import Mathlib

/-! The integral of the exponential tail along the segment. -/

open Real MeasureTheory intervalIntegral Set

namespace WarpF
namespace Tail

lemma int_exp_pos {c T : ℝ} (hc : 0 < c) (hT : 0 ≤ T) :
    ∫ τ in (0:ℝ)..T, exp (-(c * |τ|)) ≤ 1 / c := by
  have e : ∫ τ in (0:ℝ)..T, exp (-(c * |τ|)) = ∫ τ in (0:ℝ)..T, exp (-(c * τ)) := by
    apply intervalIntegral.integral_congr
    intro τ hτ
    rw [uIcc_of_le hT] at hτ
    simp [abs_of_nonneg hτ.1]
  rw [e, intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun τ => -exp (-(c * τ)) / c)]
  · have := exp_pos (-(c * T))
    simp only [mul_zero, neg_zero, exp_zero]
    have : -exp (-(c * T)) / c - -1 / c = (1 - exp (-(c * T))) / c := by ring
    rw [this]
    exact div_le_div_of_nonneg_right (by linarith) hc.le
  · intro x _
    have := ((hasDerivAt_id x).const_mul c).neg.exp.neg.div_const c
    convert this using 1
    · funext y; simp
    · simp; field_simp
  · exact (by fun_prop : Continuous fun τ : ℝ => exp (-(c * τ))).intervalIntegrable _ _

lemma int_exp_abs {c T : ℝ} (hc : 0 < c) (hT : 0 ≤ T) :
    ∫ τ in (-T)..T, exp (-(c * |τ|)) ≤ 2 / c := by
  have cont : Continuous fun τ : ℝ => exp (-(c * |τ|)) := by fun_prop
  rw [← intervalIntegral.integral_add_adjacent_intervals (b := 0) (cont.intervalIntegrable _ _)
    (cont.intervalIntegrable _ _)]
  have h1 : ∫ τ in (-T)..0, exp (-(c * |τ|)) = ∫ τ in (0:ℝ)..T, exp (-(c * |τ|)) := by
    have := intervalIntegral.integral_comp_neg (a := 0) (b := T) (fun τ => exp (-(c * |τ|)))
    simp only [abs_neg, neg_zero] at this
    rw [this]
  rw [h1]
  have := int_exp_pos hc hT
  have e : 2 / c = 1 / c + 1 / c := by ring
  linarith

/-- `∫ e^{-k|ξ(τ)|} ≤ 2/(k k₀)` when `|ξ(τ)| ≥ k₀|τ|`. -/
lemma int_tail {ξ : ℝ → ℝ} {k k0 T : ℝ} (hk : 0 < k) (hk0 : 0 < k0) (hT : 0 ≤ T)
    (hcont : ContinuousOn ξ (Icc (-T) T)) (hlin : ∀ τ ∈ Icc (-T) T, k0 * |τ| ≤ |ξ τ|) :
    ∫ τ in (-T)..T, exp (-(k * |ξ τ|)) ≤ 2 / (k * k0) := by
  have c2 : Continuous fun τ : ℝ => exp (-((k * k0) * |τ|)) := by fun_prop
  calc _ ≤ ∫ τ in (-T)..T, exp (-((k * k0) * |τ|)) := by
        apply intervalIntegral.integral_mono_on (by linarith)
        · apply ContinuousOn.intervalIntegrable
          rw [uIcc_of_le (by linarith)]
          exact (hcont.abs.const_smul k).neg.rexp
        · exact c2.intervalIntegrable _ _
        · intro τ hτ
          apply exp_le_exp.mpr
          have := mul_le_mul_of_nonneg_left (hlin τ hτ) hk.le
          nlinarith
    _ ≤ 2 / (k * k0) := int_exp_abs (by positivity) hT

end Tail
end WarpF
