import Mathlib

/-! Elementary inequalities for square roots of sums of squares. -/

open Real

namespace WarpF

lemma cs4 (a1 a2 a3 a4 b1 b2 b3 b4 : ℝ) :
    a1*b1 + a2*b2 + a3*b3 + a4*b4 ≤
      √(a1^2 + a2^2 + a3^2 + a4^2) * √(b1^2 + b2^2 + b3^2 + b4^2) := by
  rw [← Real.sqrt_mul (by positivity)]
  apply Real.le_sqrt_of_sq_le
  nlinarith [sq_nonneg (a1*b2 - a2*b1), sq_nonneg (a1*b3 - a3*b1), sq_nonneg (a1*b4 - a4*b1),
    sq_nonneg (a2*b3 - a3*b2), sq_nonneg (a2*b4 - a4*b2), sq_nonneg (a3*b4 - a4*b3)]

/-- Minkowski inequality in `ℝ⁴`. -/
lemma mink4 (a1 a2 a3 a4 b1 b2 b3 b4 : ℝ) :
    √((a1+b1)^2 + (a2+b2)^2 + (a3+b3)^2 + (a4+b4)^2) ≤
      √(a1^2 + a2^2 + a3^2 + a4^2) + √(b1^2 + b2^2 + b3^2 + b4^2) := by
  have hc := cs4 a1 a2 a3 a4 b1 b2 b3 b4
  have hA := Real.sq_sqrt (show 0 ≤ a1^2 + a2^2 + a3^2 + a4^2 by positivity)
  have hB := Real.sq_sqrt (show 0 ≤ b1^2 + b2^2 + b3^2 + b4^2 by positivity)
  rw [Real.sqrt_le_left (by positivity)]
  nlinarith

/-- scaling. -/
lemma sqrt4_smul (k a1 a2 a3 a4 : ℝ) :
    √((k*a1)^2 + (k*a2)^2 + (k*a3)^2 + (k*a4)^2) = |k| * √(a1^2 + a2^2 + a3^2 + a4^2) := by
  rw [show (k*a1)^2 + (k*a2)^2 + (k*a3)^2 + (k*a4)^2 = k^2 * (a1^2 + a2^2 + a3^2 + a4^2) by ring,
    Real.sqrt_mul (sq_nonneg k), Real.sqrt_sq_eq_abs]

lemma sqrt_add_le (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) : √(a + b) ≤ √a + √b := by
  rw [Real.sqrt_le_left (by positivity)]
  nlinarith [Real.sq_sqrt ha, Real.sq_sqrt hb, Real.sqrt_nonneg a, Real.sqrt_nonneg b,
    mul_nonneg (Real.sqrt_nonneg a) (Real.sqrt_nonneg b)]

lemma sqrt_add_sq_le (a b : ℝ) (ha : 0 ≤ a) : √(a + b^2) ≤ √a + |b| := by
  have := sqrt_add_le a (b^2) ha (sq_nonneg b)
  rwa [Real.sqrt_sq_eq_abs] at this

end WarpF
