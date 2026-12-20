import WarpF.F6

/-!
# Curvature norm in the frame of the observer `u = γ n + P`

Boosted orthonormal frame `e'_0 = u`, `e'_i = P_i n + (δ_ij + P_i P_j/(1+γ)) e_j`
(orthonormal when `γ² = 1 + |P|²`, `boost_orth`). `Rmu` is the Frobenius norm of the Riemann
tensor of a jet in that frame (the paper's `|Riem|_{γ̇}`). For a unit-lapse jet whose `∇f` and
`Hess f` are bounded by `A ≤ 1`, `Rmu ≤ 16 (4v²+v) A Ls⁴`, `Ls = 3 + 4L + 3L²` (`Rmu_le`).
-/

open Real

namespace WarpF
namespace Tail

/-- boost matrix: row `a` = frame vector `e'_a` in the Eulerian frame. -/
noncomputable def Λ (γ : ℝ) (P : Fin 3 → ℝ) : Option (Fin 3) → Option (Fin 3) → ℝ
  | none, none => γ
  | none, some j => P j
  | some i, none => P i
  | some i, some j => (if i = j then 1 else 0) + P i * P j / (1 + γ)

/-- `η(e'_a, e'_b)` computed from the rows. -/
noncomputable def gram (γ : ℝ) (P : Fin 3 → ℝ) (a b : Option (Fin 3)) : ℝ :=
  ∑ e, Jet.η e * Λ γ P a e * Λ γ P b e

lemma boost_orth {γ : ℝ} {P : Fin 3 → ℝ} (hγ : 0 ≤ γ) (hn : γ ^ 2 = 1 + (P 0 ^ 2 + P 1 ^ 2 + P 2 ^ 2))
    (a b : Option (Fin 3)) : gram γ P a b = if a = b then Jet.η a else 0 := by
  have h1 : (1 + γ) ≠ 0 := by linarith
  rcases a with _ | i <;> rcases b with _ | k
  · simp [gram, Λ, Jet.η, Fintype.sum_option, Fin.sum_univ_three]; linear_combination (-1 : ℝ) * hn
  · simp [gram, Λ, Jet.η, Fintype.sum_option, Fin.sum_univ_three]
    fin_cases k <;> simp <;> field_simp <;> (first | linear_combination (P 0) * hn | linear_combination (-P 0) * hn | linear_combination (P 1) * hn | linear_combination (-P 1) * hn | linear_combination (P 2) * hn | linear_combination (-P 2) * hn | linear_combination (P 0 * P 0) * hn | linear_combination (-(P 0 * P 0)) * hn | linear_combination (P 0 * P 1) * hn | linear_combination (-(P 0 * P 1)) * hn | linear_combination (P 0 * P 2) * hn | linear_combination (-(P 0 * P 2)) * hn | linear_combination (P 1 * P 0) * hn | linear_combination (-(P 1 * P 0)) * hn | linear_combination (P 1 * P 1) * hn | linear_combination (-(P 1 * P 1)) * hn | linear_combination (P 1 * P 2) * hn | linear_combination (-(P 1 * P 2)) * hn | linear_combination (P 2 * P 0) * hn | linear_combination (-(P 2 * P 0)) * hn | linear_combination (P 2 * P 1) * hn | linear_combination (-(P 2 * P 1)) * hn | linear_combination (P 2 * P 2) * hn | linear_combination (-(P 2 * P 2)) * hn)
  · simp [gram, Λ, Jet.η, Fintype.sum_option, Fin.sum_univ_three]
    fin_cases i <;> simp <;> field_simp <;> (first | linear_combination (P 0) * hn | linear_combination (-P 0) * hn | linear_combination (P 1) * hn | linear_combination (-P 1) * hn | linear_combination (P 2) * hn | linear_combination (-P 2) * hn | linear_combination (P 0 * P 0) * hn | linear_combination (-(P 0 * P 0)) * hn | linear_combination (P 0 * P 1) * hn | linear_combination (-(P 0 * P 1)) * hn | linear_combination (P 0 * P 2) * hn | linear_combination (-(P 0 * P 2)) * hn | linear_combination (P 1 * P 0) * hn | linear_combination (-(P 1 * P 0)) * hn | linear_combination (P 1 * P 1) * hn | linear_combination (-(P 1 * P 1)) * hn | linear_combination (P 1 * P 2) * hn | linear_combination (-(P 1 * P 2)) * hn | linear_combination (P 2 * P 0) * hn | linear_combination (-(P 2 * P 0)) * hn | linear_combination (P 2 * P 1) * hn | linear_combination (-(P 2 * P 1)) * hn | linear_combination (P 2 * P 2) * hn | linear_combination (-(P 2 * P 2)) * hn)
  · simp only [gram, Λ, Jet.η, Fintype.sum_option, Fin.sum_univ_three]
    fin_cases i <;> fin_cases k <;> simp <;> field_simp <;> (first | linear_combination (P 0) * hn | linear_combination (-P 0) * hn | linear_combination (P 1) * hn | linear_combination (-P 1) * hn | linear_combination (P 2) * hn | linear_combination (-P 2) * hn | linear_combination (P 0 * P 0) * hn | linear_combination (-(P 0 * P 0)) * hn | linear_combination (P 0 * P 1) * hn | linear_combination (-(P 0 * P 1)) * hn | linear_combination (P 0 * P 2) * hn | linear_combination (-(P 0 * P 2)) * hn | linear_combination (P 1 * P 0) * hn | linear_combination (-(P 1 * P 0)) * hn | linear_combination (P 1 * P 1) * hn | linear_combination (-(P 1 * P 1)) * hn | linear_combination (P 1 * P 2) * hn | linear_combination (-(P 1 * P 2)) * hn | linear_combination (P 2 * P 0) * hn | linear_combination (-(P 2 * P 0)) * hn | linear_combination (P 2 * P 1) * hn | linear_combination (-(P 2 * P 1)) * hn | linear_combination (P 2 * P 2) * hn | linear_combination (-(P 2 * P 2)) * hn)

/-- Riemann tensor of a jet in the boosted frame. -/
noncomputable def Rb (j : Jet) (γ : ℝ) (P : Fin 3 → ℝ) (a b c d : Option (Fin 3)) : ℝ :=
  ∑ e, ∑ f, ∑ g, ∑ h, Λ γ P a e * Λ γ P b f * Λ γ P c g * Λ γ P d h * j.R e f g h

/-- `|Riem|_u`: Frobenius norm in the boosted frame. -/
noncomputable def Rmu (j : Jet) (γ : ℝ) (P : Fin 3 → ℝ) : ℝ :=
  √(∑ a, ∑ b, ∑ c, ∑ d, Rb j γ P a b c d ^ 2)

section bounds
variable {v w A x y z h : ℝ}

lemma b_E00 (hv : 0 ≤ v) (hA1 : A ≤ 1) (hw : |w| ≤ 2) (hh : |h| ≤ A) (hx : |x| ≤ A) (hy : |y| ≤ A)
    (hz : |z| ≤ A) : |v ^ 2 * (w * h - x ^ 2 + (y ^ 2 + z ^ 2) / 4)| ≤ (4 * v ^ 2 + v) * A := by
  have hA : 0 ≤ A := (abs_nonneg _).trans hh
  have e1 : |w * h| ≤ 2 * A := by rw [abs_mul]; exact mul_le_mul hw hh (abs_nonneg _) (by norm_num)
  have e2 : |x ^ 2| ≤ A := by rw [abs_pow]; nlinarith [abs_nonneg x]
  have e3 : |y ^ 2| ≤ A := by rw [abs_pow]; nlinarith [abs_nonneg y]
  have e4 : |z ^ 2| ≤ A := by rw [abs_pow]; nlinarith [abs_nonneg z]
  have : |w * h - x ^ 2 + (y ^ 2 + z ^ 2) / 4| ≤ 4 * A := by
    have := abs_le.mp e1; have := abs_le.mp e2; have := abs_le.mp e3; have := abs_le.mp e4
    rw [abs_le]; constructor <;> nlinarith
  rw [abs_mul, abs_of_nonneg (sq_nonneg v)]
  nlinarith [mul_le_mul_of_nonneg_left this (sq_nonneg v), mul_nonneg hv hA]

lemma b_E0a (hv : 0 ≤ v) (hA1 : A ≤ 1) (hw : |w| ≤ 2) (hh : |h| ≤ A) (hx : |x| ≤ A)
    (hy : |y| ≤ A) : |v ^ 2 / 2 * (w * h - 2 * x * y)| ≤ (4 * v ^ 2 + v) * A := by
  have hA : 0 ≤ A := (abs_nonneg _).trans hh
  have e1 : |w * h| ≤ 2 * A := by rw [abs_mul]; exact mul_le_mul hw hh (abs_nonneg _) (by norm_num)
  have e2 : |x * y| ≤ A := by
    rw [abs_mul]; nlinarith [abs_nonneg x, abs_nonneg y, mul_le_mul hx hy (abs_nonneg _) hA]
  have : |w * h - 2 * x * y| ≤ 4 * A := by
    have := abs_le.mp e1; have := abs_le.mp e2
    rw [abs_le]; constructor <;> nlinarith
  rw [abs_mul, abs_of_nonneg (by positivity : (0:ℝ) ≤ v ^ 2 / 2)]
  nlinarith [mul_le_mul_of_nonneg_left this (sq_nonneg v), mul_nonneg hv hA]

lemma b_pp {c : ℝ} (hc : |c| ≤ 1) (hv : 0 ≤ v) (hA1 : A ≤ 1) (hx : |x| ≤ A) (hy : |y| ≤ A) :
    |c * v ^ 2 * x * y| ≤ (4 * v ^ 2 + v) * A := by
  have hA : 0 ≤ A := (abs_nonneg _).trans hx
  have e2 : |x * y| ≤ A := by
    rw [abs_mul]; nlinarith [abs_nonneg x, abs_nonneg y, mul_le_mul hx hy (abs_nonneg _) hA]
  have : c * v ^ 2 * x * y = (c * v ^ 2) * (x * y) := by ring
  rw [this, abs_mul, abs_mul, abs_of_nonneg (sq_nonneg v)]
  have : |c| * v ^ 2 * |x * y| ≤ 1 * v ^ 2 * A :=
    mul_le_mul (mul_le_mul_of_nonneg_right hc (sq_nonneg v)) e2 (abs_nonneg _) (by positivity)
  nlinarith [mul_nonneg hv hA]

lemma b_h (hv : 0 ≤ v) (hh : |h| ≤ A) : |v / 2 * h| ≤ (4 * v ^ 2 + v) * A := by
  have hA : 0 ≤ A := (abs_nonneg _).trans hh
  rw [abs_mul, abs_of_nonneg (by positivity : (0:ℝ) ≤ v / 2)]
  nlinarith [mul_le_mul_of_nonneg_left hh (by positivity : (0:ℝ) ≤ v / 2), sq_nonneg v,
    mul_nonneg (sq_nonneg v) hA]

end bounds

lemma prod_sums (x y z u : Option (Fin 3) → ℝ) :
    (∑ e, ∑ f, ∑ g, ∑ h, x e * y f * z g * u h) = (∑ e, x e) * (∑ f, y f) * (∑ g, z g) * (∑ h, u h) := by
  simp only [Fintype.sum_option, Fin.sum_univ_three]; ring

/-- row sums of the boost matrix. -/
lemma row_le {γ L : ℝ} {P : Fin 3 → ℝ} (hγ0 : 0 ≤ γ) (hγ : γ ≤ L) (hP : ∀ i, |P i| ≤ L)
    (a : Option (Fin 3)) : ∑ e, |Λ γ P a e| ≤ 3 + 4 * L + 3 * L ^ 2 := by
  have L0 : 0 ≤ L := hγ0.trans hγ
  have q : ∀ i k, |P i * P k / (1 + γ)| ≤ L ^ 2 := by
    intro i k
    rw [abs_div, abs_of_pos (by linarith : (0:ℝ) < 1 + γ), div_le_iff₀ (by linarith), abs_mul]
    have := mul_le_mul (hP i) (hP k) (abs_nonneg _) L0
    nlinarith [sq_nonneg L]
  have d : ∀ i k, |(if i = k then (1:ℝ) else 0) + P i * P k / (1 + γ)| ≤ 1 + L ^ 2 := by
    intro i k
    refine (abs_add_le _ _).trans (add_le_add ?_ (q i k))
    split_ifs <;> simp
  have h0 := hP 0; have h1 := hP 1; have h2 := hP 2
  rcases a with _ | i
  · simp only [Λ, Fintype.sum_option, Fin.sum_univ_three, abs_of_nonneg hγ0]
    nlinarith [sq_nonneg L]
  · simp only [Λ, Fintype.sum_option, Fin.sum_univ_three]
    have := hP i; have := d i 0; have := d i 1; have := d i 2
    nlinarith [sq_nonneg L]

/-- jet bounds at unit lapse. -/
structure UnitJet (j : Jet) (A : ℝ) : Prop where
  N : j.N = 1
  qx : j.qx = 0
  qy : j.qy = 0
  qz : j.qz = 0
  v : 0 ≤ j.v
  A1 : A ≤ 1
  w : |j.w| ≤ 2
  px : |j.px| ≤ A
  py : |j.py| ≤ A
  pz : |j.pz| ≤ A
  hxx : |j.hxx| ≤ A
  hxy : |j.hxy| ≤ A
  hxz : |j.hxz| ≤ A
  hyy : |j.hyy| ≤ A
  hyz : |j.hyz| ≤ A
  hzz : |j.hzz| ≤ A
  mxx : j.mxx = 0
  mxy : j.mxy = 0
  mxz : j.mxz = 0
  myy : j.myy = 0
  myz : j.myz = 0
  mzz : j.mzz = 0

namespace UnitJet
variable {j : Jet} {A : ℝ} (U : UnitJet j A)
include U

lemma E_le (i k : Fin 3) : |j.E i k| ≤ (4 * j.v ^ 2 + j.v) * A := by
  have hc : |(-(3/4) : ℝ)| ≤ 1 := by norm_num [abs_of_neg]
  fin_cases i <;> fin_cases k
  · have e : j.E 0 0 = j.v ^ 2 * (j.w * j.hxx - j.px ^ 2 + (j.py ^ 2 + j.pz ^ 2) / 4) := by
      simp [Jet.E, Jet.V, U.N, U.qx, U.mxx, Jet.P2]
    simp only [Fin.zero_eta, Fin.isValue]; rw [e]; exact b_E00 U.v U.A1 U.w U.hxx U.px U.py U.pz
  · have e : j.E 0 1 = j.v ^ 2 / 2 * (j.w * j.hxy - 2 * j.px * j.py) := by
      simp [Jet.E, Jet.V, U.N, U.qx, U.mxy, Jet.m, Jet.h, Jet.p] <;> ring
    simp only [Fin.zero_eta, Fin.isValue, Fin.mk_one]; rw [e]; exact b_E0a U.v U.A1 U.w U.hxy U.px U.py
  · have e : j.E 0 2 = j.v ^ 2 / 2 * (j.w * j.hxz - 2 * j.px * j.pz) := by
      simp [Jet.E, Jet.V, U.N, U.qx, U.mxz, Jet.m, Jet.h, Jet.p] <;> ring
    simp only [Fin.zero_eta, Fin.isValue, Fin.reduceFinMk]; rw [e]; exact b_E0a U.v U.A1 U.w U.hxz U.px U.pz
  · have e : j.E 1 0 = j.v ^ 2 / 2 * (j.w * j.hxy - 2 * j.px * j.py) := by
      simp [Jet.E, Jet.V, U.N, U.qx, U.mxy, Jet.m, Jet.h, Jet.p] <;> ring
    simp only [Fin.zero_eta, Fin.isValue, Fin.mk_one]; rw [e]; exact b_E0a U.v U.A1 U.w U.hxy U.px U.py
  · have e : j.E 1 1 = (-(3/4)) * j.v ^ 2 * j.py * j.py := by
      simp [Jet.E, Jet.V, U.N, U.myy, Jet.m, Jet.p] <;> ring
    simp only [Fin.isValue, Fin.mk_one]; rw [e]; exact b_pp hc U.v U.A1 U.py U.py
  · have e : j.E 1 2 = (-(3/4)) * j.v ^ 2 * j.py * j.pz := by
      simp [Jet.E, Jet.V, U.N, U.myz, Jet.m, Jet.p] <;> ring
    simp only [Fin.isValue, Fin.mk_one, Fin.reduceFinMk]; rw [e]; exact b_pp hc U.v U.A1 U.py U.pz
  · have e : j.E 2 0 = j.v ^ 2 / 2 * (j.w * j.hxz - 2 * j.px * j.pz) := by
      simp [Jet.E, Jet.V, U.N, U.qx, U.mxz, Jet.m, Jet.h, Jet.p] <;> ring
    simp only [Fin.zero_eta, Fin.isValue, Fin.reduceFinMk]; rw [e]; exact b_E0a U.v U.A1 U.w U.hxz U.px U.pz
  · have e : j.E 2 1 = (-(3/4)) * j.v ^ 2 * j.pz * j.py := by
      simp [Jet.E, Jet.V, U.N, U.myz, Jet.m, Jet.p] <;> ring
    simp only [Fin.isValue, Fin.mk_one, Fin.reduceFinMk]; rw [e]; exact b_pp hc U.v U.A1 U.pz U.py
  · have e : j.E 2 2 = (-(3/4)) * j.v ^ 2 * j.pz * j.pz := by
      simp [Jet.E, Jet.V, U.N, U.mzz, Jet.m, Jet.p] <;> ring
    simp only [Fin.isValue, Fin.reduceFinMk]; rw [e]; exact b_pp hc U.v U.A1 U.pz U.pz

lemma A0 : 0 ≤ A := (abs_nonneg _).trans U.px
lemma K0 : 0 ≤ (4 * j.v ^ 2 + j.v) * A := mul_nonneg (by have := U.v; positivity) U.A0

lemma B_le (i k l : Fin 3) : |j.B i k l| ≤ (4 * j.v ^ 2 + j.v) * A := by
  have z := U.K0
  fin_cases i <;> fin_cases k <;> fin_cases l <;>
    simp only [Jet.B, Jet.Bxxa, Jet.Baxb, Jet.Bxyz, Jet.V, U.N, U.qx, U.qy, U.qz, Jet.h, Jet.p,
      Jet.q, Fin.isValue, Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk, div_one, mul_zero, zero_mul,
      sub_zero, add_zero, zero_div, abs_zero, Matrix.cons_val, Matrix.cons_val_zero,
      Matrix.cons_val_one, Matrix.cons_val_two, if_true, if_false, one_ne_zero, two_ne_zero,
      neg_zero, mul_neg, neg_mul, abs_neg, Fin.reduceEq, ite_false, ite_true, sub_self,
      zero_sub, Matrix.head_cons, Matrix.tail_cons, Matrix.cons_val_succ] <;>
    first | exact z | exact b_h U.v U.hxx | exact b_h U.v U.hxx | (rw [abs_neg]; exact b_h U.v U.hxx) | exact b_h U.v U.hxy | (rw [abs_neg]; exact b_h U.v U.hxy) | exact b_h U.v U.hxz | (rw [abs_neg]; exact b_h U.v U.hxz) | exact b_h U.v U.hyy | (rw [abs_neg]; exact b_h U.v U.hyy) | exact b_h U.v U.hyz | (rw [abs_neg]; exact b_h U.v U.hyz) | exact b_h U.v U.hzz | (rw [abs_neg]; exact b_h U.v U.hzz)

lemma S_le (i k l n : Fin 3) : |j.S i k l n| ≤ (4 * j.v ^ 2 + j.v) * A := by
  have z := U.K0
  have hc : |(-(1/4) : ℝ)| ≤ 1 := by norm_num [abs_of_neg]
  have gen : ∀ a b : Fin 3, |j.Sab a b| ≤ (4 * j.v ^ 2 + j.v) * A := by
    intro a b
    have pa : |j.p a| ≤ A := by fin_cases a <;> simp [Jet.p, U.px, U.py, U.pz]
    have pb : |j.p b| ≤ A := by fin_cases b <;> simp [Jet.p, U.px, U.py, U.pz]
    have : j.Sab a b = (-(1/4)) * (j.v / j.N) ^ 2 * j.p a * j.p b := by simp [Jet.Sab, Jet.V]
    rw [this, U.N, div_one]; exact b_pp hc U.v U.A1 pa pb
  fin_cases i <;> fin_cases k <;> fin_cases l <;> fin_cases n <;>
    simp only [Jet.S, Fin.isValue, Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk, abs_zero, abs_neg] <;>
    first | exact z | exact gen _ _

lemma R_le (a b c d : Option (Fin 3)) : |j.R a b c d| ≤ (4 * j.v ^ 2 + j.v) * A := by
  have z := U.K0
  rcases a with _ | a <;> rcases b with _ | b <;> rcases c with _ | c <;> rcases d with _ | d <;>
    simp only [Jet.R, abs_neg, abs_zero] <;>
    first | exact z | exact U.E_le _ _ | exact U.B_le _ _ _ | exact U.S_le _ _ _ _

/-- `|Riem|_u ≤ 16 (4v²+v) A (1 + 4L + 3L²)⁴`. -/
theorem Rmu_le {γ L : ℝ} {P : Fin 3 → ℝ} (hγ0 : 0 ≤ γ) (hγ : γ ≤ L) (hP : ∀ i, |P i| ≤ L) :
    Rmu j γ P ≤ 16 * ((4 * j.v ^ 2 + j.v) * A * (3 + 4 * L + 3 * L ^ 2) ^ 4) := by
  set K := (4 * j.v ^ 2 + j.v) * A
  set Ls := 3 + 4 * L + 3 * L ^ 2
  have K0 : 0 ≤ K := U.K0
  have comp : ∀ a b c d, |Rb j γ P a b c d| ≤ K * Ls ^ 4 := by
    intro a b c d
    unfold Rb
    calc _ ≤ ∑ e, ∑ f, ∑ g, ∑ h, |Λ γ P a e * Λ γ P b f * Λ γ P c g * Λ γ P d h * j.R e f g h| := by
          refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun e _ => ?_)
          refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun f _ => ?_)
          refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun g _ => ?_)
          exact Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ e, ∑ f, ∑ g, ∑ h, |Λ γ P a e| * |Λ γ P b f| * |Λ γ P c g| * (|Λ γ P d h| * K) := by
          refine Finset.sum_le_sum fun e _ => Finset.sum_le_sum fun f _ =>
            Finset.sum_le_sum fun g _ => Finset.sum_le_sum fun h _ => ?_
          rw [abs_mul, abs_mul, abs_mul, abs_mul, ← mul_assoc]
          exact mul_le_mul_of_nonneg_left (U.R_le e f g h) (by positivity)
      _ = K * ((∑ e, |Λ γ P a e|) * (∑ f, |Λ γ P b f|) * (∑ g, |Λ γ P c g|) * (∑ h, |Λ γ P d h|)) := by
          rw [← prod_sums]
          simp only [Finset.mul_sum]
          refine Finset.sum_congr rfl (fun e _ => Finset.sum_congr rfl (fun f _ =>
            Finset.sum_congr rfl (fun g _ => Finset.sum_congr rfl (fun h _ => by ring))))
      _ ≤ K * (Ls * Ls * Ls * Ls) := by
          have r := row_le hγ0 hγ hP
          have s0 : ∀ a, 0 ≤ ∑ e, |Λ γ P a e| := fun a => Finset.sum_nonneg (fun _ _ => abs_nonneg _)
          have Ls0 : 0 ≤ Ls := by have := hγ0.trans hγ; positivity
          apply mul_le_mul_of_nonneg_left _ K0
          exact mul_le_mul (mul_le_mul (mul_le_mul (r a) (r b) (s0 b) Ls0) (r c) (s0 c)
            (by positivity)) (r d) (s0 d) (by positivity)
      _ = K * Ls ^ 4 := by ring
  unfold Rmu
  have hs : (∑ a, ∑ b, ∑ c, ∑ d, Rb j γ P a b c d ^ 2) ≤ (16 * (K * Ls ^ 4)) ^ 2 := by
    have : ∀ a b c d, Rb j γ P a b c d ^ 2 ≤ (K * Ls ^ 4) ^ 2 := fun a b c d => by
      have := comp a b c d
      rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) this 2
    calc _ ≤ ∑ _a : Option (Fin 3), ∑ _b : Option (Fin 3), ∑ _c : Option (Fin 3),
          ∑ _d : Option (Fin 3), (K * Ls ^ 4) ^ 2 :=
          Finset.sum_le_sum fun a _ => Finset.sum_le_sum fun b _ =>
            Finset.sum_le_sum fun c _ => Finset.sum_le_sum fun d _ => this a b c d
      _ = (16 * (K * Ls ^ 4)) ^ 2 := by simp; ring
  calc √_ ≤ √((16 * (K * Ls ^ 4)) ^ 2) := Real.sqrt_le_sqrt hs
    _ = 16 * (K * Ls ^ 4) := Real.sqrt_sq (by positivity)

end UnitJet

end Tail
end WarpF
