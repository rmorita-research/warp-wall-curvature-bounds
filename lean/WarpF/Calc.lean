import Mathlib

/-! Partial derivatives on `ℝ⁴` and the rules used to compute them. -/

open Real

namespace WarpF

abbrev P4 := Fin 4 → ℝ

/-- coordinate basis vector. -/
noncomputable def ev (i : Fin 4) : P4 := Pi.single i 1

/-- partial derivative `∂_i F (X)`. -/
noncomputable def pd (i : Fin 4) (F : P4 → ℝ) (X : P4) : ℝ := fderiv ℝ F X (ev i)

variable {F G : P4 → ℝ} {X : P4} {i : Fin 4}

lemma pd_add (hF : DifferentiableAt ℝ F X) (hG : DifferentiableAt ℝ G X) :
    pd i (fun Z => F Z + G Z) X = pd i F X + pd i G X := by
  simp [pd, fderiv_fun_add hF hG]

lemma pd_sub (hF : DifferentiableAt ℝ F X) (hG : DifferentiableAt ℝ G X) :
    pd i (fun Z => F Z - G Z) X = pd i F X - pd i G X := by
  simp [pd, fderiv_fun_sub hF hG]

lemma pd_mul (hF : DifferentiableAt ℝ F X) (hG : DifferentiableAt ℝ G X) :
    pd i (fun Z => F Z * G Z) X = pd i F X * G X + F X * pd i G X := by
  simp [pd, fderiv_fun_mul hF hG]; ring

lemma pd_const (c : ℝ) : pd i (fun _ => c) X = 0 := by simp [pd]

lemma pd_const_mul (c : ℝ) (hF : DifferentiableAt ℝ F X) :
    pd i (fun Z => c * F Z) X = c * pd i F X := by
  simp [pd, fderiv_const_mul hF]

lemma pd_inv (hF : DifferentiableAt ℝ F X) (h0 : F X ≠ 0) :
    pd i (fun Z => (F Z)⁻¹) X = -(pd i F X) / (F X)^2 := by
  have h := (hasDerivAt_inv h0).comp_hasFDerivAt X hF.hasFDerivAt
  have e : (fun Z => (F Z)⁻¹) = (fun y : ℝ => y⁻¹) ∘ F := rfl
  rw [pd, e, h.fderiv]
  simp only [ContinuousLinearMap.smul_apply, smul_eq_mul]
  field_simp
  rfl

lemma pd_sum (A : Fin 4 → P4 → ℝ) (hA : ∀ l, DifferentiableAt ℝ (A l) X) :
    pd i (fun Z => ∑ l, A l Z) X = ∑ l, pd i (A l) X := by
  unfold pd
  rw [fderiv_fun_sum (fun l _ => hA l)]
  simp

end WarpF

namespace WarpF

lemma pd_pd (F : P4 → ℝ) (hF : ContDiff ℝ 2 F) (k m : Fin 4) (X : P4) :
    pd k (pd m F) X = fderiv ℝ (fderiv ℝ F) X (ev k) (ev m) := by
  have h := (hF.fderiv_right (m := 1) (by norm_num)).differentiable (by norm_num)
  unfold pd
  rw [fderiv_clm_apply (h X) (differentiableAt_const _)]
  simp

lemma pd_symm (F : P4 → ℝ) (hF : ContDiff ℝ 2 F) (k m : Fin 4) (X : P4) :
    pd k (pd m F) X = pd m (pd k F) X := by
  rw [pd_pd F hF, pd_pd F hF]
  exact (hF.contDiffAt.isSymmSndFDerivAt (by simp)) _ _

lemma pd_sq {F : P4 → ℝ} {X : P4} {i : Fin 4} (hF : DifferentiableAt ℝ F X) :
    pd i (fun Z => (F Z)^2) X = 2 * F X * pd i F X := by
  have := pd_mul (i := i) hF hF
  simp only [sq] at *; rw [this]; ring

end WarpF

namespace WarpF
lemma pd_neg {F : P4 → ℝ} {X : P4} {i : Fin 4} :
    pd i (fun Z => -F Z) X = -pd i F X := by
  simp [pd, fderiv_neg]
end WarpF
