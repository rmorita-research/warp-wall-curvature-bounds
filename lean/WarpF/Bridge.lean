import WarpF.Lemma2Alg
import WarpF.Calc

/-!
# Lemma 2 from actual derivatives of the metric

`f, N : ℝ⁴ → ℝ` are `C²` functions of the comoving coordinates `(t, ξ, y, z)` that do not
depend on `t`. The metric is `ds² = -N² dt² + (dξ + v(1-f) dt)² + dy² + dz²`
(this is eq:metric with `ξ = x - v t`). Christoffel symbols and the Riemann tensor are
defined with genuine (Fréchet) partial derivatives; we show that the Eulerian-frame
components equal `Jet.R` of the 2-jet of `f, N` at the point.
-/

open Real

namespace WarpF

structure Config where
  f : P4 → ℝ
  N : P4 → ℝ
  v : ℝ
  cf : ContDiff ℝ 2 f
  cN : ContDiff ℝ 2 N
  tf : ∀ X, pd 0 f X = 0
  tN : ∀ X, pd 0 N X = 0
  Npos : ∀ X, 0 < N X

namespace Config
variable (C : Config)

/-- 2-jet of `f, N` at `X` (`h_ab = ∂_a ∂_b f`, `m_ab = ∂_a ∂_b N`). -/
noncomputable def jetAt (X : P4) : Jet where
  N := C.N X
  v := C.v
  w := 1 - C.f X
  px := pd 1 C.f X
  py := pd 2 C.f X
  pz := pd 3 C.f X
  hxx := pd 1 (pd 1 C.f) X
  hxy := pd 1 (pd 2 C.f) X
  hxz := pd 1 (pd 3 C.f) X
  hyy := pd 2 (pd 2 C.f) X
  hyz := pd 2 (pd 3 C.f) X
  hzz := pd 3 (pd 3 C.f) X
  qx := pd 1 C.N X
  qy := pd 2 C.N X
  qz := pd 3 C.N X
  mxx := pd 1 (pd 1 C.N) X
  mxy := pd 1 (pd 2 C.N) X
  mxz := pd 1 (pd 3 C.N) X
  myy := pd 2 (pd 2 C.N) X
  myz := pd 2 (pd 3 C.N) X
  mzz := pd 3 (pd 3 C.N) X

noncomputable def g00 (X : P4) : ℝ := -(C.N X)^2 + C.v^2 * (1 - C.f X)^2
noncomputable def g01 (X : P4) : ℝ := C.v * (1 - C.f X)

/-- the metric `g_{ij}(X)`. -/
noncomputable def g (X : P4) : Fin 4 → Fin 4 → ℝ :=
  ![![C.g00 X, C.g01 X, 0, 0], ![C.g01 X, 1, 0, 0], ![0, 0, 1, 0], ![0, 0, 0, 1]]

/-- the inverse metric (matrix inverse). -/
noncomputable def gi (X : P4) : Matrix (Fin 4) (Fin 4) ℝ := (Matrix.of (C.g X))⁻¹

/-- Christoffel symbols `Γ^r_{mn}`. -/
noncomputable def Γ (X : P4) (r m n : Fin 4) : ℝ :=
  (1/2) * ∑ l, C.gi X r l * (pd m (fun Y => C.g Y l n) X + pd n (fun Y => C.g Y l m) X
    - pd l (fun Y => C.g Y m n) X)

/-- Riemann tensor `R^r_{smn} = ∂_m Γ^r_{ns} − ∂_n Γ^r_{ms} + Γ^r_{ml}Γ^l_{ns} − Γ^r_{nl}Γ^l_{ms}`. -/
noncomputable def Rup (X : P4) (r s m n : Fin 4) : ℝ :=
  pd m (fun Y => C.Γ Y r n s) X - pd n (fun Y => C.Γ Y r m s) X
    + ∑ l, (C.Γ X r m l * C.Γ X l n s - C.Γ X r n l * C.Γ X l m s)

noncomputable def Rdn (X : P4) (r s m n : Fin 4) : ℝ := ∑ l, C.g X r l * C.Rup X l s m n

/-- Eulerian-frame components. -/
noncomputable def Rframe (X : P4) (a b c d : Option (Fin 3)) : ℝ :=
  ∑ r, ∑ s, ∑ m, ∑ n, (C.jetAt X).eF a r * (C.jetAt X).eF b s * (C.jetAt X).eF c m
    * (C.jetAt X).eF d n * C.Rdn X r s m n

/-! ### Regularity -/

lemma df : Differentiable ℝ C.f := C.cf.differentiable (by norm_num)
lemma dN : Differentiable ℝ C.N := C.cN.differentiable (by norm_num)
lemma dpf (k : Fin 4) : Differentiable ℝ (pd k C.f) := by
  have h := (C.cf.fderiv_right (m := 1) (by norm_num)).differentiable (by norm_num)
  exact fun X => (h X).clm_apply (differentiableAt_const _)
lemma dpN (k : Fin 4) : Differentiable ℝ (pd k C.N) := by
  have h := (C.cN.fderiv_right (m := 1) (by norm_num)).differentiable (by norm_num)
  exact fun X => (h X).clm_apply (differentiableAt_const _)


lemma Nne (X : P4) : C.N X ≠ 0 := (C.Npos X).ne'

/-! ### Jets -/

lemma pd0f (l : Fin 4) (X : P4) : pd l (pd 0 C.f) X = 0 := by
  rw [show pd 0 C.f = fun _ => 0 from funext C.tf]; exact pd_const 0
lemma pd0N (l : Fin 4) (X : P4) : pd l (pd 0 C.N) X = 0 := by
  rw [show pd 0 C.N = fun _ => 0 from funext C.tN]; exact pd_const 0

lemma Df_eq (X : P4) (k : Fin 4) : (C.jetAt X).Df k = pd k C.f X := by
  fin_cases k <;> simp [Jet.Df, jetAt, C.tf]
lemma DN_eq (X : P4) (k : Fin 4) : (C.jetAt X).DN k = pd k C.N X := by
  fin_cases k <;> simp [Jet.DN, jetAt, C.tN]
lemma Hf_eq (X : P4) (k l : Fin 4) : (C.jetAt X).Hf k l = pd k (pd l C.f) X := by
  have s := pd_symm C.f C.cf
  fin_cases k <;> fin_cases l <;> simp [Jet.Hf, jetAt, pd0f, s 0]
  all_goals first | rfl | (rw [s]) | skip
lemma HN_eq (X : P4) (k l : Fin 4) : (C.jetAt X).HN k l = pd k (pd l C.N) X := by
  have s := pd_symm C.N C.cN
  fin_cases k <;> fin_cases l <;> simp [Jet.HN, jetAt, pd0N, s 0]
  all_goals first | rfl | (rw [s]) | skip

/-! ### Metric, inverse, first and second derivatives -/

lemma g_eq (X : P4) : C.g X = (C.jetAt X).gC := by
  funext i j; fin_cases i <;> fin_cases j <;> simp [g, g00, g01, Jet.gC, jetAt]

lemma gi_eq (X : P4) : C.gi X = Matrix.of (C.jetAt X).giC := by
  have h : Matrix.of (C.g X) * Matrix.of (C.jetAt X).giC = 1 := by
    ext i k
    rw [Matrix.mul_apply]; simp only [Matrix.of_apply]; rw [g_eq]
    rw [Jet.g_mul_gi _ (C.Nne X), Matrix.one_apply]
  unfold gi; exact Matrix.inv_eq_right_inv h

lemma pd_g00 (k : Fin 4) (X : P4) :
    pd k C.g00 X = -2 * C.N X * pd k C.N X - 2 * C.v^2 * (1 - C.f X) * pd k C.f X := by
  have hf := C.df; have hN := C.dN
  unfold g00
  rw [pd_add (by fun_prop) (by fun_prop), pd_neg, pd_sq (hN X), pd_const_mul _ (by fun_prop),
    pd_sq (by fun_prop), pd_sub (by fun_prop) (hf X), pd_const]
  ring

lemma pd_g01 (k : Fin 4) (X : P4) : pd k C.g01 X = -C.v * pd k C.f X := by
  have hf := C.df
  unfold g01
  rw [pd_const_mul _ (by fun_prop), pd_sub (by fun_prop) (hf X), pd_const]; ring

/-- `∂_k g_{ij}` as explicit functions. -/
noncomputable def dgF (m : Fin 4) (Y : P4) : Fin 4 → Fin 4 → ℝ :=
  ![![(-2) * (C.N Y * pd m C.N Y) - (2 * C.v^2) * ((1 - C.f Y) * pd m C.f Y),
      (-C.v) * pd m C.f Y, 0, 0], ![(-C.v) * pd m C.f Y, 0, 0, 0], ![0, 0, 0, 0], ![0, 0, 0, 0]]

lemma dg_eq' (Y : P4) (m i j : Fin 4) : pd m (fun Z => C.g Z i j) Y = C.dgF m Y i j := by
  fin_cases i <;> fin_cases j <;> simp [g, dgF, pd_const]
  · rw [show (fun Z => C.g00 Z) = C.g00 from rfl, pd_g00]; ring
  · rw [show (fun Z => C.g01 Z) = C.g01 from rfl, pd_g01]; ring
  · rw [show (fun Z => C.g01 Z) = C.g01 from rfl, pd_g01]; ring

lemma dgF_jet (Y : P4) (m i j : Fin 4) : C.dgF m Y i j = (C.jetAt Y).dgC m i j := by
  have e1 := C.Df_eq Y m; have e2 := C.DN_eq Y m
  fin_cases i <;> fin_cases j <;> simp [dgF, Jet.dgC] <;> rw [e1] <;> (try rw [e2]) <;>
    (try simp [jetAt]) <;> ring

lemma dg_eq (X : P4) (k i j : Fin 4) : pd k (fun Y => C.g Y i j) X = (C.jetAt X).dgC k i j := by
  rw [dg_eq', dgF_jet]

lemma dg_fun (m i j : Fin 4) : (fun Y => pd m (fun Z => C.g Z i j) Y) = fun Y => C.dgF m Y i j := by
  funext Y; rw [dg_eq']

lemma dg_diff (m i j : Fin 4) : Differentiable ℝ (fun Y => pd m (fun Z => C.g Z i j) Y) := by
  rw [dg_fun]
  have hf := C.df; have hN := C.dN; have hpf := C.dpf m; have hpN := C.dpN m
  fin_cases i <;> fin_cases j <;> simp [dgF] <;> fun_prop

lemma dgF_ite (m : Fin 4) (Y : P4) (i j : Fin 4) : C.dgF m Y i j =
    if i = 0 ∧ j = 0 then (-2) * (C.N Y * pd m C.N Y) - (2 * C.v^2) * ((1 - C.f Y) * pd m C.f Y)
    else if (i = 0 ∧ j = 1) ∨ (i = 1 ∧ j = 0) then (-C.v) * pd m C.f Y else 0 := by
  fin_cases i <;> fin_cases j <;> simp [dgF]

lemma ddg_eq (X : P4) (k m i j : Fin 4) :
    pd k (fun Y => pd m (fun Z => C.g Z i j) Y) X = (C.jetAt X).ddgC k m i j := by
  rw [dg_fun]
  have hf := C.df; have hN := C.dN; have hpf := C.dpf m; have hpN := C.dpN m
  have eHf := C.Hf_eq X k m; have eHN := C.HN_eq X k m
  have eDf := C.Df_eq X m; have eDN := C.DN_eq X m
  have eDf' := C.Df_eq X k; have eDN' := C.DN_eq X k
  have a00 : pd k (fun Y => (-2) * (C.N Y * pd m C.N Y) - (2 * C.v^2) * ((1 - C.f Y) * pd m C.f Y)) X
      = (-2) * (pd k C.N X * pd m C.N X + C.N X * pd k (pd m C.N) X)
        - (2 * C.v^2) * ((-pd k C.f X) * pd m C.f X + (1 - C.f X) * pd k (pd m C.f) X) := by
    rw [pd_sub (by fun_prop) (by fun_prop), pd_const_mul _ (by fun_prop), pd_mul (hN X) (hpN X),
      pd_const_mul _ (by fun_prop), pd_mul (by fun_prop) (hpf X), pd_sub (by fun_prop) (hf X),
      pd_const]; ring
  have a01 : pd k (fun Y => (-C.v) * pd m C.f Y) X = (-C.v) * pd k (pd m C.f) X :=
    pd_const_mul _ (hpf X)
  simp only [dgF_ite]
  fin_cases i <;> fin_cases j <;> simp only [Fin.isValue, Fin.zero_eta, Fin.mk_one] <;>
    norm_num [-neg_mul, -mul_neg]
  all_goals first
    | (rw [a00]; simp only [Jet.ddgC]; simp; rw [eHf, eHN, eDf, eDN, eDf', eDN']; simp only [jetAt]; ring)
    | (rw [a01]; simp only [Jet.ddgC]; simp; rw [eHf]; rfl)
    | (rw [pd_const]; simp [Jet.ddgC])

/-- the inverse metric as functions. -/
lemma gi_fun (r l : Fin 4) : (fun Y => C.gi Y r l) = fun Y => (C.jetAt Y).giC r l := by
  funext Y; rw [gi_eq]; rfl

lemma gi_diff (r l : Fin 4) : Differentiable ℝ (fun Y => C.gi Y r l) := by
  rw [gi_fun]
  have hf := C.df; have hN := C.dN
  have h2 : ∀ Y, C.N Y ^ 2 ≠ 0 := fun Y => pow_ne_zero 2 (C.Nne Y)
  have hi : Differentiable ℝ (fun Y => (C.N Y ^ 2)⁻¹) :=
    Differentiable.inv (by fun_prop : Differentiable ℝ fun Y => C.N Y ^ 2) h2
  fin_cases r <;> fin_cases l <;> simp [Jet.giC, jetAt, div_eq_mul_inv] <;> fun_prop

lemma g_diff (i l : Fin 4) : Differentiable ℝ (fun Y => C.g Y i l) := by
  have hf := C.df; have hN := C.dN
  fin_cases i <;> fin_cases l <;> simp [g, g00, g01] <;> fun_prop

lemma g_mul_gi' (Y : P4) (i k : Fin 4) : ∑ l, C.g Y i l * C.gi Y l k = if i = k then 1 else 0 := by
  rw [gi_eq, g_eq]; exact Jet.g_mul_gi _ (C.Nne Y) i k

/-- derivative of the inverse metric: `∂_k g^{rs} = -g^{ra} ∂_k g_{ab} g^{bs}`. -/
lemma dgi_eq (X : P4) (k r s : Fin 4) :
    pd k (fun Y => C.gi Y r s) X = (C.jetAt X).dgiC k r s := by
  -- differentiate `g · g⁻¹ = 1`
  have h1 : ∀ i s, ∑ l, C.g X i l * pd k (fun Y => C.gi Y l s) X
      = -∑ l, (C.jetAt X).dgC k i l * C.gi X l s := by
    intro i s
    have hc : pd k (fun Y => ∑ l, C.g Y i l * C.gi Y l s) X = 0 := by
      simp only [g_mul_gi']; exact pd_const _
    rw [pd_sum (fun l Y => C.g Y i l * C.gi Y l s)
      (fun l => ((C.g_diff i l X).mul (C.gi_diff l s X)))] at hc
    simp only [fun l => pd_mul (i := k) (C.g_diff i l X) (C.gi_diff l s X), dg_eq,
      Finset.sum_add_distrib] at hc
    linarith
  -- multiply by `g⁻¹` on the left
  have hGi : C.gi X * Matrix.of (C.g X) = 1 := by
    rw [mul_eq_one_comm]
    ext i k; rw [Matrix.mul_apply]; simp only [Matrix.of_apply]; rw [g_mul_gi', Matrix.one_apply]
  have e : pd k (fun Y => C.gi Y r s) X
      = ∑ i, C.gi X r i * ∑ l, C.g X i l * pd k (fun Y => C.gi Y l s) X := by
    simp only [Finset.mul_sum, ← mul_assoc]
    rw [Finset.sum_comm]
    have : ∀ l, ∑ i, C.gi X r i * C.g X i l * pd k (fun Y => C.gi Y l s) X
        = (if r = l then 1 else 0) * pd k (fun Y => C.gi Y l s) X := by
      intro l
      rw [← Finset.sum_mul]
      congr 1
      have := congrFun (congrFun hGi r) l
      rw [Matrix.mul_apply, Matrix.one_apply] at this; simpa using this
    simp only [this, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, if_true]
  rw [e]; simp only [h1]
  simp only [gi_eq, Matrix.of_apply, Jet.dgiC, mul_neg, Finset.sum_neg_distrib, Finset.mul_sum,
    mul_assoc]

/-- Christoffel symbols agree with the jet formula at every point. -/
lemma Γ_fun (Y : P4) (r m n : Fin 4) : C.Γ Y r m n = (C.jetAt Y).ΓC r m n := by
  simp only [Γ, Jet.ΓC, dg_eq, gi_eq, Matrix.of_apply]

lemma Γ_diff (r m n : Fin 4) : Differentiable ℝ (fun Y => C.Γ Y r m n) := by
  unfold Γ
  have := C.gi_diff; have := C.dg_diff
  fun_prop

lemma dΓ_eq (X : P4) (k r m n : Fin 4) :
    pd k (fun Y => C.Γ Y r m n) X = (C.jetAt X).dΓC k r m n := by
  unfold Γ
  have hgi := C.gi_diff; have hdg := C.dg_diff
  rw [pd_const_mul _ (by fun_prop), pd_sum _ (fun l => by fun_prop)]
  simp only [Jet.dΓC]
  congr 1; refine Finset.sum_congr rfl (fun l _ => ?_)
  rw [pd_mul ((hgi r l) X) (by fun_prop), pd_sub (by fun_prop) ((hdg l m n) X),
    pd_add ((hdg m l n) X) ((hdg n l m) X), dgi_eq, ddg_eq, ddg_eq, ddg_eq, dg_eq, dg_eq, dg_eq,
    gi_eq]
  rfl

lemma Rup_eq (X : P4) (r s m n : Fin 4) : C.Rup X r s m n = (C.jetAt X).Rup r s m n := by
  simp only [Rup, Jet.Rup]; rw [dΓ_eq, dΓ_eq]; simp only [Γ_fun]

lemma Rdn_eq (X : P4) (r s m n : Fin 4) : C.Rdn X r s m n = (C.jetAt X).Rdn r s m n := by
  simp only [Rdn, Jet.Rdn, Rup_eq, g_eq]

/-- **Lemma 2 from the metric.** The Eulerian-frame Riemann components of the metric built from
`C²`, `t`-independent `f, N` with `N > 0` are exactly the expressions `Jet.R` of the paper. -/
theorem lemma2 (X : P4) (a b c d : Option (Fin 3)) :
    C.Rframe X a b c d = (C.jetAt X).R a b c d := by
  rw [← Jet.frame_eq _ (C.Nne X)]
  simp only [Rframe, Jet.Rframe, Rdn_eq]

end Config
end WarpF
