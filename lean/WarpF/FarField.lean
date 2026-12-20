import WarpF.WallBridge

/-!
# Far field of an exponentially decaying profile `f = F(q)`

`q = r + B(ξ)`, `r = (ξ²/a² + y² + z²)^{1/2}`. Partial derivatives on `ℝ⁴ = (t, ξ, y, z)`.
-/

open Real Filter Topology

namespace WarpF
namespace Tail

lemma pd_coord (i k : Fin 4) (X : P4) : pd i (fun Y : P4 => Y k) X = if i = k then 1 else 0 := by
  have : (fun Y : P4 => Y k) = ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) k := rfl
  unfold pd
  rw [this, ContinuousLinearMap.fderiv]
  simp [ev, Pi.single_apply, eq_comm]

/-- chain rule, first order, for `φ ∘ s`. -/
lemma pd_comp {φ : ℝ → ℝ} {s : P4 → ℝ} {X : P4} (hφ : DifferentiableAt ℝ φ (s X))
    (hs : DifferentiableAt ℝ s X) (i : Fin 4) :
    pd i (fun Y => φ (s Y)) X = deriv φ (s X) * pd i s X := by
  have := pd_comp_phi (W := 1) (φ := φ) (s := s) (X := X) (by simpa using hφ) hs i
  simpa using this

/-- chain rule, second order, for `φ ∘ s` with `φ ∈ C²` and `s` `C²` near `X`. -/
lemma pdpd_comp {φ : ℝ → ℝ} {s : P4 → ℝ} {X : P4} (hφ : ContDiff ℝ 2 φ)
    (hs : ContDiffAt ℝ 2 s X) (i j : Fin 4) :
    pd i (pd j (fun Y => φ (s Y))) X
      = deriv (deriv φ) (s X) * pd i s X * pd j s X + deriv φ (s X) * pd i (pd j s) X := by
  have hφ1 : ContDiff ℝ 1 (deriv φ) :=
    (contDiff_succ_iff_deriv.mp (show ContDiff ℝ (1 + 1) φ by norm_num; exact hφ)).2.2
  have dφ : ∀ x, DifferentiableAt ℝ φ x := fun x => (hφ.differentiable (by norm_num)) x
  have ddφ : ∀ x, DifferentiableAt ℝ (deriv φ) x := fun x => (hφ1.differentiable (by norm_num)) x
  have ev : ∀ᶠ Y in 𝓝 X, ContDiffAt ℝ 2 s Y := hs.eventually (by norm_num)
  have e : pd j (fun Y => φ (s Y)) =ᶠ[𝓝 X] fun Y => deriv φ (s Y) * pd j s Y := by
    filter_upwards [ev] with Y hY
    exact pd_comp (dφ _) (hY.differentiableAt (by norm_num)) j
  have hsd : DifferentiableAt ℝ s X := hs.differentiableAt (by norm_num)
  have hpd : DifferentiableAt ℝ (pd j s) X :=
    (contDiff_one_pd hs j).differentiableAt (by norm_num)
  have h1 : DifferentiableAt ℝ (fun Y => deriv φ (s Y)) X := (ddφ _).comp X hsd
  unfold pd at e ⊢
  rw [e.fderiv_eq]
  have := pd_mul (i := i) h1 hpd
  unfold pd at this
  rw [this]
  have := pd_comp (i := i) (ddφ (s X)) hsd
  unfold pd at this
  rw [this]

/-- coefficients of `Q = ξ²/a² + y² + z²`. -/
noncomputable def co (a : ℝ) : Fin 4 → ℝ := ![0, 1 / a ^ 2, 1, 1]

noncomputable def Qf (a : ℝ) (X : P4) : ℝ := ∑ k, co a k * X k ^ 2
noncomputable def rf (a : ℝ) (X : P4) : ℝ := √(Qf a X)

lemma cd_coord (k : Fin 4) : ContDiff ℝ 2 (fun X : P4 => X k) :=
  (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) k).contDiff

lemma co_nonneg (a : ℝ) (k : Fin 4) : 0 ≤ co a k := by
  fin_cases k <;> simp [co] <;> positivity

lemma Qf_eq (a : ℝ) (X : P4) : Qf a X = X 1 ^ 2 / a ^ 2 + X 2 ^ 2 + X 3 ^ 2 := by
  simp [Qf, co, Fin.sum_univ_four]; ring

lemma Qf_ge (a : ℝ) (X : P4) : X 2 ^ 2 ≤ Qf a X := by
  rw [Qf_eq]; have : 0 ≤ X 1 ^ 2 / a ^ 2 := by positivity
  nlinarith [sq_nonneg (X 3)]

lemma Qf_diff (a : ℝ) : ContDiff ℝ 2 (Qf a) := by
  unfold Qf
  apply ContDiff.sum; intro k _
  exact contDiff_const.mul ((cd_coord k).pow 2)

lemma pd_Qf (a : ℝ) (i : Fin 4) (X : P4) : pd i (Qf a) X = 2 * co a i * X i := by
  unfold Qf
  rw [pd_sum _ (fun l => ((contDiff_const.mul ((cd_coord l).pow 2)).differentiable
    (by norm_num)) X)]
  have : ∀ l, pd i (fun Y : P4 => co a l * Y l ^ 2) X = co a l * (2 * X l * (if i = l then 1 else 0)) := by
    intro l
    rw [pd_const_mul _ (((cd_coord l).pow 2).differentiable (by norm_num) X),
      pd_sq ((cd_coord l).differentiable (by norm_num) X), pd_coord]
  simp only [this]
  fin_cases i <;> simp [Fin.sum_univ_four] <;> ring

variable {a : ℝ}

lemma rf_pos {X : P4} (h : 0 < X 2) : 0 < rf a X := by
  unfold rf; apply Real.sqrt_pos.mpr; nlinarith [Qf_ge a X]

lemma rf_ge {X : P4} (h : 0 ≤ X 2) : X 2 ≤ rf a X := by
  unfold rf; exact Real.le_sqrt_of_sq_le (Qf_ge a X)

lemma rf_sq (X : P4) : rf a X ^ 2 = Qf a X := by
  unfold rf; rw [Real.sq_sqrt]; rw [Qf]; exact Finset.sum_nonneg (fun k _ =>
    mul_nonneg (co_nonneg a k) (sq_nonneg _))

lemma rf_contDiffAt {X : P4} (h : 0 < X 2) : ContDiffAt ℝ 2 (rf a) X := by
  have hQ : Qf a X ≠ 0 := by nlinarith [Qf_ge a X]
  exact (Real.contDiffAt_sqrt hQ).comp X (Qf_diff a).contDiffAt

lemma pd_rf {X : P4} (h : 0 < X 2) (i : Fin 4) : pd i (rf a) X = co a i * X i / rf a X := by
  have hQ : 0 < Qf a X := by nlinarith [Qf_ge a X]
  have hs := Real.hasDerivAt_sqrt hQ.ne'
  have := pd_comp (φ := Real.sqrt) (s := Qf a) (X := X)
    hs.differentiableAt ((Qf_diff a).differentiable (by norm_num) X) i
  unfold rf
  rw [this, hs.deriv, pd_Qf]
  have : (0:ℝ) < √(Qf a X) := Real.sqrt_pos.mpr hQ
  field_simp

lemma pdpd_rf {X : P4} (h : 0 < X 2) (i j : Fin 4) :
    pd i (pd j (rf a)) X = co a j * (if i = j then 1 else 0) / rf a X
      - co a i * co a j * X i * X j / rf a X ^ 3 := by
  have hr := rf_pos (a := a) h
  have opn : ∀ᶠ Y in 𝓝 X, 0 < Y 2 :=
    (continuous_apply 2).continuousAt.eventually (isOpen_Ioi.mem_nhds h)
  have e : pd j (rf a) =ᶠ[𝓝 X] fun Y => co a j * Y j * (rf a Y)⁻¹ := by
    filter_upwards [opn] with Y hY
    rw [pd_rf hY]; ring
  have dr : DifferentiableAt ℝ (rf a) X := (rf_contDiffAt h).differentiableAt (by norm_num)
  have dl : DifferentiableAt ℝ (fun Y : P4 => co a j * Y j) X :=
    ((contDiff_const.mul (cd_coord j)).differentiable (by norm_num)) X
  have di : DifferentiableAt ℝ (fun Y => (rf a Y)⁻¹) X := dr.inv hr.ne'
  unfold pd at e ⊢
  rw [e.fderiv_eq]
  have m := pd_mul (i := i) dl di
  unfold pd at m
  rw [m]
  have c1 := pd_const_mul (i := i) (co a j) ((cd_coord j).differentiable (by norm_num) X)
  have c2 := pd_inv (i := i) dr hr.ne'
  have c3 := pd_coord i j X
  have c4 := pd_rf (a := a) h i
  unfold pd at c1 c2 c3 c4
  rw [c1, c2, c3, c4]
  field_simp
  split_ifs <;> ring

/-- `q = r + B(ξ)`. -/
noncomputable def qf (a : ℝ) (B : ℝ → ℝ) (X : P4) : ℝ := rf a X + B (X 1)

lemma B_contDiff {B : ℝ → ℝ} (hB : ContDiff ℝ 2 B) : ContDiff ℝ 2 (fun X : P4 => B (X 1)) :=
  hB.comp (cd_coord 1)

lemma qf_contDiffAt {B : ℝ → ℝ} (hB : ContDiff ℝ 2 B) {X : P4} (h : 0 < X 2) :
    ContDiffAt ℝ 2 (qf a B) X :=
  (rf_contDiffAt h).add (B_contDiff hB).contDiffAt

lemma pd_B {B : ℝ → ℝ} (hB : ContDiff ℝ 2 B) (i : Fin 4) (X : P4) :
    pd i (fun Y : P4 => B (Y 1)) X = deriv B (X 1) * (if i = 1 then 1 else 0) := by
  rw [pd_comp ((hB.differentiable (by norm_num)) _) ((cd_coord 1).differentiable (by norm_num) X),
    pd_coord]

lemma pdpd_B {B : ℝ → ℝ} (hB : ContDiff ℝ 2 B) (i j : Fin 4) (X : P4) :
    pd i (pd j (fun Y : P4 => B (Y 1))) X
      = deriv (deriv B) (X 1) * (if i = 1 then 1 else 0) * (if j = 1 then 1 else 0) := by
  rw [pdpd_comp hB (cd_coord 1).contDiffAt, pd_coord, pd_coord]
  have : pd i (pd j (fun Y : P4 => Y 1)) X = 0 := by
    have e : pd j (fun Y : P4 => Y 1) = fun _ => if j = 1 then 1 else 0 := by
      funext Y; exact pd_coord j 1 Y
    rw [e]; exact pd_const _
  rw [this]; ring

lemma pd_qf {B : ℝ → ℝ} (hB : ContDiff ℝ 2 B) {X : P4} (h : 0 < X 2) (i : Fin 4) :
    pd i (qf a B) X = co a i * X i / rf a X + deriv B (X 1) * (if i = 1 then 1 else 0) := by
  unfold qf
  rw [pd_add ((rf_contDiffAt h).differentiableAt (by norm_num))
    ((B_contDiff hB).differentiable (by norm_num) X), pd_rf h, pd_B hB]

lemma pdpd_qf {B : ℝ → ℝ} (hB : ContDiff ℝ 2 B) {X : P4} (h : 0 < X 2) (i j : Fin 4) :
    pd i (pd j (qf a B)) X = (co a j * (if i = j then 1 else 0) / rf a X
      - co a i * co a j * X i * X j / rf a X ^ 3)
      + deriv (deriv B) (X 1) * (if i = 1 then 1 else 0) * (if j = 1 then 1 else 0) := by
  have opn : ∀ᶠ Y in 𝓝 X, 0 < Y 2 :=
    (continuous_apply 2).continuousAt.eventually (isOpen_Ioi.mem_nhds h)
  have e : pd j (qf a B) =ᶠ[𝓝 X] fun Y => pd j (rf a) Y + pd j (fun Y : P4 => B (Y 1)) Y := by
    filter_upwards [opn] with Y hY
    unfold qf
    exact pd_add ((rf_contDiffAt hY).differentiableAt (by norm_num))
      ((B_contDiff hB).differentiable (by norm_num) Y)
  have d1 : DifferentiableAt ℝ (pd j (rf a)) X :=
    (contDiff_one_pd (rf_contDiffAt h) j).differentiableAt (by norm_num)
  have d2 : DifferentiableAt ℝ (pd j (fun Y : P4 => B (Y 1))) X :=
    (contDiff_one_pd (B_contDiff hB).contDiffAt j).differentiableAt (by norm_num)
  have := pd_add (i := i) d1 d2
  unfold pd at e this ⊢
  rw [e.fderiv_eq, this]
  have h1 := pdpd_rf (a := a) h i j
  have h2 := pdpd_B hB i j X
  unfold pd at h1 h2
  rw [h1, h2]

/-- Far-field profile data. The asymptotics `F^{(j)}(q) = C(-λ)^j e^{-λq}(1+o(1))` enter as
explicit bounds for `q ≥ q₀`: `|F|, |F'|, |F''| ≤ C_u e^{-λq}` and `F'' ≥ c_l e^{-λq}`. -/
structure FarProfile where
  a : ℝ
  lam : ℝ
  Cu : ℝ
  cl : ℝ
  q0 : ℝ
  B0 : ℝ
  B1 : ℝ
  B2 : ℝ
  F : ℝ → ℝ
  B : ℝ → ℝ
  ha : 0 < a
  hlam : 0 < lam
  hCu : 0 < Cu
  hcl : 0 < cl
  cF : ContDiff ℝ 2 F
  cB : ContDiff ℝ 2 B
  hB0 : ∀ x, |B x| ≤ B0
  hB1 : ∀ x, |deriv B x| ≤ B1
  hB2 : ∀ x, |deriv (deriv B) x| ≤ B2
  hF0 : ∀ q, q0 ≤ q → |F q| ≤ Cu * exp (-(lam * q))
  hF1 : ∀ q, q0 ≤ q → |deriv F q| ≤ Cu * exp (-(lam * q))
  hF2 : ∀ q, q0 ≤ q → |deriv (deriv F) q| ≤ Cu * exp (-(lam * q))
  hF2lo : ∀ q, q0 ≤ q → cl * exp (-(lam * q)) ≤ deriv (deriv F) q

namespace FarProfile
variable (P : FarProfile)

noncomputable def q (X : P4) : ℝ := qf P.a P.B X
noncomputable def f (X : P4) : ℝ := P.F (P.q X)

lemma q_contDiffAt {X : P4} (h : 0 < X 2) : ContDiffAt ℝ 2 P.q X := qf_contDiffAt P.cB h

lemma pd_f {X : P4} (h : 0 < X 2) (i : Fin 4) :
    pd i P.f X = deriv P.F (P.q X) * pd i P.q X :=
  pd_comp ((P.cF.differentiable (by norm_num)) _) ((P.q_contDiffAt h).differentiableAt (by norm_num)) i

lemma pdpd_f {X : P4} (h : 0 < X 2) (i j : Fin 4) :
    pd i (pd j P.f) X = deriv (deriv P.F) (P.q X) * pd i P.q X * pd j P.q X
      + deriv P.F (P.q X) * pd i (pd j P.q) X :=
  pdpd_comp P.cF (P.q_contDiffAt h) i j

/-- transverse Laplacian of `f`. -/
lemma lap_f {X : P4} (h : 0 < X 2) :
    pd 2 (pd 2 P.f) X + pd 3 (pd 3 P.f) X
      = deriv (deriv P.F) (P.q X) * ((X 2 ^ 2 + X 3 ^ 2) / rf P.a X ^ 2)
        + deriv P.F (P.q X) * (2 / rf P.a X - (X 2 ^ 2 + X 3 ^ 2) / rf P.a X ^ 3) := by
  rw [P.pdpd_f h, P.pdpd_f h]
  unfold q
  rw [pd_qf P.cB h, pd_qf P.cB h, pdpd_qf P.cB h, pdpd_qf P.cB h]
  have hr := rf_pos (a := P.a) h
  simp [co]
  field_simp
  ring

noncomputable def cm : ℝ := 1 + 1 / P.a ^ 2
noncomputable def K0 : ℝ := 1 / 2 + P.B0
noncomputable def D1 : ℝ := P.cm + P.B1
noncomputable def D2 : ℝ := 2 * (P.cm + P.cm ^ 2) + P.B2

lemma cm_ge : 1 ≤ P.cm := by
  unfold cm
  have : 0 ≤ 1 / P.a ^ 2 := by positivity
  linarith

lemma co_le (i : Fin 4) : co P.a i ≤ P.cm := by
  have := P.cm_ge
  have h0 : (0:ℝ) ≤ 1 / P.a ^ 2 := by positivity
  fin_cases i
  · show (0:ℝ) ≤ _; linarith
  · show 1 / P.a ^ 2 ≤ 1 + 1 / P.a ^ 2; linarith
  · show (1:ℝ) ≤ 1 + 1 / P.a ^ 2; linarith
  · show (1:ℝ) ≤ 1 + 1 / P.a ^ 2; linarith

lemma coX_le (X : P4) (i : Fin 4) : |co P.a i * X i| ≤ P.cm * rf P.a X := by
  have h1 : co P.a i * X i ^ 2 ≤ Qf P.a X := by
    unfold Qf
    exact Finset.single_le_sum (f := fun k => co P.a k * X k ^ 2)
      (fun k _ => mul_nonneg (co_nonneg P.a k) (sq_nonneg _)) (Finset.mem_univ i)
  have c0 := co_nonneg P.a i
  have c1 := P.co_le i
  have cm1 := P.cm_ge
  have hQ : 0 ≤ Qf P.a X := by rw [← rf_sq]; positivity
  have h2 : (co P.a i * X i) ^ 2 ≤ (P.cm * rf P.a X) ^ 2 := by
    rw [mul_pow, mul_pow, rf_sq]
    have : co P.a i ^ 2 * X i ^ 2 = co P.a i * (co P.a i * X i ^ 2) := by ring
    rw [this]
    calc co P.a i * (co P.a i * X i ^ 2) ≤ P.cm * Qf P.a X :=
          mul_le_mul c1 h1 (mul_nonneg c0 (sq_nonneg _)) (by linarith)
      _ ≤ P.cm ^ 2 * Qf P.a X := mul_le_mul_of_nonneg_right (by nlinarith) hQ
  have hr : 0 ≤ rf P.a X := Real.sqrt_nonneg _
  rw [← sq_abs] at h2
  exact (pow_le_pow_iff_left₀ (abs_nonneg _) (by positivity) two_ne_zero).mp h2

variable {P}
/-- the tube around the line `y = b, z = 0`. -/
structure InTube (P : FarProfile) (b : ℝ) (X : P4) : Prop where
  hb : 1 ≤ b
  hq0 : P.q0 ≤ b - P.K0
  hy : |X 2 - b| ≤ 1 / 2
  hz : |X 3| ≤ 1 / 2

namespace InTube
variable {b : ℝ} {X : P4} (T : InTube P b X)
include T

lemma y_ge : b - 1 / 2 ≤ X 2 := by have := (abs_le.mp T.hy).1; linarith
lemma y_pos : 0 < X 2 := by have := T.y_ge; have := T.hb; linarith
lemma r_ge : b - 1 / 2 ≤ rf P.a X := T.y_ge.trans (rf_ge T.y_pos.le)
lemma r_half : 1 / 2 ≤ rf P.a X := by have := T.r_ge; have := T.hb; linarith
lemma q_ge : b - P.K0 ≤ P.q X := by
  unfold FarProfile.q qf FarProfile.K0
  have := (abs_le.mp (P.hB0 (X 1))).1
  have := T.r_ge; linarith
lemma q_ge0 : P.q0 ≤ P.q X := T.hq0.trans T.q_ge

/-- `e^{-λq} ≤ e^{λK₀} m`. -/
lemma exp_le : exp (-(P.lam * P.q X)) ≤ exp (P.lam * P.K0) * exp (-(P.lam * b)) := by
  rw [← exp_add]; apply exp_le_exp.mpr
  have := T.q_ge; have := P.hlam; nlinarith

lemma pdq_le (i : Fin 4) : |pd i P.q X| ≤ P.D1 := by
  unfold FarProfile.q; rw [pd_qf P.cB T.y_pos]
  have hr := T.r_half
  have e1 : |co P.a i * X i / rf P.a X| ≤ P.cm := by
    rw [abs_div, abs_of_pos (show 0 < rf P.a X by linarith), div_le_iff₀ (by linarith)]
    exact P.coX_le X i
  have e2 : |deriv P.B (X 1) * (if i = 1 then 1 else 0)| ≤ P.B1 := by
    split_ifs <;> simp [P.hB1, le_trans (abs_nonneg _) (P.hB1 0)]
  unfold FarProfile.D1
  exact (abs_add_le _ _).trans (add_le_add e1 e2)

lemma pdpdq_le (i j : Fin 4) : |pd i (pd j P.q) X| ≤ P.D2 := by
  unfold FarProfile.q; rw [pdpd_qf P.cB T.y_pos]
  have hr := T.r_half
  have rpos : 0 < rf P.a X := by linarith
  have cm1 := P.cm_ge
  have a1 : |co P.a j * (if i = j then 1 else 0) / rf P.a X| ≤ 2 * P.cm := by
    rw [abs_div, abs_of_pos rpos, div_le_iff₀ rpos]
    have : |co P.a j * (if i = j then 1 else 0)| ≤ P.cm := by
      split_ifs <;> simp [abs_of_nonneg (co_nonneg P.a j), P.co_le j] <;> linarith
    nlinarith
  have a2 : |co P.a i * co P.a j * X i * X j / rf P.a X ^ 3| ≤ 2 * P.cm ^ 2 := by
    rw [abs_div, abs_of_pos (pow_pos rpos 3), div_le_iff₀ (pow_pos rpos 3)]
    have : co P.a i * co P.a j * X i * X j = (co P.a i * X i) * (co P.a j * X j) := by ring
    rw [this, abs_mul]
    have b1 := P.coX_le X i; have b2 := P.coX_le X j
    calc |co P.a i * X i| * |co P.a j * X j| ≤ (P.cm * rf P.a X) * (P.cm * rf P.a X) :=
          mul_le_mul b1 b2 (abs_nonneg _) (by positivity)
      _ ≤ 2 * P.cm ^ 2 * rf P.a X ^ 3 := by
          have : P.cm ^ 2 * rf P.a X ^ 2 * 1 ≤ P.cm ^ 2 * rf P.a X ^ 2 * (2 * rf P.a X) :=
            mul_le_mul_of_nonneg_left (by linarith) (by positivity)
          nlinarith
  have a3 : |deriv (deriv P.B) (X 1) * (if i = 1 then 1 else 0) * (if j = 1 then 1 else 0)|
      ≤ P.B2 := by
    have := P.hB2 (X 1)
    split_ifs <;> simp [this, le_trans (abs_nonneg _) this]
  unfold FarProfile.D2
  calc _ ≤ |co P.a j * (if i = j then 1 else 0) / rf P.a X
          - co P.a i * co P.a j * X i * X j / rf P.a X ^ 3|
          + |deriv (deriv P.B) (X 1) * (if i = 1 then 1 else 0) * (if j = 1 then 1 else 0)| :=
        abs_add_le _ _
    _ ≤ (2 * P.cm + 2 * P.cm ^ 2) + P.B2 := add_le_add ((abs_sub _ _).trans (add_le_add a1 a2)) a3
    _ = _ := by ring

lemma f_le : |P.f X| ≤ P.Cu * exp (P.lam * P.K0) * exp (-(P.lam * b)) := by
  unfold FarProfile.f
  have := P.hF0 _ T.q_ge0
  have := T.exp_le
  have := P.hCu
  calc _ ≤ P.Cu * exp (-(P.lam * P.q X)) := by assumption
    _ ≤ P.Cu * (exp (P.lam * P.K0) * exp (-(P.lam * b))) := by gcongr
    _ = _ := by ring

lemma pdf_le (i : Fin 4) :
    |pd i P.f X| ≤ P.Cu * exp (P.lam * P.K0) * exp (-(P.lam * b)) * P.D1 := by
  rw [P.pd_f T.y_pos, abs_mul]
  have h1 := P.hF1 _ T.q_ge0
  have h2 := T.pdq_le i
  have := T.exp_le; have := P.hCu
  calc _ ≤ P.Cu * exp (-(P.lam * P.q X)) * P.D1 := mul_le_mul h1 h2 (abs_nonneg _) (by positivity)
    _ ≤ P.Cu * (exp (P.lam * P.K0) * exp (-(P.lam * b))) * P.D1 := by
        gcongr; exact (abs_nonneg _).trans h2
    _ = _ := by ring

lemma pdpdf_le (i j : Fin 4) :
    |pd i (pd j P.f) X| ≤ P.Cu * exp (P.lam * P.K0) * exp (-(P.lam * b)) * (P.D1 ^ 2 + P.D2) := by
  rw [P.pdpd_f T.y_pos]
  have h1 := P.hF1 _ T.q_ge0
  have h2 := P.hF2 _ T.q_ge0
  have g1 := T.pdq_le i; have g2 := T.pdq_le j; have g3 := T.pdpdq_le i j
  have := T.exp_le; have := P.hCu
  set e := exp (-(P.lam * P.q X))
  have D10 : 0 ≤ P.D1 := (abs_nonneg _).trans g1
  have D20 : 0 ≤ P.D2 := (abs_nonneg _).trans g3
  have k1 : |deriv (deriv P.F) (P.q X) * pd i P.q X * pd j P.q X| ≤ P.Cu * e * (P.D1 ^ 2) := by
    rw [abs_mul, abs_mul, sq, ← mul_assoc]
    exact mul_le_mul (mul_le_mul h2 g1 (abs_nonneg _) (by positivity)) g2 (abs_nonneg _)
      (by positivity)
  have k2 : |deriv P.F (P.q X) * pd i (pd j P.q) X| ≤ P.Cu * e * P.D2 := by
    rw [abs_mul]; exact mul_le_mul h1 g3 (abs_nonneg _) (by positivity)
  calc _ ≤ P.Cu * e * (P.D1 ^ 2) + P.Cu * e * P.D2 := (abs_add_le _ _).trans (add_le_add k1 k2)
    _ = P.Cu * e * (P.D1 ^ 2 + P.D2) := by ring
    _ ≤ P.Cu * (exp (P.lam * P.K0) * exp (-(P.lam * b))) * (P.D1 ^ 2 + P.D2) := by gcongr
    _ = _ := by ring

/-- `Δ_⊥ f ≥ e^{-λq} (c_l/c_m - 2 C_u / r)` where `ξ² ≤ y² + z²`. -/
lemma lap_lower (hx : X 1 ^ 2 ≤ X 2 ^ 2 + X 3 ^ 2) :
    exp (-(P.lam * P.q X)) * (P.cl / P.cm - 2 * P.Cu / rf P.a X)
      ≤ pd 2 (pd 2 P.f) X + pd 3 (pd 3 P.f) X := by
  rw [P.lap_f T.y_pos]
  set Sq := X 2 ^ 2 + X 3 ^ 2
  set r := rf P.a X
  set e := exp (-(P.lam * P.q X))
  have rpos : 0 < r := by have := T.r_half; linarith
  have hr2 : r ^ 2 = X 1 ^ 2 / P.a ^ 2 + Sq := by rw [rf_sq, Qf_eq]; ring
  have cm1 := P.cm_ge
  have hS : 0 ≤ Sq := by positivity
  have r2le : r ^ 2 ≤ P.cm * Sq := by
    rw [hr2]; unfold FarProfile.cm
    have : X 1 ^ 2 / P.a ^ 2 ≤ Sq / P.a ^ 2 := by gcongr
    have e2 : Sq / P.a ^ 2 = 1 / P.a ^ 2 * Sq := by ring
    nlinarith
  have Sle : Sq ≤ r ^ 2 := by
    rw [hr2]
    have : 0 ≤ X 1 ^ 2 / P.a ^ 2 := by positivity
    linarith
  have ratio : 1 / P.cm ≤ Sq / r ^ 2 := by
    rw [div_le_div_iff₀ (by linarith) (by positivity)]; linarith
  have F2 := P.hF2lo _ T.q_ge0
  have F1 := P.hF1 _ T.q_ge0
  have epos : 0 < e := exp_pos _
  have t1 : P.cl * e / P.cm ≤ deriv (deriv P.F) (P.q X) * (Sq / r ^ 2) := by
    have : P.cl * e * (1 / P.cm) ≤ deriv (deriv P.F) (P.q X) * (Sq / r ^ 2) :=
      mul_le_mul F2 ratio (by positivity) ((mul_nonneg P.hcl.le epos.le).trans F2)
    simpa [div_eq_mul_inv] using this
  have w0 : 0 ≤ 2 / r - Sq / r ^ 3 := by
    rw [sub_nonneg, div_le_div_iff₀ (by positivity) rpos]; nlinarith
  have w1 : 2 / r - Sq / r ^ 3 ≤ 2 / r := by
    have : 0 ≤ Sq / r ^ 3 := by positivity
    linarith
  have t2 : -(P.Cu * e * (2 / r)) ≤ deriv P.F (P.q X) * (2 / r - Sq / r ^ 3) := by
    have := abs_le.mp F1
    have a1 : -(P.Cu * e) * (2 / r - Sq / r ^ 3) ≤ deriv P.F (P.q X) * (2 / r - Sq / r ^ 3) :=
      mul_le_mul_of_nonneg_right this.1 w0
    have a2 : -(P.Cu * e * (2 / r)) ≤ -(P.Cu * e) * (2 / r - Sq / r ^ 3) := by
      have := mul_le_mul_of_nonneg_left w1 (mul_nonneg P.hCu.le epos.le)
      linarith
    linarith
  have : e * (P.cl / P.cm - 2 * P.Cu / r) = P.cl * e / P.cm - P.Cu * e * (2 / r) := by ring
  linarith

/-- middle: `Δ_⊥ f ≥ (c_l/(2c_m)) e^{-λK₁} m` for `ξ² ≤ b`. -/
lemma lap_mid (hb4 : 4 ≤ b) (hbig : 4 * P.Cu * P.cm / P.cl ≤ b - 1 / 2) (hx : X 1 ^ 2 ≤ b) :
    P.cl / (2 * P.cm) * exp (-(P.lam * (1 + 1 / (2 * P.a ^ 2) + P.B0))) * exp (-(P.lam * b))
      ≤ pd 2 (pd 2 P.f) X + pd 3 (pd 3 P.f) X := by
  have yb := T.y_ge
  have hx2 : X 1 ^ 2 ≤ X 2 ^ 2 + X 3 ^ 2 := by nlinarith [sq_nonneg (X 3)]
  have L := T.lap_lower hx2
  set r := rf P.a X
  have rpos : 0 < r := by have := T.r_half; linarith
  have cm1 := P.cm_ge
  have hcl := P.hcl; have hCu := P.hCu
  have rbig : 4 * P.Cu * P.cm / P.cl ≤ r := hbig.trans T.r_ge
  have c1 : P.cl / (2 * P.cm) ≤ P.cl / P.cm - 2 * P.Cu / r := by
    rw [div_le_iff₀ (by positivity)] at rbig
    have : 2 * P.Cu / r ≤ P.cl / (2 * P.cm) := by
      rw [div_le_div_iff₀ rpos (by positivity)]; nlinarith
    have e : P.cl / P.cm = 2 * (P.cl / (2 * P.cm)) := by field_simp
    linarith
  -- upper bound on q
  have hy2 : X 2 ≤ b + 1 / 2 := by have := (abs_le.mp T.hy).2; linarith
  have hz2 : X 3 ^ 2 ≤ 1 / 4 := by
    have := abs_le.mp T.hz; nlinarith
  have ha := P.ha
  set c := 1 / (2 * P.a ^ 2)
  have hc : 1 / P.a ^ 2 = 2 * c := by simp only [c]; field_simp
  have c0 : 0 ≤ c := by positivity
  have r2 : r ^ 2 ≤ (b + 1 + c) ^ 2 := by
    rw [rf_sq, Qf_eq]
    have e1 : X 1 ^ 2 / P.a ^ 2 = 2 * c * X 1 ^ 2 := by rw [← hc]; ring
    rw [e1]
    have : X 2 ^ 2 ≤ (b + 1 / 2) ^ 2 := pow_le_pow_left₀ (T.y_pos.le) hy2 2
    nlinarith
  have rle : r ≤ b + 1 + c := (pow_le_pow_iff_left₀ rpos.le (by linarith) two_ne_zero).mp r2
  have qle : P.q X ≤ b + (1 + c + P.B0) := by
    unfold FarProfile.q qf
    have := (abs_le.mp (P.hB0 (X 1))).2; linarith
  have eexp : exp (-(P.lam * (1 + c + P.B0))) * exp (-(P.lam * b)) ≤ exp (-(P.lam * P.q X)) := by
    rw [← exp_add]; apply exp_le_exp.mpr; have := P.hlam; nlinarith
  have := mul_le_mul eexp c1 (by positivity) (exp_pos _).le
  linarith

/-- tangent bound: `r ≥ y + c₃ |ξ|` for `|ξ| ≥ y ≥ 0`, `c₃ = √(1 + 1/a²) - 1`. -/
lemma r_tangent (hx : X 2 ≤ |X 1|) : X 2 + (√P.cm - 1) * |X 1| ≤ rf P.a X := by
  set s := √P.cm
  have cm1 := P.cm_ge
  have s1 : 1 ≤ s := by simp only [s]; rw [Real.le_sqrt (by norm_num) (by linarith)]; linarith
  have ss : s ^ 2 = P.cm := Real.sq_sqrt (by linarith)
  set u := |X 1|
  have y0 := T.y_pos
  have key : (X 2 + (s - 1) * u) ^ 2 ≤ rf P.a X ^ 2 := by
    rw [rf_sq, Qf_eq]
    have hu : X 1 ^ 2 = u ^ 2 := (sq_abs _).symm
    have ha : 1 / P.a ^ 2 = s ^ 2 - 1 := by rw [ss]; unfold FarProfile.cm; ring
    have e : X 1 ^ 2 / P.a ^ 2 = (s ^ 2 - 1) * u ^ 2 := by rw [hu, ← ha]; ring
    rw [e]
    have : 0 ≤ 2 * (s - 1) * u * (u - X 2) := by
      have : 0 ≤ u - X 2 := by linarith
      have : 0 ≤ u := abs_nonneg _
      positivity
    nlinarith [sq_nonneg (X 3)]
  have : 0 ≤ X 2 + (s - 1) * u := by
    have : 0 ≤ (s - 1) * u := mul_nonneg (by linarith) (abs_nonneg _)
    linarith
  exact (pow_le_pow_iff_left₀ this (Real.sqrt_nonneg _) two_ne_zero).mp key

/-- tail: `Δ_⊥ f ≥ -4 C_u e^{λK₀} m e^{-λ c₃ |ξ|}` everywhere in the tube. -/
lemma lap_tail (hbig : 2 * P.Cu * P.cm / P.cl ≤ b - 1 / 2) :
    -(4 * P.Cu * exp (P.lam * P.K0) * exp (-(P.lam * b)) * exp (-(P.lam * (√P.cm - 1) * |X 1|)))
      ≤ pd 2 (pd 2 P.f) X + pd 3 (pd 3 P.f) X := by
  have tailpos : 0 ≤ 4 * P.Cu * exp (P.lam * P.K0) * exp (-(P.lam * b)) *
      exp (-(P.lam * (√P.cm - 1) * |X 1|)) := by have := P.hCu; positivity
  set r := rf P.a X
  have rpos : 0 < r := by have := T.r_half; linarith
  have cm1 := P.cm_ge
  have hcl := P.hcl; have hCu := P.hCu
  by_cases hx : X 1 ^ 2 ≤ X 2 ^ 2 + X 3 ^ 2
  · have L := T.lap_lower hx
    have rbig : 2 * P.Cu * P.cm / P.cl ≤ r := hbig.trans T.r_ge
    rw [div_le_iff₀ hcl] at rbig
    have : 0 ≤ P.cl / P.cm - 2 * P.Cu / r := by
      rw [sub_nonneg, div_le_div_iff₀ rpos (by linarith)]; nlinarith
    have := mul_nonneg (exp_pos (-(P.lam * P.q X))).le this
    linarith
  · push_neg at hx
    have hx' : X 2 ≤ |X 1| := by
      have : X 2 ^ 2 < |X 1| ^ 2 := by rw [sq_abs]; nlinarith [sq_nonneg (X 3)]
      exact ((pow_lt_pow_iff_left₀ T.y_pos.le (abs_nonneg _) two_ne_zero).mp this).le
    have tan := T.r_tangent hx'
    rw [P.lap_f T.y_pos]
    set Sq := X 2 ^ 2 + X 3 ^ 2
    set e := exp (-(P.lam * P.q X))
    have epos : 0 < e := exp_pos _
    have hS : 0 ≤ Sq := by positivity
    have Sle : Sq ≤ r ^ 2 := by
      rw [rf_sq, Qf_eq]; have : 0 ≤ X 1 ^ 2 / P.a ^ 2 := by positivity
      linarith
    have F2 := P.hF2lo _ T.q_ge0
    have F1 := abs_le.mp (P.hF1 _ T.q_ge0)
    have t1 : 0 ≤ deriv (deriv P.F) (P.q X) * (Sq / r ^ 2) :=
      mul_nonneg ((mul_nonneg hcl.le epos.le).trans F2) (by positivity)
    have w0 : 0 ≤ 2 / r - Sq / r ^ 3 := by
      rw [sub_nonneg, div_le_div_iff₀ (by positivity) rpos]; nlinarith
    have w1 : 2 / r - Sq / r ^ 3 ≤ 4 := by
      have : 0 ≤ Sq / r ^ 3 := by positivity
      have : 2 / r ≤ 4 := by rw [div_le_iff₀ rpos]; have := T.r_half; linarith
      linarith
    have t2 : -(P.Cu * e * 4) ≤ deriv P.F (P.q X) * (2 / r - Sq / r ^ 3) := by
      have a1 := mul_le_mul_of_nonneg_right F1.1 w0
      have a2 := mul_le_mul_of_nonneg_left w1 (mul_nonneg hCu.le epos.le)
      linarith
    -- the exponential
    have qge : b - P.K0 + (√P.cm - 1) * |X 1| ≤ P.q X := by
      unfold FarProfile.q qf FarProfile.K0
      have := (abs_le.mp (P.hB0 (X 1))).1
      have := T.y_ge
      linarith
    have ee : e ≤ exp (P.lam * P.K0) * exp (-(P.lam * b)) * exp (-(P.lam * (√P.cm - 1) * |X 1|)) := by
      rw [← exp_add, ← exp_add]; apply exp_le_exp.mpr; have := P.hlam; nlinarith
    have := mul_le_mul_of_nonneg_left ee (by positivity : (0:ℝ) ≤ 4 * P.Cu)
    nlinarith

end InTube

end FarProfile

end Tail
end WarpF
