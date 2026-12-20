import WarpF.Local

/-!
# From the paper's input to the hypotheses of `thmF_falloff`

`f = φ(s/W)` with `s` (the signed distance, any function here) `C²` on the tube `|s| < R'`,
`R' > W/2` (reach larger than `W/2`), `φ ∈ C²`, `φ = 0` on `(-∞,-1/2]`, `φ = 1` on `[1/2,∞)`.
-/

open Real MeasureTheory Filter Topology

namespace WarpF

/-- locally constant functions have vanishing `pd` and `pd pd`. -/
lemma pd_of_eventuallyEq_const {F : P4 → ℝ} {X : P4} {c : ℝ} (h : F =ᶠ[𝓝 X] fun _ => c)
    (i : Fin 4) : pd i F X = 0 := by
  unfold pd; rw [h.fderiv_eq]; simp

lemma pdpd_of_eventuallyEq_const {F : P4 → ℝ} {X : P4} {c : ℝ} (h : F =ᶠ[𝓝 X] fun _ => c)
    (i j : Fin 4) : pd i (pd j F) X = 0 := by
  have h2 : pd j F =ᶠ[𝓝 X] fun _ => 0 := by
    filter_upwards [h.eventually_nhds] with Y hY
    exact pd_of_eventuallyEq_const hY j
  exact pd_of_eventuallyEq_const h2 i

/-- chain rule for `φ ∘ (s/W)`. -/
lemma pd_comp_phi {φ s : _} {W : ℝ} {X : P4} (hφ : DifferentiableAt ℝ φ (s X / W))
    (hs : DifferentiableAt ℝ s X) (i : Fin 4) :
    pd i (fun Y => φ (s Y / W)) X = deriv φ (s X / W) * (pd i s X / W) := by
  have hl := hs.hasFDerivAt.mul_const W⁻¹
  have hφ' : HasDerivAt φ (deriv φ (s X / W)) (s X * W⁻¹) := by
    rw [← div_eq_mul_inv]; exact hφ.hasDerivAt
  have h := hφ'.comp_hasFDerivAt X hl
  unfold pd
  rw [show (fun Y => φ (s Y / W)) = φ ∘ fun Y => s Y * W⁻¹ by funext Y; simp [div_eq_mul_inv],
    h.fderiv]
  simp only [ContinuousLinearMap.smul_apply, smul_eq_mul]; ring

lemma contDiff_one_pd {F : P4 → ℝ} {X : P4} (h : ContDiffAt ℝ 2 F X) (j : Fin 4) :
    ContDiffAt ℝ 1 (pd j F) X :=
  (h.fderiv_right (m := 1) (by norm_num)).clm_apply contDiffAt_const

lemma continuousAt_pdpd {F : P4 → ℝ} {X : P4} (h : ContDiffAt ℝ 2 F X) (i j : Fin 4) :
    ContinuousAt (pd i (pd j F)) X :=
  (((contDiff_one_pd h j).fderiv_right (m := 0) (by norm_num)).clm_apply
    contDiffAt_const).continuousAt

/-- The paper's wall: `f = φ(s/W)`. -/
structure WallInput (C : Config) where
  s : P4 → ℝ
  φ : ℝ → ℝ
  W : ℝ
  R' : ℝ
  hW : 0 < W
  hR : W / 2 < R'
  scont : Continuous s
  cs : ContDiffOn ℝ 2 s {X | |s X| < R'}
  cφ : ContDiff ℝ 2 φ
  φlo : ∀ τ, τ ≤ -1/2 → φ τ = 0
  φhi : ∀ τ, 1/2 ≤ τ → φ τ = 1
  hf : ∀ X, C.f X = φ (s X / W)

namespace WallInput
variable {C : Config} (I : WallInput C)

lemma tube_open : IsOpen {X | |I.s X| < I.R'} :=
  isOpen_lt (continuous_abs.comp I.scont) continuous_const

lemma out_open : IsOpen {X | I.W / 2 < |I.s X|} :=
  isOpen_lt continuous_const (continuous_abs.comp I.scont)

lemma csAt {X : P4} (h : |I.s X| < I.R') : ContDiffAt ℝ 2 I.s X :=
  I.cs.contDiffAt (I.tube_open.mem_nhds h)

lemma f_eq : C.f = fun X => I.φ (I.s X / I.W) := funext I.hf

/-- `f` is locally constant where `|s| > W/2`. -/
lemma f_loc_const {X : P4} (h : I.W / 2 < |I.s X|) : ∃ c, C.f =ᶠ[𝓝 X] fun _ => c := by
  have hW := I.hW
  rcases lt_abs.1 h with h1 | h1
  · refine ⟨1, ?_⟩
    have : {Y | I.W / 2 < I.s Y} ∈ 𝓝 X := (isOpen_lt continuous_const I.scont).mem_nhds h1
    filter_upwards [this] with Y hY
    rw [I.hf]; apply I.φhi; rw [le_div_iff₀ hW]; linarith
  · refine ⟨0, ?_⟩
    have : {Y | I.s Y < -(I.W / 2)} ∈ 𝓝 X :=
      (isOpen_lt I.scont continuous_const).mem_nhds (show I.s X < -(I.W / 2) by linarith)
    filter_upwards [this] with Y hY
    rw [I.hf]; apply I.φlo; rw [div_le_iff₀ hW]; linarith

lemma pdf_out {X : P4} (h : I.W / 2 < |I.s X|) (i : Fin 4) : pd i C.f X = 0 := by
  obtain ⟨c, hc⟩ := I.f_loc_const h; exact pd_of_eventuallyEq_const hc i
lemma pdpdf_out {X : P4} (h : I.W / 2 < |I.s X|) (i j : Fin 4) : pd i (pd j C.f) X = 0 := by
  obtain ⟨c, hc⟩ := I.f_loc_const h; exact pdpd_of_eventuallyEq_const hc i j

lemma dφ : Differentiable ℝ I.φ := I.cφ.differentiable (by norm_num)
lemma ddφ : Differentiable ℝ (deriv I.φ) := I.cφ.differentiable_deriv_two

/-- `φ' = 0` beyond `±1/2`. -/
lemma deriv_φ_out {τ : ℝ} (h : 1/2 < |τ|) : deriv I.φ τ = 0 := by
  rcases lt_abs.1 h with h1 | h1
  · have : I.φ =ᶠ[𝓝 τ] fun _ => 1 := by
      filter_upwards [lt_mem_nhds h1] with u hu using I.φhi u hu.le
    rw [this.deriv_eq]; simp
  · have : I.φ =ᶠ[𝓝 τ] fun _ => 0 := by
      filter_upwards [gt_mem_nhds (show τ < -(1/2) by linarith)] with u hu
      exact I.φlo u (by linarith)
    rw [this.deriv_eq]; simp

lemma pdf_tube {X : P4} (h : |I.s X| < I.R') (i : Fin 4) :
    pd i C.f X = deriv I.φ (I.s X / I.W) * (pd i I.s X / I.W) := by
  rw [I.f_eq]
  exact pd_comp_phi (I.dφ _) ((I.csAt h).differentiableAt (by norm_num)) i

lemma pdpdf_tube {X : P4} (h : |I.s X| < I.R') (i j : Fin 4) :
    pd i (pd j C.f) X = deriv (deriv I.φ) (I.s X / I.W) * (pd i I.s X / I.W) * (pd j I.s X / I.W)
      + deriv I.φ (I.s X / I.W) * (pd i (pd j I.s) X / I.W) := by
  have hev : pd j C.f =ᶠ[𝓝 X] fun Y => deriv I.φ (I.s Y / I.W) * (pd j I.s Y * I.W⁻¹) := by
    filter_upwards [I.tube_open.mem_nhds h] with Y hY
    rw [I.pdf_tube hY]; ring
  have hsX := (I.csAt h).differentiableAt (by norm_num : (2 : WithTop ℕ∞) ≠ 0)
  have hpj : DifferentiableAt ℝ (pd j I.s) X :=
    (contDiff_one_pd (I.csAt h) j).differentiableAt (by norm_num)
  have hd : DifferentiableAt ℝ (fun Y => I.s Y / I.W) X := by fun_prop
  have e1 : pd i (fun Y => deriv I.φ (I.s Y / I.W) * (pd j I.s Y * I.W⁻¹)) X
      = pd i (fun Y => deriv I.φ (I.s Y / I.W)) X * (pd j I.s X * I.W⁻¹)
        + deriv I.φ (I.s X / I.W) * pd i (fun Y => pd j I.s Y * I.W⁻¹) X :=
    pd_mul (F := fun Y => deriv I.φ (I.s Y / I.W)) (G := fun Y => pd j I.s Y * I.W⁻¹)
      ((I.ddφ _).comp X hd) (hpj.mul_const _)
  have e2 := pd_comp_phi (φ := deriv I.φ) (W := I.W) (I.ddφ _) hsX i
  have e3 : pd i (fun Y => pd j I.s Y * I.W⁻¹) X = pd i (pd j I.s) X * I.W⁻¹ := by
    have := pd_const_mul (i := i) I.W⁻¹ hpj
    simpa [mul_comm] using this
  unfold pd at hev ⊢
  rw [hev.fderiv_eq]
  have e1' := e1; unfold pd at e1' e2 e3
  rw [e1', e2, e3]; simp only [div_eq_mul_inv]; try ring


/-! ### The wall decomposition at every point -/

noncomputable def ν (X : P4) : ℝ := √(pd 2 I.s X ^ 2 + pd 3 I.s X ^ 2)
noncomputable def c1 (X : P4) : ℝ := if I.ν X = 0 then 1 else pd 2 I.s X / I.ν X
noncomputable def c2 (X : P4) : ℝ := if I.ν X = 0 then 0 else pd 3 I.s X / I.ν X

lemma ν_sq (X : P4) : I.ν X ^ 2 = pd 2 I.s X ^ 2 + pd 3 I.s X ^ 2 :=
  Real.sq_sqrt (by positivity)

lemma ν_zero {X : P4} (h : I.ν X = 0) : pd 2 I.s X = 0 ∧ pd 3 I.s X = 0 := by
  have := I.ν_sq X; rw [h] at this
  constructor <;> nlinarith [sq_nonneg (pd 2 I.s X), sq_nonneg (pd 3 I.s X)]

lemma νc1 (X : P4) : I.ν X * I.c1 X = pd 2 I.s X := by
  unfold c1; split_ifs with h
  · rw [h, (I.ν_zero h).1]; ring
  · field_simp
lemma νc2 (X : P4) : I.ν X * I.c2 X = pd 3 I.s X := by
  unfold c2; split_ifs with h
  · rw [h, (I.ν_zero h).2]; ring
  · field_simp

lemma unit_c (X : P4) : I.c1 X ^ 2 + I.c2 X ^ 2 = 1 := by
  unfold c1 c2; split_ifs with h
  · norm_num
  · have h2 : I.ν X ^ 2 ≠ 0 := pow_ne_zero 2 h
    rw [div_pow, div_pow, ← add_div, ← I.ν_sq, div_self h2]

/-- the paper's choice `α = φ'/W`, `β = φ''/W²`, `ν = |∇⊥s|`, `n̂ = ∇⊥s/|∇⊥s|`,
`H = (Hess s)⊥` in the tube (any unit `n̂` where `∇⊥s = 0`). -/
noncomputable def tubeWall (X : P4) (h : |I.s X| < I.R') : (C.jetAt X).Wall where
  α := deriv I.φ (I.s X / I.W) / I.W
  β := deriv (deriv I.φ) (I.s X / I.W) / I.W ^ 2
  ν := I.ν X
  c1 := I.c1 X
  c2 := I.c2 X
  Hyy := pd 2 (pd 2 I.s) X
  Hyz := pd 2 (pd 3 I.s) X
  Hzz := pd 3 (pd 3 I.s) X
  unit := I.unit_c X
  py := by
    show pd 2 C.f X = _
    rw [I.pdf_tube h, mul_assoc, I.νc1]; ring
  pz := by
    show pd 3 C.f X = _
    rw [I.pdf_tube h, mul_assoc, I.νc2]; ring
  hyy := by
    show pd 2 (pd 2 C.f) X = _
    have k : ∀ a : ℝ, a * I.ν X ^ 2 * I.c1 X ^ 2 = a * pd 2 I.s X ^ 2 := fun a => by
      rw [← I.νc1]; ring
    rw [I.pdpdf_tube h, k]
    have := I.hW.ne'; field_simp
  hyz := by
    show pd 2 (pd 3 C.f) X = _
    have k : ∀ a : ℝ, a * I.ν X ^ 2 * I.c1 X * I.c2 X = a * (pd 2 I.s X * pd 3 I.s X) :=
      fun a => by rw [← I.νc1, ← I.νc2]; ring
    rw [I.pdpdf_tube h, k]
    have := I.hW.ne'; field_simp
  hzz := by
    show pd 3 (pd 3 C.f) X = _
    have k : ∀ a : ℝ, a * I.ν X ^ 2 * I.c2 X ^ 2 = a * pd 3 I.s X ^ 2 := fun a => by
      rw [← I.νc2]; ring
    rw [I.pdpdf_tube h, k]
    have := I.hW.ne'; field_simp

lemma out_of_not_tube {X : P4} (h : ¬ |I.s X| < I.R') : I.W / 2 < |I.s X| := by
  have := I.hR; push_neg at h; linarith

noncomputable def outWall (X : P4) (h : ¬ |I.s X| < I.R') : (C.jetAt X).Wall :=
  Jet.Wall.flat _ (I.pdf_out (I.out_of_not_tube h) 2) (I.pdf_out (I.out_of_not_tube h) 3)
    (I.pdpdf_out (I.out_of_not_tube h) 2 2) (I.pdpdf_out (I.out_of_not_tube h) 2 3)
    (I.pdpdf_out (I.out_of_not_tube h) 3 3)

/-- the wall structure at every point, built from `f = φ(s/W)`. -/
noncomputable def wall (X : P4) : (C.jetAt X).Wall :=
  if h : |I.s X| < I.R' then I.tubeWall X h else I.outWall X h

end WallInput

/-! ### Continuity and integrability on the slice -/
namespace Config
variable (C : Config)
lemma cpf (i : Fin 4) : Continuous (pd i C.f) := continuous_pd (C.cf.of_le (by norm_num)) i
lemma cpN (i : Fin 4) : Continuous (pd i C.N) := continuous_pd (C.cN.of_le (by norm_num)) i
lemma cppf (i j : Fin 4) : Continuous (pd i (pd j C.f)) := continuous_pd (C.c1f j) i
lemma cppN (i j : Fin 4) : Continuous (pd i (pd j C.N)) := continuous_pd (C.c1N j) i

set_option maxHeartbeats 4000000 in
lemma contR (a b c d : Option (Fin 3)) : Continuous fun X => (C.jetAt X).R a b c d := by
  have hf := C.cf.continuous; have hN := C.cN.continuous
  have h1 := C.cpf 1; have h2 := C.cpf 2; have h3 := C.cpf 3
  have k1 := C.cpN 1; have k2 := C.cpN 2; have k3 := C.cpN 3
  have a11 := C.cppf 1 1; have a12 := C.cppf 1 2; have a13 := C.cppf 1 3
  have a22 := C.cppf 2 2; have a23 := C.cppf 2 3; have a33 := C.cppf 3 3
  have b11 := C.cppN 1 1; have b12 := C.cppN 1 2; have b13 := C.cppN 1 3
  have b22 := C.cppN 2 2; have b23 := C.cppN 2 3; have b33 := C.cppN 3 3
  have hne : ∀ X, C.N X ≠ 0 := C.Nne
  have hne2 : ∀ X, 2 * C.N X ≠ 0 := fun X => mul_ne_zero two_ne_zero (C.Nne X)
  have hne3 : ∀ X, C.N X ^ 2 ≠ 0 := fun X => pow_ne_zero 2 (C.Nne X)
  rcases a with _ | a <;> rcases b with _ | b <;> rcases c with _ | c <;> rcases d with _ | d
  all_goals (try fin_cases a) <;> (try fin_cases b) <;> (try fin_cases c) <;> (try fin_cases d)
  all_goals simp [Jet.R, Jet.E, Jet.B, Jet.S, Jet.Sab, Jet.Bxxa, Jet.Baxb, Jet.Bxyz, Jet.V,
    Jet.P2, Jet.p, Jet.q, Jet.h, Jet.m, jetAt]
  all_goals fun_prop (disch := first | exact hne | exact hne2 | exact hne3)

lemma cont_ρ : Continuous fun X => C.ρ X := by
  have e : (fun X => C.ρ X) = fun X => (C.jetAt X).ρ := funext C.ρ_eq
  rw [e]; unfold Jet.ρ
  exact (continuous_finsetSum _ fun a _ => continuous_finsetSum _ fun b _ =>
    continuous_finsetSum _ fun c _ => continuous_finsetSum _ fun d _ =>
      (C.contR a b c d).pow 2).sqrt

lemma i1_box (L : ℝ) : IntegrableOn (fun s => C.N (ι s) * C.ρ (ι s)) (box L) :=
  ((C.cN.continuous.comp hι).mul (C.cont_ρ.comp hι)).continuousOn.integrableOn_compact
    isCompact_Icc

lemma Xd_eq (x : S) : C.Xd x = C.v ^ 2 * (pd 2 C.f (ι x) ^ 2 + pd 3 C.f (ι x) ^ 2) / C.N (ι x) := by
  simp only [Xd, Jet.V, Jet.P2, jetAt]; have := C.Nne (ι x); field_simp

lemma cont_Xd : Continuous C.Xd := by
  have e : C.Xd = fun x => C.v ^ 2 * (pd 2 C.f (ι x) ^ 2 + pd 3 C.f (ι x) ^ 2) / C.N (ι x) :=
    funext C.Xd_eq
  rw [e]
  exact Continuous.div (continuous_const.mul ((((C.cpf 2).comp hι).pow 2).add
    (((C.cpf 3).comp hι).pow 2))) (C.cN.continuous.comp hι) (fun x => C.Nne _)

lemma Xd_nonneg (x : S) : 0 ≤ C.Xd x := by
  rw [Xd_eq]; have := C.Npos (ι x); positivity

end Config

namespace WallInput
variable {C : Config} (I : WallInput C)

/-- `κ_⊥` of `(Hess s)_⊥` -/
noncomputable def κs (X : P4) : ℝ :=
  √(((pd 2 (pd 2 I.s) X - pd 3 (pd 3 I.s) X)/2)^2 + pd 2 (pd 3 I.s) X^2 + pd 2 (pd 3 I.s) X^2
    + ((pd 3 (pd 3 I.s) X - pd 2 (pd 2 I.s) X)/2)^2) + |pd 2 (pd 2 I.s) X + pd 3 (pd 3 I.s) X| / √2

/-- the paper's `𝓡` integrand: `2√2 v|∇⊥f × ∇⊥N|/N + √2 v |φ'(s/W)|/W κ⊥`. -/
noncomputable def gR (X : P4) : ℝ :=
  2 * √2 * C.v * |pd 2 C.f X * pd 3 C.N X - pd 3 C.f X * pd 2 C.N X| / C.N X
    + √2 * C.v * |deriv I.φ (I.s X / I.W) / I.W| * I.κs X

lemma r_eq (X : P4) : ((C.jetAt X).toPt (I.wall X)).r = I.gR X := by
  unfold wall gR
  split_ifs with h
  · simp [Jet.toPt, tubeWall, Jet.Wall.κ, κs, Config.jetAt]
  · have hout := I.out_of_not_tube h
    have hd : deriv I.φ (I.s X / I.W) = 0 := by
      apply I.deriv_φ_out
      rw [abs_div, abs_of_pos I.hW, lt_div_iff₀ I.hW]; linarith
    simp [Jet.toPt, outWall, Jet.Wall.flat, Jet.Wall.κ, Config.jetAt, hd]

lemma cont_gR : Continuous I.gR := by
  have h2 := C.cpf 2; have h3 := C.cpf 3; have k2 := C.cpN 2; have k3 := C.cpN 3
  have hN := C.cN.continuous
  have t1 : Continuous fun X => 2 * √2 * C.v * |pd 2 C.f X * pd 3 C.N X - pd 3 C.f X * pd 2 C.N X|
      / C.N X := Continuous.div (continuous_const.mul ((h2.mul k3).sub (h3.mul k2)).abs) hN
        (fun X => C.Nne X)
  have t2 : Continuous fun X => √2 * C.v * |deriv I.φ (I.s X / I.W) / I.W| * I.κs X := by
    rw [continuous_iff_continuousAt]; intro X
    by_cases h : |I.s X| < I.R'
    · have cs := I.csAt h
      have a22 := continuousAt_pdpd cs 2 2; have a23 := continuousAt_pdpd cs 2 3
      have a33 := continuousAt_pdpd cs 3 3
      have hφ : Continuous (deriv I.φ) := I.ddφ.continuous
      have hs := I.scont
      unfold κs
      fun_prop
    · have hout := I.out_of_not_tube h
      have hev : (fun X => √2 * C.v * |deriv I.φ (I.s X / I.W) / I.W| * I.κs X)
          =ᶠ[𝓝 X] fun _ => 0 := by
        filter_upwards [I.out_open.mem_nhds hout] with Y hY
        have hd : deriv I.φ (I.s Y / I.W) = 0 := by
          apply I.deriv_φ_out
          rw [abs_div, abs_of_pos I.hW, lt_div_iff₀ I.hW]; try simp only [Set.mem_setOf_eq] at hY
          linarith
        simp [hd]
      exact continuousAt_const.congr hev.symm
  exact t1.add t2

/-! ### Bounded bubble: compact support, integrability, `X > 0` -/

variable {Rb : ℝ} (hbdd : ∀ x : S, Rb ≤ ‖x‖ → I.s (ι x) < -(I.W / 2))
include hbdd

lemma far_out {x : S} (hx : Rb ≤ ‖x‖) : I.W / 2 < |I.s (ι x)| := by
  have := hbdd x hx; rw [lt_abs]; right; linarith

lemma Xd_far {x : S} (hx : Rb ≤ ‖x‖) : C.Xd x = 0 := by
  rw [Config.Xd_eq, I.pdf_out (I.far_out hbdd hx), I.pdf_out (I.far_out hbdd hx)]; simp

lemma gR_far {x : S} (hx : Rb ≤ ‖x‖) : I.gR (ι x) = 0 := by
  have hout := I.far_out hbdd hx
  have hd : deriv I.φ (I.s (ι x) / I.W) = 0 := by
    apply I.deriv_φ_out
    rw [abs_div, abs_of_pos I.hW, lt_div_iff₀ I.hW]; linarith
  simp [gR, I.pdf_out hout, hd]

lemma int_Xd : Integrable C.Xd := by
  refine C.cont_Xd.integrable_of_hasCompactSupport ?_
  refine HasCompactSupport.intro (isCompact_closedBall (0 : S) Rb) fun x hx => ?_
  apply I.Xd_far hbdd
  simp only [Metric.mem_closedBall, dist_zero_right, not_le] at hx; exact hx.le

lemma int_gR : Integrable fun x : S => I.gR (ι x) := by
  refine (I.cont_gR.comp Config.hι).integrable_of_hasCompactSupport ?_
  refine HasCompactSupport.intro (isCompact_closedBall (0 : S) Rb) fun x hx => ?_
  apply I.gR_far hbdd
  simp only [Metric.mem_closedBall, dist_zero_right, not_le] at hx; exact hx.le


omit hbdd in
/-- line `t ↦ ι (x0 + t e_y)` has derivative `ev 2`. -/
lemma hasDerivAt_line (x0 : S) (t : ℝ) :
    HasDerivAt (fun t : ℝ => ι (x0 + t • (Pi.single 1 1 : S))) (ev 2) t := by
  have hl : HasDerivAt (fun t : ℝ => x0 + t • (Pi.single 1 1 : S)) (Pi.single 1 1 : S) t := by
    simpa using ((hasDerivAt_id t).smul_const (Pi.single 1 1 : S)).const_add x0
  have := (hasFDerivAt_ι (x0 + t • (Pi.single 1 1 : S))).comp_hasDerivAt t hl
  rw [Dι_e] at this; exact this

/-- `X > 0`: the bubble has a point with `s ≥ W/2` (so `f = 1`) and is bounded. -/
lemma X_pos (hv : 0 < C.v) (hin : ∃ x0 : S, I.W / 2 ≤ I.s (ι x0)) : 0 < ∫ x, C.Xd x := by
  obtain ⟨x0, hx0⟩ := hin
  set T := |Rb| + ‖x0‖ + 1 with hT
  have hTpos : 0 < T := by positivity
  let F : ℝ → ℝ := fun t => C.f (ι (x0 + t • (Pi.single 1 1 : S)))
  have hF : ∀ t, HasDerivAt F (pd 2 C.f (ι (x0 + t • (Pi.single 1 1 : S)))) t := by
    intro t
    have hd := (C.cf.differentiable (by norm_num) (ι (x0 + t • (Pi.single 1 1 : S)))).hasFDerivAt
    have := hd.comp_hasDerivAt t (hasDerivAt_line x0 t)
    exact this
  have F0 : F 0 = 1 := by
    simp only [F, zero_smul, add_zero]; rw [I.hf]; apply I.φhi
    rw [le_div_iff₀ I.hW]; linarith
  have FT : F T = 0 := by
    simp only [F]; rw [I.hf]; apply I.φlo
    have hn : Rb ≤ ‖x0 + T • (Pi.single 1 1 : S)‖ := by
      have h1 : ‖T • (Pi.single 1 1 : S)‖ = T := by
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos hTpos]
        simp [Pi.norm_single]
      have h2 := norm_sub_norm_le (T • (Pi.single 1 1 : S)) (-x0)
      simp only [sub_neg_eq_add, norm_neg] at h2
      rw [add_comm] at h2
      have := le_abs_self Rb
      linarith
    have := hbdd _ hn
    rw [div_le_iff₀ I.hW]; linarith
  obtain ⟨c, -, hc⟩ := exists_hasDerivAt_eq_slope F (fun t => pd 2 C.f (ι (x0 + t • (Pi.single 1 1 : S))))
    hTpos (fun t _ => (hF t).continuousAt.continuousWithinAt) (fun t _ => hF t)
  rw [F0, FT] at hc
  set x1 := x0 + c • (Pi.single 1 1 : S)
  have hpy : pd 2 C.f (ι x1) ≠ 0 := by
    rw [hc]; exact div_ne_zero (by norm_num) (by rw [sub_zero]; exact hTpos.ne')
  have hpos : 0 < C.Xd x1 := by
    rw [Config.Xd_eq]
    have := C.Npos (ι x1)
    have : 0 < pd 2 C.f (ι x1) ^ 2 := by positivity
    positivity
  rw [integral_pos_iff_support_of_nonneg C.Xd_nonneg (I.int_Xd hbdd)]
  exact (C.cont_Xd.isOpen_support).measure_pos volume ⟨x1, hpos.ne'⟩


/-- Euclidean radius on the slice. -/
noncomputable def rE (x : S) : ℝ := √(∑ j, x j ^ 2)

omit hbdd in
lemma abs_le_rE (x : S) (i : Fin 3) : |x i| ≤ rE x := by
  unfold rE; rw [← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt (Finset.single_le_sum (f := fun j => x j ^ 2)
    (fun j _ => sq_nonneg _) (Finset.mem_univ i))

/-- Fall-off of the lapse from `∇N = −c x/r³ + o(r⁻²)` with `c ≥ 0` (the `o(r⁻²)` remainder
bounded by `g(r)/r²` with `g` nonincreasing, `g → 0`), and of `f` from the bounded bubble. -/
lemma falloff {c R0 L : ℝ} {g : ℝ → ℝ} (hc : 0 ≤ c) (hg : Antitone g)
    (hasym : ∀ x : S, R0 ≤ ‖x‖ → ∀ i : Fin 3,
      |pd i.succ C.N (ι x) + c * x i / rE x ^ 3| ≤ g (rE x) / rE x ^ 2)
    (hL : max R0 (max Rb 1) ≤ L) : C.Falloff L (max (g L) 0) := by
  have hL1 : 1 ≤ L := le_trans (le_trans (le_max_right _ _) (le_max_right _ _)) hL
  have hLR0 : R0 ≤ L := le_trans (le_max_left _ _) hL
  have hLRb : Rb ≤ L := le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hL
  have hLpos : 0 < L := by linarith
  have key : ∀ x : S, ∀ i : Fin 3, |x i| = L →
      R0 ≤ ‖x‖ ∧ L ≤ rE x := by
    intro x i hi
    refine ⟨le_trans hLR0 ?_, hi ▸ abs_le_rE x i⟩
    rw [← hi, ← Real.norm_eq_abs]; exact norm_le_pi_norm x i
  have bound : ∀ x : S, ∀ i : Fin 3, |x i| = L → ∀ e : ℝ, |e| ≤ g (rE x) / rE x ^ 2 →
      e ≤ max (g L) 0 / L ^ 2 := by
    intro x i hi e he
    obtain ⟨-, hr⟩ := key x i hi
    have hrpos : 0 < rE x := by linarith
    have hg0 : 0 ≤ g (rE x) := by
      have h0 := (abs_nonneg e).trans he
      have hp : 0 < rE x ^ 2 := pow_pos hrpos 2
      by_contra hneg; push_neg at hneg
      have : g (rE x) / rE x ^ 2 < 0 := div_neg_of_neg_of_pos hneg hp
      linarith
    have hgL : g (rE x) ≤ g L := hg hr
    calc e ≤ |e| := le_abs_self e
      _ ≤ g (rE x) / rE x ^ 2 := he
      _ ≤ g L / rE x ^ 2 := div_le_div_of_nonneg_right hgL (by positivity)
      _ ≤ g L / L ^ 2 := div_le_div_of_nonneg_left (hg0.trans hgL) (by positivity)
          (pow_le_pow_left₀ hLpos.le hr 2)
      _ ≤ max (g L) 0 / L ^ 2 := div_le_div_of_nonneg_right (le_max_left _ _) (by positivity)
  refine ⟨fun x _ i hi => ?_, fun x _ i hi => ?_, fun x _ hx => ?_⟩
  · have h := hasym x (key x i (by rw [hi, abs_of_pos hLpos])).1 i
    have hr := (key x i (by rw [hi, abs_of_pos hLpos])).2
    have hcx : 0 ≤ c * x i / rE x ^ 3 := by
      rw [hi]; have : 0 < rE x := by linarith
      positivity
    have := bound x i (by rw [hi, abs_of_pos hLpos]) _ h
    linarith
  · have h := hasym x (key x i (by rw [hi, abs_neg, abs_of_pos hLpos])).1 i
    have hr := (key x i (by rw [hi, abs_neg, abs_of_pos hLpos])).2
    have hcx : c * x i / rE x ^ 3 ≤ 0 := by
      rw [hi]; have : 0 < rE x := by linarith
      have : 0 ≤ c * L / rE x ^ 3 := by positivity
      have e : c * -L / rE x ^ 3 = -(c * L / rE x ^ 3) := by ring
      linarith
    have h' : |-(pd i.succ C.N (ι x) + c * x i / rE x ^ 3)| ≤ g (rE x) / rE x ^ 2 := by rwa [abs_neg]
    have := bound x i (by rw [hi, abs_neg, abs_of_pos hLpos]) _ h'
    linarith
  · have hn : Rb ≤ ‖x‖ := le_trans hLRb (by rw [← hx, ← Real.norm_eq_abs]; exact norm_le_pi_norm x 0)
    exact I.pdf_out (I.far_out hbdd hn) 1

end WallInput

/-- **Theorem 1 from the paper's input.** `f = φ(s/W)` with `s ∈ C²` on the tube `|s| < R'`,
`R' > W/2`, `φ ∈ C²` a step from 0 to 1 across `[-1/2, 1/2]`; the bubble is bounded and has a
point with `s ≥ W/2`; `∇N = −c x/r³ + o(r⁻²)` with `c ≥ 0`; `v > 0`; `H` bounds
`e^{-8ζ}η` for every observer (`ζ ≥ 0`) at every point. Then `X > 0` and
`H ≥ 1/(18.63 K₈ + 4(𝓡/X − 74.2)₊)` with the paper's `X` and `𝓡`. -/
theorem thmF_paper {C : Config} (I : WallInput C) (hv : 0 < C.v) {H : ℝ} (hH : 0 ≤ H)
    (hB : ∀ x : S, C.BoostM H (ι x))
    (hin : ∃ x0 : S, I.W / 2 ≤ I.s (ι x0))
    {Rb : ℝ} (hbdd : ∀ x : S, Rb ≤ ‖x‖ → I.s (ι x) < -(I.W / 2))
    {c R0 : ℝ} {g : ℝ → ℝ} (hc : 0 ≤ c) (hg : Antitone g) (hgt : Tendsto g atTop (𝓝 0))
    (hasym : ∀ x : S, R0 ≤ ‖x‖ → ∀ i : Fin 3,
      |pd i.succ C.N (ι x) + c * x i / WallInput.rE x ^ 3| ≤ g (WallInput.rE x) / WallInput.rE x ^ 2) :
    0 < ∫ x, C.v ^ 2 * (pd 2 C.f (ι x) ^ 2 + pd 3 C.f (ι x) ^ 2) / C.N (ι x) ∧
    1 / (18.63 * Pt.K8 + 4 * max ((∫ x, I.gR (ι x))
        / (∫ x, C.v ^ 2 * (pd 2 C.f (ι x) ^ 2 + pd 3 C.f (ι x) ^ 2) / C.N (ι x)) - 74.2) 0) ≤ H := by
  have eX : (fun x => C.v ^ 2 * (pd 2 C.f (ι x) ^ 2 + pd 3 C.f (ι x) ^ 2) / C.N (ι x)) = C.Xd :=
    funext fun x => (C.Xd_eq x).symm
  have eR : (fun x => I.gR (ι x)) = C.Rd (fun x => I.wall (ι x)) :=
    funext fun x => (I.r_eq (ι x)).symm
  rw [eX, eR]
  have hX := I.X_pos hbdd hv hin
  refine ⟨hX, ?_⟩
  refine C.thmF_falloff (fun L => max (g L) 0) (fun L => le_max_right _ _) ?_
    (L0 := max R0 (max Rb 1)) (fun L hL => I.falloff hbdd hc hg hasym hL)
    (fun x => I.wall (ι x)) hB hv.le hH C.i1_box (I.int_Xd hbdd) ?_ hX
  · simpa using hgt.max (tendsto_const_nhds (x := (0:ℝ)))
  · rw [← eR]; exact I.int_gR hbdd


/-! ### `f ∈ C²` and `∂ₜf = 0` from the wall data (so they are not inputs) -/

/-- wall data without a configuration. -/
structure WallData where
  s : P4 → ℝ
  φ : ℝ → ℝ
  W : ℝ
  R' : ℝ
  hW : 0 < W
  hR : W / 2 < R'
  scont : Continuous s
  cs : ContDiffOn ℝ 2 s {X | |s X| < R'}
  cφ : ContDiff ℝ 2 φ
  φlo : ∀ τ, τ ≤ -1/2 → φ τ = 0
  φhi : ∀ τ, 1/2 ≤ τ → φ τ = 1
  /-- `s` does not depend on `t` (on the tube, where it is differentiable). -/
  st : ∀ X, |s X| < R' → pd 0 s X = 0

namespace WallData
variable (D : WallData)

noncomputable def f : P4 → ℝ := fun X => D.φ (D.s X / D.W)

lemma loc_const {X : P4} (h : D.W / 2 < |D.s X|) : ∃ c, D.f =ᶠ[𝓝 X] fun _ => c := by
  have hW := D.hW
  rcases lt_abs.1 h with h1 | h1
  · refine ⟨1, ?_⟩
    filter_upwards [(isOpen_lt continuous_const D.scont).mem_nhds h1] with Y hY
    have hY' : D.W / 2 < D.s Y := hY
    show D.φ (D.s Y / D.W) = 1
    apply D.φhi; rw [le_div_iff₀ hW]; linarith
  · refine ⟨0, ?_⟩
    filter_upwards [(isOpen_lt D.scont continuous_const).mem_nhds
      (show D.s X < -(D.W / 2) by linarith)] with Y hY
    have hY' : D.s Y < -(D.W / 2) := hY
    show D.φ (D.s Y / D.W) = 0
    apply D.φlo; rw [div_le_iff₀ hW]; linarith

lemma contDiff_f : ContDiff ℝ 2 D.f := by
  rw [contDiff_iff_contDiffAt]; intro X
  by_cases h : |D.s X| < D.R'
  · have hs : ContDiffAt ℝ 2 D.s X :=
      D.cs.contDiffAt ((isOpen_lt (continuous_abs.comp D.scont) continuous_const).mem_nhds h)
    exact D.cφ.contDiffAt.comp X (hs.div_const D.W)
  · have hout : D.W / 2 < |D.s X| := by have := D.hR; push_neg at h; linarith
    obtain ⟨c, hc⟩ := D.loc_const hout
    exact contDiffAt_const.congr_of_eventuallyEq hc

lemma pd0_f (X : P4) : pd 0 D.f X = 0 := by
  by_cases h : |D.s X| < D.R'
  · have hs : ContDiffAt ℝ 2 D.s X :=
      D.cs.contDiffAt ((isOpen_lt (continuous_abs.comp D.scont) continuous_const).mem_nhds h)
    rw [show D.f = fun X => D.φ (D.s X / D.W) from rfl,
      pd_comp_phi ((D.cφ.differentiable (by norm_num)) _) (hs.differentiableAt (by norm_num)) 0,
      D.st X h]
    simp
  · have hout : D.W / 2 < |D.s X| := by have := D.hR; push_neg at h; linarith
    obtain ⟨c, hc⟩ := D.loc_const hout
    exact pd_of_eventuallyEq_const hc 0

/-- the configuration with `f = φ(s/W)`: only the lapse data are inputs. -/
noncomputable def config (N : P4 → ℝ) (v : ℝ) (cN : ContDiff ℝ 2 N) (tN : ∀ X, pd 0 N X = 0)
    (Npos : ∀ X, 0 < N X) : Config where
  f := D.f
  N := N
  v := v
  cf := D.contDiff_f
  cN := cN
  tf := D.pd0_f
  tN := tN
  Npos := Npos

/-- the corresponding wall input. -/
def input (N : P4 → ℝ) (v : ℝ) (cN : ContDiff ℝ 2 N) (tN : ∀ X, pd 0 N X = 0)
    (Npos : ∀ X, 0 < N X) : WallInput (D.config N v cN tN Npos) where
  s := D.s
  φ := D.φ
  W := D.W
  R' := D.R'
  hW := D.hW
  hR := D.hR
  scont := D.scont
  cs := D.cs
  cφ := D.cφ
  φlo := D.φlo
  φhi := D.φhi
  hf := fun _ => rfl

end WallData

/-- **Theorem 1 with `f = φ(s/W)` built in**: `f ∈ C²` and `∂ₜf = 0` are derived; the inputs are
the wall data, the lapse (`C²`, `t`-independent, `N > 0`, `∇N = −c x/r³ + o(r⁻²)`, `c ≥ 0`), `v > 0`
and `H ≥ e^{-8ζ}η` for all observers. -/
theorem thmF_paper' (D : WallData) {N : P4 → ℝ} {v : ℝ} (cN : ContDiff ℝ 2 N)
    (tN : ∀ X, pd 0 N X = 0) (Npos : ∀ X, 0 < N X) (hv : 0 < v) {H : ℝ} (hH : 0 ≤ H)
    (hB : ∀ x : S, (D.config N v cN tN Npos).BoostM H (ι x))
    (hin : ∃ x0 : S, D.W / 2 ≤ D.s (ι x0))
    {Rb : ℝ} (hbdd : ∀ x : S, Rb ≤ ‖x‖ → D.s (ι x) < -(D.W / 2))
    {c R0 : ℝ} {g : ℝ → ℝ} (hc : 0 ≤ c) (hg : Antitone g) (hgt : Tendsto g atTop (𝓝 0))
    (hasym : ∀ x : S, R0 ≤ ‖x‖ → ∀ i : Fin 3,
      |pd i.succ N (ι x) + c * x i / WallInput.rE x ^ 3| ≤ g (WallInput.rE x) / WallInput.rE x ^ 2) :
    0 < ∫ x, v ^ 2 * (pd 2 D.f (ι x) ^ 2 + pd 3 D.f (ι x) ^ 2) / N (ι x) ∧
    1 / (18.63 * Pt.K8 + 4 * max ((∫ x, (D.input N v cN tN Npos).gR (ι x))
        / (∫ x, v ^ 2 * (pd 2 D.f (ι x) ^ 2 + pd 3 D.f (ι x) ^ 2) / N (ι x)) - 74.2) 0) ≤ H :=
  thmF_paper (D.input N v cN tN Npos) hv hH hB hin hbdd hc hg hgt hasym

end WarpF
