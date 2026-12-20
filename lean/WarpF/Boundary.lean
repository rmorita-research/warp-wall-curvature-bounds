import WarpF.MainMetric
open MeasureTheory Filter Topology
namespace WarpF
abbrev S := Fin 3 → ℝ
def ι (s : S) : P4 := Fin.cons (α := fun _ => ℝ) 0 s

lemma hasFDerivAt_ι (s : S) :
    HasFDerivAt ι ((0 : S →L[ℝ] ℝ).finCons (ContinuousLinearMap.id ℝ S)) s :=
  (hasFDerivAt_const (0:ℝ) s).finCons (hasFDerivAt_id s)

lemma Dι_e (i : Fin 3) :
    ((0 : S →L[ℝ] ℝ).finCons (ContinuousLinearMap.id ℝ S)) (Pi.single i 1) = ev i.succ := by
  funext k
  refine Fin.cases ?_ (fun k => ?_) k
  · simp [ev]
  · simp [ev, Pi.single_apply]

lemma pd_comp {G : P4 → ℝ} {s : S} (hG : DifferentiableAt ℝ G (ι s)) (i : Fin 3) :
    fderiv ℝ (fun s => G (ι s)) s (Pi.single i 1) = pd i.succ G (ι s) := by
  have h := hG.hasFDerivAt.comp s (hasFDerivAt_ι s)
  rw [show (fun s => G (ι s)) = G ∘ ι from rfl, h.fderiv]
  rw [ContinuousLinearMap.comp_apply, Dι_e]; rfl

lemma contDiff_pd {F : P4 → ℝ} {n : ℕ} (hF : ContDiff ℝ (n + 1) F) (k : Fin 4) :
    ContDiff ℝ n (pd k F) := by
  have h := hF.fderiv_right (m := n) (by norm_cast)
  exact h.clm_apply contDiff_const

lemma continuous_pd {F : P4 → ℝ} (hF : ContDiff ℝ 1 F) (k : Fin 4) : Continuous (pd k F) :=
  (contDiff_pd (n := 0) (by simpa using hF) k).continuous

/-- the box `[-L, L]³` -/
def lo (L : ℝ) : S := fun _ => -L
def hi (L : ℝ) : S := fun _ => L
def box (L : ℝ) : Set S := Set.Icc (lo L) (hi L)
def face (L : ℝ) : Set (Fin 2 → ℝ) := Set.Icc (fun _ => -L) (fun _ => L)

/-- divergence theorem on the box for `C¹` fields on `ℝ⁴` restricted to the slice `t = 0`. -/
lemma div_box {L : ℝ} (hL : 0 ≤ L) (F : Fin 3 → P4 → ℝ) (hF : ∀ i, ContDiff ℝ 1 (F i)) :
    ∫ s in box L, ∑ i, pd i.succ (F i) (ι s)
      = ∑ i : Fin 3, ((∫ x in face L, F i (ι (i.insertNth L x)))
          - ∫ x in face L, F i (ι (i.insertNth (-L) x))) := by
  have hle : lo L ≤ hi L := fun _ => by simp [lo, hi]; linarith
  have hι : Continuous ι := (hasFDerivAt_ι · |>.continuousAt) |> continuous_iff_continuousAt.2
  have hd : ∀ i s, DifferentiableAt ℝ (F i) (ι s) :=
    fun i s => ((hF i).differentiable one_ne_zero) _
  have key := integral_divergence_of_hasFDerivAt_off_countable' (lo L) (hi L) hle
    (fun i s => F i (ι s)) (fun i s => fderiv ℝ (fun s => F i (ι s)) s) ∅ Set.countable_empty
    (fun i => ((hF i).continuous.comp hι).continuousOn)
    (fun s _ i => (((hd i s).hasFDerivAt.comp s (hasFDerivAt_ι s)).differentiableAt).hasFDerivAt)
    (by
      have : (fun x => ∑ i, fderiv ℝ (fun s => F i (ι s)) x (Pi.single i 1))
          = fun s => ∑ i, pd i.succ (F i) (ι s) := by
        funext s; congr 1; funext i; exact pd_comp (hd i s) i
      rw [this]
      exact (continuous_finsetSum _ (fun i _ =>
        (continuous_pd (hF i) _).comp hι)).continuousOn.integrableOn_compact isCompact_Icc)
  have e : ∀ s, ∑ i, fderiv ℝ (fun s => F i (ι s)) s (Pi.single i 1)
      = ∑ i, pd i.succ (F i) (ι s) := fun s => by congr 1; funext i; exact pd_comp (hd i s) i
  simp only [e] at key
  unfold box; rw [key]
  rfl

lemma face_meas (L : ℝ) : MeasurableSet (face L) := measurableSet_Icc

lemma face_bound {L c : ℝ} (hL : 0 ≤ L) (g : (Fin 2 → ℝ) → ℝ) (hg : ContinuousOn g (face L))
    (h : ∀ x ∈ face L, g x ≤ c) : ∫ x in face L, g x ≤ c * (2 * L)^2 := by
  have hle : (fun _ : Fin 2 => -L) ≤ fun _ => L := fun _ => by linarith
  have hv : (volume (face L)).toReal = (2 * L)^2 := by
    unfold face; rw [Real.volume_Icc_pi_toReal hle]; simp; ring
  have hfin : volume (face L) < ⊤ := by unfold face; exact isCompact_Icc.measure_lt_top
  calc ∫ x in face L, g x ≤ ∫ x in face L, c :=
        setIntegral_mono_on (hg.integrableOn_compact isCompact_Icc)
          (integrableOn_const hfin.ne) measurableSet_Icc h
    _ = c * (2 * L)^2 := by
        rw [setIntegral_const, smul_eq_mul, Measure.real, hv, mul_comm]

namespace Config
variable (C : Config)

/-- `Φ = v²(1−f) ∂ₓf / N + ∂ₓN`, so that `∂ₓΦ = dPhi`. -/
noncomputable def Φ (X : P4) : ℝ := C.v^2 * ((1 - C.f X) * pd 1 C.f X) * (C.N X)⁻¹ + pd 1 C.N X

lemma c1f (k : Fin 4) : ContDiff ℝ 1 (pd k C.f) := contDiff_pd (n := 1) (by norm_num; exact C.cf) k
lemma c1N (k : Fin 4) : ContDiff ℝ 1 (pd k C.N) := contDiff_pd (n := 1) (by norm_num; exact C.cN) k

lemma cΦ : ContDiff ℝ 1 C.Φ := by
  have hf : ContDiff ℝ 1 C.f := C.cf.of_le (by norm_num)
  have hN : ContDiff ℝ 1 C.N := C.cN.of_le (by norm_num)
  unfold Φ
  exact ((contDiff_const.mul ((contDiff_const.sub hf).mul (C.c1f 1))).mul
    (hN.inv fun X => C.Nne X)).add (C.c1N 1)

lemma pdΦ (X : P4) : pd 1 C.Φ X = (C.jetAt X).dPhi := by
  have hf := C.df; have hN := C.dN; have hpf := C.dpf 1; have hpN := C.dpN 1
  unfold Φ
  rw [pd_add (by fun_prop (disch := apply C.Nne)) (hpN X),
    pd_mul (F := fun Z => C.v^2 * ((1 - C.f Z) * pd 1 C.f Z)) (G := fun Z => (C.N Z)⁻¹)
      (by fun_prop) ((hN X).inv (C.Nne X)), pd_const_mul _ (by fun_prop),
    pd_mul (by fun_prop) (hpf X), pd_sub (by fun_prop) (hf X), pd_const, pd_inv (hN X) (C.Nne X)]
  simp only [Jet.dPhi, jetAt]
  have := C.Nne X
  field_simp
  ring

/-- Falloff on the faces of the box `[-L,L]³` (slice `t = 0`): the outward normal derivative of
the lapse is at most `ε/L²`, and `∂ₓf = 0` on the faces `x = ±L` (the bubble lies inside). -/
structure Falloff (L ε : ℝ) : Prop where
  out_hi : ∀ s : S, (∀ j, |s j| ≤ L) → ∀ i : Fin 3, s i = L → pd i.succ C.N (ι s) ≤ ε / L^2
  out_lo : ∀ s : S, (∀ j, |s j| ≤ L) → ∀ i : Fin 3, s i = -L → -pd i.succ C.N (ι s) ≤ ε / L^2
  fx : ∀ s : S, (∀ j, |s j| ≤ L) → |s 0| = L → pd 1 C.f (ι s) = 0

lemma face_mem {L : ℝ} (hL : 0 ≤ L) (i : Fin 3) (a : ℝ) (ha : |a| ≤ L) (x : Fin 2 → ℝ)
    (hx : x ∈ face L) : ∀ j, |(i.insertNth a x : S) j| ≤ L := by
  intro j
  rcases eq_or_ne j i with rfl | hj
  · simpa using ha
  · obtain ⟨k, rfl⟩ := Fin.exists_succAbove_eq hj
    simp only [Fin.insertNth_apply_succAbove]
    exact abs_le.2 ⟨hx.1 k, hx.2 k⟩

lemma hι : Continuous ι := continuous_iff_continuousAt.2 fun s => (hasFDerivAt_ι s).continuousAt

lemma flux_hi {L ε : ℝ} (hL : 0 < L) (hF : C.Falloff L ε) (i : Fin 3) :
    ∫ x in face L, pd i.succ C.N (ι (i.insertNth L x)) ≤ 4 * ε := by
  have h := face_bound hL.le (fun x => pd i.succ C.N (ι (i.insertNth L x)))
    (((continuous_pd (C.cN.of_le (by norm_num)) _).comp
      (hι.comp (continuous_const.finInsertNth i continuous_id))).continuousOn)
    (c := ε / L^2)
    (fun x hx => hF.out_hi _ (face_mem hL.le i L (by rw [abs_of_pos hL]) x hx) i (by simp))
  calc _ ≤ ε / L^2 * (2 * L)^2 := h
    _ = 4 * ε := by field_simp; ring

lemma flux_lo {L ε : ℝ} (hL : 0 < L) (hF : C.Falloff L ε) (i : Fin 3) :
    -∫ x in face L, pd i.succ C.N (ι (i.insertNth (-L) x)) ≤ 4 * ε := by
  have h := face_bound hL.le (fun x => -pd i.succ C.N (ι (i.insertNth (-L) x)))
    (((continuous_pd (C.cN.of_le (by norm_num)) _).comp
      (hι.comp (continuous_const.finInsertNth i continuous_id))).neg.continuousOn)
    (c := ε / L^2)
    (fun x hx => hF.out_lo _ (face_mem hL.le i (-L) (by rw [abs_neg, abs_of_pos hL]) x hx) i
      (by simp))
  rw [integral_neg] at h
  calc _ ≤ ε / L^2 * (2 * L)^2 := h
    _ = 4 * ε := by field_simp; ring

lemma cN1 : ContDiff ℝ 1 C.N := C.cN.of_le (by norm_num)

/-- `∫_{[-L,L]³} (N_yy + N_zz) ≤ 16 ε`. -/
lemma sx_bound {L ε : ℝ} (hL : 0 < L) (hF : C.Falloff L ε) :
    ∫ s in box L, ((C.jetAt (ι s)).myy + (C.jetAt (ι s)).mzz) ≤ 16 * ε := by
  let F : Fin 3 → P4 → ℝ := ![fun _ => 0, pd 2 C.N, pd 3 C.N]
  have hF1 : ∀ i, ContDiff ℝ 1 (F i) := by
    intro i; fin_cases i
    · exact contDiff_const
    · exact C.c1N 2
    · exact C.c1N 3
  have e : ∀ s, (C.jetAt (ι s)).myy + (C.jetAt (ι s)).mzz = ∑ i, pd i.succ (F i) (ι s) := by
    intro s; simp [Fin.sum_univ_three, F, pd_const, jetAt]
  simp only [e]
  rw [div_box hL.le F hF1, Fin.sum_univ_three]
  have a1 := C.flux_hi hL hF 1; have a2 := C.flux_hi hL hF 2
  have b1 := C.flux_lo hL hF 1; have b2 := C.flux_lo hL hF 2
  simp only [F, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
    Matrix.head_cons, Matrix.tail_cons, integral_zero, sub_zero, zero_add] at *
  simp at a1 a2 b1 b2 ⊢
  linarith

/-- `∫_{[-L,L]³} ∂ₓΦ ≤ 8 ε`. -/
lemma dPhi_bound {L ε : ℝ} (hL : 0 < L) (hF : C.Falloff L ε) :
    ∫ s in box L, (C.jetAt (ι s)).dPhi ≤ 8 * ε := by
  let F : Fin 3 → P4 → ℝ := ![C.Φ, fun _ => 0, fun _ => 0]
  have hF1 : ∀ i, ContDiff ℝ 1 (F i) := by
    intro i; fin_cases i
    · exact C.cΦ
    · exact contDiff_const
    · exact contDiff_const
  have e : ∀ s, (C.jetAt (ι s)).dPhi = ∑ i, pd i.succ (F i) (ι s) := by
    intro s; simp [Fin.sum_univ_three, F, pd_const]; rw [← C.pdΦ]
  simp only [e]
  rw [div_box hL.le F hF1, Fin.sum_univ_three]
  have onface : ∀ a : ℝ, |a| = L → ∀ x ∈ face L,
      C.Φ (ι ((0 : Fin 3).insertNth a x)) = pd (0 : Fin 3).succ C.N (ι ((0 : Fin 3).insertNth a x)) := by
    intro a ha x hx
    have h0 := hF.fx _ (face_mem hL.le 0 a ha.le x hx) (by simpa using ha)
    simp only [Φ, h0, mul_zero, zero_mul, zero_add]; rfl
  have a0 := C.flux_hi hL hF 0; have b0 := C.flux_lo hL hF 0
  rw [← setIntegral_congr_fun (face_meas L) (onface L (abs_of_pos hL))] at a0
  rw [← setIntegral_congr_fun (face_meas L) (onface (-L) (by rw [abs_neg, abs_of_pos hL]))]
    at b0
  simp only [F, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
    Matrix.head_cons, Matrix.tail_cons, integral_zero, sub_zero, add_zero]
  linarith

/-- integrand of `X` and of `𝓡` on the slice. -/
noncomputable def Xd (s : S) : ℝ :=
  (C.jetAt (ι s)).N * ((C.jetAt (ι s)).V ^ 2 * (C.jetAt (ι s)).P2)
noncomputable def Rd (Wl : ∀ s : S, (C.jetAt (ι s)).Wall) (s : S) : ℝ :=
  ((C.jetAt (ι s)).toPt (Wl s)).r

/-- **Theorem F on the box `[-L,L]³`, no boundary hypothesis**: the boundary terms are bounded
by `16 ε` using the divergence theorem and the falloff on the faces. -/
theorem thmF_box {L ε H : ℝ} (hL : 0 < L) (hε : 0 ≤ ε) (hF : C.Falloff L ε)
    (Wl : ∀ s : S, (C.jetAt (ι s)).Wall) (hB : ∀ s, C.BoostM H (ι s)) (hv : 0 ≤ C.v)
    (hH : 0 ≤ H)
    (i1 : IntegrableOn (fun s => C.N (ι s) * C.ρ (ι s)) (box L))
    (i2 : IntegrableOn C.Xd (box L)) (i3 : IntegrableOn (C.Rd Wl) (box L))
    (hX : 0 < ∫ s in box L, C.Xd s) :
    1 / (18.63 * Pt.K8 + 4 * max ((∫ s in box L, C.Rd Wl s) / (∫ s in box L, C.Xd s) - 74.2) 0
        + 4 * aF (1153/1000) * (16 * ε) / (∫ s in box L, C.Xd s)) ≤ H := by
  have i4 : IntegrableOn (fun s => (C.jetAt (ι s)).myy + (C.jetAt (ι s)).mzz) (box L) := by
    have : Continuous (fun s => pd 2 (pd 2 C.N) (ι s) + pd 3 (pd 3 C.N) (ι s)) :=
      ((continuous_pd (C.c1N 2) 2).comp hι).add ((continuous_pd (C.c1N 3) 3).comp hι)
    exact this.continuousOn.integrableOn_compact isCompact_Icc
  have i5 : IntegrableOn (fun s => (C.jetAt (ι s)).dPhi) (box L) := by
    have e : (fun s => (C.jetAt (ι s)).dPhi) = fun s => pd 1 C.Φ (ι s) := by
      funext s; rw [C.pdΦ]
    rw [e]
    exact ((continuous_pd C.cΦ 1).comp hι).continuousOn.integrableOn_compact isCompact_Icc
  exact C.thmF_metric (μ := volume.restrict (box L)) ι Wl hB hv hH (by positivity) i1 i2 i3 i4 i5
    (C.sx_bound hL hF) ((C.dPhi_bound hL hF).trans (by linarith)) hX

lemma box_mono : Monotone box := by
  intro L L' h s hs
  exact ⟨fun j => le_trans (by simp [lo]; linarith) (hs.1 j),
    fun j => le_trans (hs.2 j) (by simp [hi]; linarith)⟩

/-- **Theorem F with no boundary hypothesis.** `ε(L) → 0` controls the outward normal derivative
of the lapse on the faces of `[-L,L]³` (`∂ₙN ≤ ε(L)/L²`, e.g. `N = 1 + c/r + O(r⁻²)` with `c ≥ 0`
and `∇` of the remainder `O(r⁻³)`), and `∂ₓf = 0` far away. `X` and `𝓡` are integrals over the
whole slice. -/
theorem thmF_falloff {H L0 : ℝ} (ε : ℝ → ℝ) (hε0 : ∀ L, 0 ≤ ε L)
    (hεt : Tendsto ε atTop (𝓝 0)) (hFall : ∀ L, L0 ≤ L → C.Falloff L (ε L))
    (Wl : ∀ s : S, (C.jetAt (ι s)).Wall) (hB : ∀ s, C.BoostM H (ι s)) (hv : 0 ≤ C.v)
    (hH : 0 ≤ H)
    (i1 : ∀ L, IntegrableOn (fun s => C.N (ι s) * C.ρ (ι s)) (box L))
    (i2 : Integrable C.Xd) (i3 : Integrable (C.Rd Wl)) (hX : 0 < ∫ s, C.Xd s) :
    1 / (18.63 * Pt.K8 + 4 * max ((∫ s, C.Rd Wl s) / (∫ s, C.Xd s) - 74.2) 0) ≤ H := by
  set L1 := max L0 1
  let Ln : ℕ → ℝ := fun n => L1 + n
  have hLn : Tendsto Ln atTop atTop := tendsto_atTop_add_const_left _ _ tendsto_natCast_atTop_atTop
  have hLpos : ∀ n, 0 < Ln n := fun n => by
    have : (1:ℝ) ≤ L1 := le_max_right _ _
    have : (0:ℝ) ≤ n := Nat.cast_nonneg n
    simp only [Ln]; linarith
  have hmono : Monotone (fun n => box (Ln n)) := fun a b h =>
    box_mono (by simp only [Ln]; have := (Nat.cast_le (α := ℝ)).2 h; linarith)
  have hU : (⋃ n, box (Ln n)) = Set.univ := by
    refine Set.eq_univ_of_forall fun s => ?_
    obtain ⟨n, hn⟩ := exists_nat_ge (∑ j, |s j|)
    refine Set.mem_iUnion.2 ⟨n, fun j => ?_, fun j => ?_⟩
    all_goals
      have h1 : |s j| ≤ ∑ j, |s j| :=
        Finset.single_le_sum (f := fun j => |s j|) (fun j _ => abs_nonneg _) (Finset.mem_univ j)
      have h2 : (0:ℝ) ≤ L1 := le_trans zero_le_one (le_max_right _ _)
      have h3 := abs_le.1 (h1.trans hn)
      simp only [lo, hi, Ln]
    · linarith [h3.1]
    · linarith [h3.2]
  have tX : Tendsto (fun n => ∫ s in box (Ln n), C.Xd s) atTop (𝓝 (∫ s, C.Xd s)) := by
    have := tendsto_setIntegral_of_monotone (f := C.Xd) (s := fun n => box (Ln n))
      (fun n => (measurableSet_Icc : MeasurableSet (box (Ln n)))) hmono
      (by rw [hU]; exact i2.integrableOn)
    rwa [hU, Measure.restrict_univ] at this
  have tR : Tendsto (fun n => ∫ s in box (Ln n), C.Rd Wl s) atTop (𝓝 (∫ s, C.Rd Wl s)) := by
    have := tendsto_setIntegral_of_monotone (f := C.Rd Wl) (s := fun n => box (Ln n))
      (fun n => (measurableSet_Icc : MeasurableSet (box (Ln n)))) hmono
      (by rw [hU]; exact i3.integrableOn)
    rwa [hU, Measure.restrict_univ] at this
  obtain ⟨N0, hN0⟩ := eventually_atTop.1 (tX.eventually (lt_mem_nhds hX))
  have sh := tendsto_add_atTop_nat N0
  refine thmF_limit (a := aF (1153/1000)) (Xn := fun n => ∫ s in box (Ln (n + N0)), C.Xd s)
    (Rn := fun n => ∫ s in box (Ln (n + N0)), C.Rd Wl s) (δn := fun n => 16 * ε (Ln (n + N0)))
    (tX.comp sh) (tR.comp sh) ?_ hX ?_
  · simpa using ((hεt.comp hLn).comp sh).const_mul 16
  · intro n
    have hL0 : L0 ≤ Ln (n + N0) := by
      have : (0:ℝ) ≤ ((n + N0 : ℕ) : ℝ) := Nat.cast_nonneg _
      simp only [Ln]; linarith [le_max_left L0 1]
    have := C.thmF_box (hLpos _) (hε0 _) (hFall _ hL0) Wl hB hv hH (i1 _) i2.integrableOn
      i3.integrableOn (hN0 _ (Nat.le_add_left _ _))
    exact this

end Config
end WarpF
