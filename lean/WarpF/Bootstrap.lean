import Mathlib

/-!
# Bootstrap for the grazing geodesic (exponential tails)

Abstract continuity argument: as long as the curve stays in the tube `|y-b| ≤ 1/2, |z| ≤ 1/2`
and the momentum stays near its initial value, the momentum changes at rate `≤ K m`;
if `K m T < δ₀` and `K m T² < 1/2`, it never leaves.
-/

open Real Set

namespace WarpF
namespace Tail

lemma mvt0 {g g' : ℝ → ℝ} {t C : ℝ} (ht : 0 ≤ t) (hd : ∀ x ∈ Icc 0 t, HasDerivAt g (g' x) x)
    (hb : ∀ x ∈ Ico 0 t, |g' x| ≤ C) : |g t - g 0| ≤ C * t := by
  have := norm_image_sub_le_of_norm_deriv_le_segment' (f := g) (f' := g') (a := 0) (b := t) (C := C)
    (fun x hx => (hd x hx).hasDerivWithinAt) (fun x hx => by rw [Real.norm_eq_abs]; exact hb x hx)
    t ⟨ht, le_rfl⟩
  simpa [Real.norm_eq_abs] using this

/-- strict tube condition. -/
def Strict (y z Px Py Pz : ℝ → ℝ) (b δ0 : ℝ) (τ : ℝ) : Prop :=
  |y τ - b| < 1/2 ∧ |z τ| < 1/2 ∧ |Px τ - Px 0| < δ0 ∧ |Py τ| < δ0 ∧ |Pz τ| < δ0

/-- non-strict tube condition (where the far-field bounds are assumed). -/
def Good (y z Px Py Pz : ℝ → ℝ) (b δ0 : ℝ) (τ : ℝ) : Prop :=
  |y τ - b| ≤ 1/2 ∧ |z τ| ≤ 1/2 ∧ |Px τ - Px 0| ≤ δ0 ∧ |Py τ| ≤ δ0 ∧ |Pz τ| ≤ δ0

structure BootData where
  y : ℝ → ℝ
  z : ℝ → ℝ
  Px : ℝ → ℝ
  Py : ℝ → ℝ
  Pz : ℝ → ℝ
  y' : ℝ → ℝ
  z' : ℝ → ℝ
  Px' : ℝ → ℝ
  Py' : ℝ → ℝ
  Pz' : ℝ → ℝ
  b : ℝ
  δ0 : ℝ
  K : ℝ
  T : ℝ
  hT : 0 ≤ T
  hK : 0 ≤ K
  dy : ∀ τ ∈ Icc 0 T, HasDerivAt y (y' τ) τ
  dz : ∀ τ ∈ Icc 0 T, HasDerivAt z (z' τ) τ
  dPx : ∀ τ ∈ Icc 0 T, HasDerivAt Px (Px' τ) τ
  dPy : ∀ τ ∈ Icc 0 T, HasDerivAt Py (Py' τ) τ
  dPz : ∀ τ ∈ Icc 0 T, HasDerivAt Pz (Pz' τ) τ
  y0 : y 0 = b
  z0 : z 0 = 0
  Py0 : Py 0 = 0
  Pz0 : Pz 0 = 0
  dyn : ∀ τ ∈ Icc 0 T, Good y z Px Py Pz b δ0 τ →
    |Px' τ| ≤ K ∧ |Py' τ| ≤ K ∧ |Pz' τ| ≤ K ∧ |y' τ| ≤ |Py τ| ∧ |z' τ| ≤ |Pz τ|
  small1 : K * T < δ0
  small2 : K * T * T < 1/2

namespace BootData
variable (D : BootData)

/-- bounds on `[0,t]` from `Good` on `[0,t)`. -/
lemma bounds_of_good {t : ℝ} (ht : t ∈ Icc 0 D.T)
    (hg : ∀ τ ∈ Ico 0 t, Good D.y D.z D.Px D.Py D.Pz D.b D.δ0 τ) :
    |D.Px t - D.Px 0| ≤ D.K * t ∧ |D.Py t| ≤ D.K * t ∧ |D.Pz t| ≤ D.K * t ∧
      |D.y t - D.b| ≤ D.K * D.T * t ∧ |D.z t| ≤ D.K * D.T * t := by
  have sub : ∀ τ ∈ Icc 0 t, τ ∈ Icc 0 D.T := fun τ hτ => ⟨hτ.1, hτ.2.trans ht.2⟩
  have subo : ∀ τ ∈ Ico 0 t, τ ∈ Icc 0 D.T := fun τ hτ => ⟨hτ.1, hτ.2.le.trans ht.2⟩
  have dynI : ∀ τ ∈ Ico 0 t, |D.Px' τ| ≤ D.K ∧ |D.Py' τ| ≤ D.K ∧ |D.Pz' τ| ≤ D.K ∧
      |D.y' τ| ≤ |D.Py τ| ∧ |D.z' τ| ≤ |D.Pz τ| := fun τ hτ => D.dyn τ (subo τ hτ) (hg τ hτ)
  -- momentum bounds at every intermediate time
  have Pyb : ∀ s ∈ Icc 0 t, |D.Py s| ≤ D.K * s := by
    intro s hs
    have := mvt0 hs.1 (fun x hx => D.dPy x (sub x ⟨hx.1, hx.2.trans hs.2⟩))
      (fun x hx => (dynI x ⟨hx.1, hx.2.trans_le hs.2⟩).2.1)
    rwa [D.Py0, sub_zero] at this
  have Pzb : ∀ s ∈ Icc 0 t, |D.Pz s| ≤ D.K * s := by
    intro s hs
    have := mvt0 hs.1 (fun x hx => D.dPz x (sub x ⟨hx.1, hx.2.trans hs.2⟩))
      (fun x hx => (dynI x ⟨hx.1, hx.2.trans_le hs.2⟩).2.2.1)
    rwa [D.Pz0, sub_zero] at this
  refine ⟨mvt0 ht.1 (fun x hx => D.dPx x (sub x hx)) (fun x hx => (dynI x hx).1),
    Pyb t ⟨ht.1, le_rfl⟩, Pzb t ⟨ht.1, le_rfl⟩, ?_, ?_⟩
  · have := mvt0 (C := D.K * D.T) ht.1 (fun x hx => D.dy x (sub x hx)) (fun x hx => by
      refine (dynI x hx).2.2.2.1.trans ((Pyb x ⟨hx.1, hx.2.le⟩).trans ?_)
      exact mul_le_mul_of_nonneg_left (hx.2.le.trans ht.2) D.hK)
    rwa [D.y0] at this
  · have := mvt0 (C := D.K * D.T) ht.1 (fun x hx => D.dz x (sub x hx)) (fun x hx => by
      refine (dynI x hx).2.2.2.2.trans ((Pzb x ⟨hx.1, hx.2.le⟩).trans ?_)
      exact mul_le_mul_of_nonneg_left (hx.2.le.trans ht.2) D.hK)
    rwa [D.z0, sub_zero] at this

lemma strict_of_bounds {t : ℝ} (ht : t ∈ Icc 0 D.T)
    (h : |D.Px t - D.Px 0| ≤ D.K * t ∧ |D.Py t| ≤ D.K * t ∧ |D.Pz t| ≤ D.K * t ∧
      |D.y t - D.b| ≤ D.K * D.T * t ∧ |D.z t| ≤ D.K * D.T * t) :
    Strict D.y D.z D.Px D.Py D.Pz D.b D.δ0 t := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := h
  have a1 : D.K * t ≤ D.K * D.T := mul_le_mul_of_nonneg_left ht.2 D.hK
  have a2 : D.K * D.T * t ≤ D.K * D.T * D.T :=
    mul_le_mul_of_nonneg_left ht.2 (mul_nonneg D.hK D.hT)
  have := D.small1; have := D.small2
  exact ⟨by linarith, by linarith, by linarith, by linarith, by linarith⟩

lemma cont {g g' : ℝ → ℝ} (hd : ∀ τ ∈ Icc 0 D.T, HasDerivAt g (g' τ) τ) :
    ContinuousOn g (Icc 0 D.T) :=
  fun τ hτ => (hd τ hτ).continuousAt.continuousWithinAt

/-- **Bootstrap**: the bounds hold on all of `[0,T]`. -/
theorem boot : ∀ t ∈ Icc 0 D.T,
    |D.Px t - D.Px 0| ≤ D.K * t ∧ |D.Py t| ≤ D.K * t ∧ |D.Pz t| ≤ D.K * t ∧
      |D.y t - D.b| ≤ D.K * D.T * t ∧ |D.z t| ≤ D.K * D.T * t := by
  set bad := Icc 0 D.T ∩ {τ | ¬ Strict D.y D.z D.Px D.Py D.Pz D.b D.δ0 τ} with hbad
  have closed : IsClosed bad := by
    have e : bad = (Icc 0 D.T ∩ (fun τ => |D.y τ - D.b|) ⁻¹' Ici (1/2)) ∪
        ((Icc 0 D.T ∩ (fun τ => |D.z τ|) ⁻¹' Ici (1/2)) ∪
        ((Icc 0 D.T ∩ (fun τ => |D.Px τ - D.Px 0|) ⁻¹' Ici D.δ0) ∪
        ((Icc 0 D.T ∩ (fun τ => |D.Py τ|) ⁻¹' Ici D.δ0) ∪
        (Icc 0 D.T ∩ (fun τ => |D.Pz τ|) ⁻¹' Ici D.δ0)))) := by
      ext τ
      simp only [hbad, Strict, mem_inter_iff, mem_ofPred_eq, mem_union, mem_preimage, mem_Ici,
        not_and_or, not_lt]
      tauto
    rw [e]
    refine IsClosed.union ?_ (IsClosed.union ?_ (IsClosed.union ?_ (IsClosed.union ?_ ?_)))
    · exact ((D.cont D.dy).sub continuousOn_const).abs.preimage_isClosed_of_isClosed
        isClosed_Icc isClosed_Ici
    · exact (D.cont D.dz).abs.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici
    · exact ((D.cont D.dPx).sub continuousOn_const).abs.preimage_isClosed_of_isClosed
        isClosed_Icc isClosed_Ici
    · exact (D.cont D.dPy).abs.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici
    · exact (D.cont D.dPz).abs.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici
  have empty : bad = ∅ := by
    by_contra hne
    have hn : bad.Nonempty := Set.nonempty_iff_ne_empty.mpr hne
    have bdd : BddBelow bad := ⟨0, fun τ hτ => hτ.1.1⟩
    have mem := closed.csInf_mem hn bdd
    set t1 := sInf bad
    have good : ∀ τ ∈ Ico 0 t1, Good D.y D.z D.Px D.Py D.Pz D.b D.δ0 τ := by
      intro τ hτ
      have hs : Strict D.y D.z D.Px D.Py D.Pz D.b D.δ0 τ := by
        by_contra hns
        have : τ ∈ bad := ⟨⟨hτ.1, hτ.2.le.trans mem.1.2⟩, hns⟩
        exact absurd (csInf_le bdd this) (not_le.mpr hτ.2)
      obtain ⟨a, b', c, d, e⟩ := hs
      exact ⟨a.le, b'.le, c.le, d.le, e.le⟩
    exact mem.2 (D.strict_of_bounds mem.1 (D.bounds_of_good mem.1 good))
  intro t ht
  apply D.bounds_of_good ht
  intro τ hτ
  have hτT : τ ∈ Icc 0 D.T := ⟨hτ.1, hτ.2.le.trans ht.2⟩
  have hs : Strict D.y D.z D.Px D.Py D.Pz D.b D.δ0 τ := by
    by_contra hns
    have : τ ∈ bad := ⟨hτT, hns⟩
    rw [empty] at this; exact this
  obtain ⟨a, b', c, d, e⟩ := hs
  exact ⟨a.le, b'.le, c.le, d.le, e.le⟩

end BootData
end Tail
end WarpF
