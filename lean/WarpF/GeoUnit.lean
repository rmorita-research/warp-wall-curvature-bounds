import WarpF.Bootstrap

/-!
# The grazing geodesic at unit lapse

Geodesics of `ds² = -dt² + (dξ + v(1-f)dt)² + dy² + dz²` in Hamiltonian form, parametrized by
proper time, with covariant spatial momenta `P` (= Eulerian components of `u = γ n + P`):
`ξ̇ = P_x - γ v w`, `ẏ = P_y`, `ż = P_z`, `Ṗ_i = -γ v P_x ∂_i f`, `γ = E + v w P_x`, `w = 1 - f`,
with `E = -p_t` constant. Initial data `ξ = 0, y = b, z = 0`, `P = (-a, 0, 0)`, `γ(0) = γ₀`.
In the tube `|y - b| ≤ 1/2, |z| ≤ 1/2`, `|f|, |∇f| ≤ M`. Conclusion: on `[-T, T]` the geodesic stays
in the tube, the momentum changes by `≤ K_c M |τ|`, and `ξ` moves with speed in `[a/2, S]`.
-/

open Real Set

namespace WarpF
namespace Tail

structure GeoUnit where
  v : ℝ
  a : ℝ
  γ0 : ℝ
  b : ℝ
  M : ℝ
  δ0 : ℝ
  T : ℝ
  f3 : ℝ → ℝ → ℝ → ℝ
  gx : ℝ → ℝ → ℝ → ℝ
  gy : ℝ → ℝ → ℝ → ℝ
  gz : ℝ → ℝ → ℝ → ℝ
  ξ : ℝ → ℝ
  y : ℝ → ℝ
  z : ℝ → ℝ
  Px : ℝ → ℝ
  Py : ℝ → ℝ
  Pz : ℝ → ℝ
  hv : 0 < v
  ha : 0 < a
  hγ0 : 0 < γ0
  hM : 0 ≤ M
  hM1 : M ≤ 1 / 2
  hδ : 0 < δ0
  hδa : δ0 ≤ a / 2
  hT : 0 ≤ T
  ξ0 : ξ 0 = 0
  y0 : y 0 = b
  z0 : z 0 = 0
  Px0 : Px 0 = -a
  Py0 : Py 0 = 0
  Pz0 : Pz 0 = 0
  tube : ∀ X Y Z, |Y - b| ≤ 1/2 → |Z| ≤ 1/2 →
    |f3 X Y Z| ≤ M ∧ |gx X Y Z| ≤ M ∧ |gy X Y Z| ≤ M ∧ |gz X Y Z| ≤ M

namespace GeoUnit
variable (G : GeoUnit)

noncomputable def w (τ : ℝ) : ℝ := 1 - G.f3 (G.ξ τ) (G.y τ) (G.z τ)
noncomputable def E : ℝ := G.γ0 + G.v * (1 - G.f3 0 G.b 0) * G.a
noncomputable def γ (τ : ℝ) : ℝ := G.E + G.v * G.w τ * G.Px τ

/-- Hamilton's equations on `[-T, T]`. -/
structure Geodesic : Prop where
  dξ : ∀ τ ∈ Icc (-G.T) G.T, HasDerivAt G.ξ (G.Px τ - G.γ τ * G.v * G.w τ) τ
  dy : ∀ τ ∈ Icc (-G.T) G.T, HasDerivAt G.y (G.Py τ) τ
  dz : ∀ τ ∈ Icc (-G.T) G.T, HasDerivAt G.z (G.Pz τ) τ
  dPx : ∀ τ ∈ Icc (-G.T) G.T, HasDerivAt G.Px
    (-(G.γ τ * G.v * G.Px τ * G.gx (G.ξ τ) (G.y τ) (G.z τ))) τ
  dPy : ∀ τ ∈ Icc (-G.T) G.T, HasDerivAt G.Py
    (-(G.γ τ * G.v * G.Px τ * G.gy (G.ξ τ) (G.y τ) (G.z τ))) τ
  dPz : ∀ τ ∈ Icc (-G.T) G.T, HasDerivAt G.Pz
    (-(G.γ τ * G.v * G.Px τ * G.gz (G.ξ τ) (G.y τ) (G.z τ))) τ

/-- rate constant: `|Ṗ| ≤ K_c M` in the tube. -/
noncomputable def Kc : ℝ := (G.γ0 + 2 * G.v * G.a + G.v * 2 * (G.a + G.δ0)) * G.v * (G.a + G.δ0)

lemma Kc_nonneg : 0 ≤ G.Kc := by
  unfold Kc; have := G.hv; have := G.ha; have := G.hδ; have := G.hγ0; positivity

lemma E_le : |G.E| ≤ G.γ0 + 2 * G.v * G.a := by
  have hf := (G.tube 0 G.b 0 (by simp) (by simp)).1
  have hM1 := G.hM1; have hv := G.hv; have ha := G.ha; have := G.hγ0
  unfold E
  have w2 : |1 - G.f3 0 G.b 0| ≤ 2 := by rw [abs_le] at hf ⊢; constructor <;> linarith
  calc |G.γ0 + G.v * (1 - G.f3 0 G.b 0) * G.a| ≤ |G.γ0| + |G.v * (1 - G.f3 0 G.b 0) * G.a| :=
        abs_add_le _ _
    _ = G.γ0 + G.v * |1 - G.f3 0 G.b 0| * G.a := by
        rw [abs_of_pos (by assumption), abs_mul, abs_mul, abs_of_pos hv, abs_of_pos ha]
    _ ≤ G.γ0 + G.v * 2 * G.a := by gcongr
    _ = _ := by ring

/-- the momentum rate in the tube. -/
lemma rate {Px' gg : ℝ} {τ : ℝ} (hPx : |G.Px τ + G.a| ≤ G.δ0)
    (hin : |G.y τ - G.b| ≤ 1/2) (hz : |G.z τ| ≤ 1/2)
    (hg : |gg| ≤ G.M)
    (he : Px' = -(G.γ τ * G.v * G.Px τ * gg)) : |Px'| ≤ G.Kc * G.M := by
  have hf := (G.tube (G.ξ τ) (G.y τ) (G.z τ) hin hz).1
  have hw : |G.w τ| ≤ 2 := by
    unfold w
    have := G.hM1
    calc |1 - G.f3 (G.ξ τ) (G.y τ) (G.z τ)| ≤ |1| + |G.f3 (G.ξ τ) (G.y τ) (G.z τ)| := abs_sub _ _
      _ ≤ 2 := by rw [abs_one]; linarith
  have hP : |G.Px τ| ≤ G.a + G.δ0 := by
    have : G.Px τ = (G.Px τ + G.a) - G.a := by ring
    rw [this]
    calc |(G.Px τ + G.a) - G.a| ≤ |G.Px τ + G.a| + |G.a| := abs_sub _ _
      _ ≤ G.a + G.δ0 := by rw [abs_of_pos G.ha]; linarith
  have hv := G.hv
  have hγ : |G.γ τ| ≤ G.γ0 + 2 * G.v * G.a + G.v * 2 * (G.a + G.δ0) := by
    unfold γ
    have := G.E_le
    calc |G.E + G.v * G.w τ * G.Px τ| ≤ |G.E| + |G.v * G.w τ * G.Px τ| := abs_add_le _ _
      _ = |G.E| + G.v * |G.w τ| * |G.Px τ| := by rw [abs_mul, abs_mul, abs_of_pos hv]
      _ ≤ G.γ0 + 2 * G.v * G.a + G.v * 2 * (G.a + G.δ0) := by gcongr
  rw [he, abs_neg, abs_mul, abs_mul, abs_mul, abs_of_pos hv]
  unfold Kc
  have := G.ha; have := G.hδ; have := G.hM; have := G.hγ0
  calc |G.γ τ| * G.v * |G.Px τ| * |gg|
      ≤ (G.γ0 + 2 * G.v * G.a + G.v * 2 * (G.a + G.δ0)) * G.v * (G.a + G.δ0) * G.M := by gcongr

lemma hd_neg {f : ℝ → ℝ} {f' x : ℝ} (h : HasDerivAt f f' (-x)) :
    HasDerivAt (fun t => f (-t)) (-f') x := by
  have := h.comp x (hasDerivAt_neg x)
  rw [mul_neg_one] at this
  exact this

variable (hG : G.Geodesic)
include hG

/-- forward bootstrap data. -/
noncomputable def fwd (s1 : G.Kc * G.M * G.T < G.δ0) (s2 : G.Kc * G.M * G.T * G.T < 1/2) :
    BootData where
  y := G.y
  z := G.z
  Px := G.Px
  Py := G.Py
  Pz := G.Pz
  y' := G.Py
  z' := G.Pz
  Px' := fun τ => -(G.γ τ * G.v * G.Px τ * G.gx (G.ξ τ) (G.y τ) (G.z τ))
  Py' := fun τ => -(G.γ τ * G.v * G.Px τ * G.gy (G.ξ τ) (G.y τ) (G.z τ))
  Pz' := fun τ => -(G.γ τ * G.v * G.Px τ * G.gz (G.ξ τ) (G.y τ) (G.z τ))
  b := G.b
  δ0 := G.δ0
  K := G.Kc * G.M
  T := G.T
  hT := G.hT
  hK := mul_nonneg G.Kc_nonneg G.hM
  dy := fun τ hτ => hG.dy τ ⟨by linarith [hτ.1, G.hT], hτ.2⟩
  dz := fun τ hτ => hG.dz τ ⟨by linarith [hτ.1, G.hT], hτ.2⟩
  dPx := fun τ hτ => hG.dPx τ ⟨by linarith [hτ.1, G.hT], hτ.2⟩
  dPy := fun τ hτ => hG.dPy τ ⟨by linarith [hτ.1, G.hT], hτ.2⟩
  dPz := fun τ hτ => hG.dPz τ ⟨by linarith [hτ.1, G.hT], hτ.2⟩
  y0 := G.y0
  z0 := G.z0
  Py0 := G.Py0
  Pz0 := G.Pz0
  dyn := fun τ _ hg => by
    obtain ⟨h1, h2, h3, _, _⟩ := hg
    rw [G.Px0, sub_neg_eq_add] at h3
    obtain ⟨_, ex, ey, ez⟩ := G.tube _ _ _ h1 h2
    exact ⟨G.rate h3 h1 h2 ex rfl, G.rate h3 h1 h2 ey rfl, G.rate h3 h1 h2 ez rfl, le_rfl, le_rfl⟩
  small1 := s1
  small2 := s2

/-- backward bootstrap data (time reversed). -/
noncomputable def bwd (s1 : G.Kc * G.M * G.T < G.δ0) (s2 : G.Kc * G.M * G.T * G.T < 1/2) :
    BootData where
  y := fun τ => G.y (-τ)
  z := fun τ => G.z (-τ)
  Px := fun τ => G.Px (-τ)
  Py := fun τ => G.Py (-τ)
  Pz := fun τ => G.Pz (-τ)
  y' := fun τ => -G.Py (-τ)
  z' := fun τ => -G.Pz (-τ)
  Px' := fun τ => -(-(G.γ (-τ) * G.v * G.Px (-τ) * G.gx (G.ξ (-τ)) (G.y (-τ)) (G.z (-τ))))
  Py' := fun τ => -(-(G.γ (-τ) * G.v * G.Px (-τ) * G.gy (G.ξ (-τ)) (G.y (-τ)) (G.z (-τ))))
  Pz' := fun τ => -(-(G.γ (-τ) * G.v * G.Px (-τ) * G.gz (G.ξ (-τ)) (G.y (-τ)) (G.z (-τ))))
  b := G.b
  δ0 := G.δ0
  K := G.Kc * G.M
  T := G.T
  hT := G.hT
  hK := mul_nonneg G.Kc_nonneg G.hM
  dy := fun τ hτ => hd_neg (hG.dy (-τ) ⟨by linarith [hτ.2], by linarith [hτ.1, G.hT]⟩)
  dz := fun τ hτ => hd_neg (hG.dz (-τ) ⟨by linarith [hτ.2], by linarith [hτ.1, G.hT]⟩)
  dPx := fun τ hτ => hd_neg (hG.dPx (-τ) ⟨by linarith [hτ.2], by linarith [hτ.1, G.hT]⟩)
  dPy := fun τ hτ => hd_neg (hG.dPy (-τ) ⟨by linarith [hτ.2], by linarith [hτ.1, G.hT]⟩)
  dPz := fun τ hτ => hd_neg (hG.dPz (-τ) ⟨by linarith [hτ.2], by linarith [hτ.1, G.hT]⟩)
  y0 := by simp [G.y0]
  z0 := by simp [G.z0]
  Py0 := by simp [G.Py0]
  Pz0 := by simp [G.Pz0]
  dyn := fun τ _ hg => by
    obtain ⟨h1, h2, h3, _, _⟩ := hg
    simp only [neg_zero, G.Px0, sub_neg_eq_add] at h1 h2 h3
    obtain ⟨_, ex, ey, ez⟩ := G.tube _ _ _ h1 h2
    refine ⟨?_, ?_, ?_, by rw [abs_neg], by rw [abs_neg]⟩
    · rw [abs_neg]; exact G.rate h3 h1 h2 ex rfl
    · rw [abs_neg]; exact G.rate h3 h1 h2 ey rfl
    · rw [abs_neg]; exact G.rate h3 h1 h2 ez rfl
  small1 := s1
  small2 := s2

/-- **Bootstrap on `[-T, T]`.** -/
theorem boot_all (s1 : G.Kc * G.M * G.T < G.δ0) (s2 : G.Kc * G.M * G.T * G.T < 1/2) :
    ∀ τ ∈ Icc (-G.T) G.T,
      |G.Px τ + G.a| ≤ G.Kc * G.M * |τ| ∧ |G.Py τ| ≤ G.Kc * G.M * |τ| ∧
      |G.Pz τ| ≤ G.Kc * G.M * |τ| ∧ |G.y τ - G.b| ≤ G.Kc * G.M * G.T * |τ| ∧
      |G.z τ| ≤ G.Kc * G.M * G.T * |τ| := by
  intro τ hτ
  rcases le_total 0 τ with h0 | h0
  · have := (G.fwd hG s1 s2).boot τ ⟨h0, hτ.2⟩
    simp only [fwd, G.Px0, sub_neg_eq_add] at this
    rw [abs_of_nonneg h0]; exact this
  · have := (G.bwd hG s1 s2).boot (-τ) ⟨by linarith, by
      show -τ ≤ G.T; linarith [hτ.1]⟩
    simp only [bwd, neg_neg, neg_zero, G.Px0, sub_neg_eq_add] at this
    rw [abs_of_nonpos h0]; exact this

omit hG in
/-- two-sided mean value bound. -/
lemma mvt_two {g g' : ℝ → ℝ} {t lo hi : ℝ} (ht : 0 ≤ t)
    (hd : ∀ x ∈ Icc 0 t, HasDerivAt g (g' x) x) (hb : ∀ x ∈ Ico 0 t, lo ≤ g' x ∧ g' x ≤ hi) :
    lo * t ≤ g t - g 0 ∧ g t - g 0 ≤ hi * t := by
  set c := (lo + hi) / 2 with hc
  have := mvt0 (g := fun x => g x - c * x) (g' := fun x => g' x - c) (C := (hi - lo) / 2) ht
    (fun x hx => (hd x hx).sub ((hasDerivAt_id x).const_mul c |>.congr_deriv (by simp)))
    (fun x hx => by
      obtain ⟨h1, h2⟩ := hb x hx
      rw [abs_le]; constructor <;> linarith)
  simp only [mul_zero, sub_zero] at this
  rw [abs_le] at this
  have h1 := this.1; have h2 := this.2
  rw [hc] at h1 h2
  constructor <;> nlinarith [h1, h2]

/-- smallness conditions used below. -/
structure Small : Prop where
  s1 : G.Kc * G.M * G.T < G.δ0
  s2 : G.Kc * G.M * G.T * G.T < 1/2
  sγ : G.v * (2 * (G.Kc * G.M * G.T) + 2 * G.a * G.M) ≤ G.γ0 / 2

/-- upper speed. -/
noncomputable def S : ℝ := G.a + G.δ0 + 3 * G.γ0 / 2 * G.v * 2

variable (hS : G.Small)
include hS

lemma in_tube {τ : ℝ} (hτ : τ ∈ Icc (-G.T) G.T) :
    |G.y τ - G.b| ≤ 1/2 ∧ |G.z τ| ≤ 1/2 ∧ |G.Px τ + G.a| ≤ G.δ0 := by
  obtain ⟨h1, -, -, h4, h5⟩ := G.boot_all hG hS.s1 hS.s2 τ hτ
  have hτ' : |τ| ≤ G.T := abs_le.mpr ⟨by linarith [hτ.1], hτ.2⟩
  have K0 : 0 ≤ G.Kc * G.M := mul_nonneg G.Kc_nonneg G.hM
  have a1 : G.Kc * G.M * |τ| ≤ G.Kc * G.M * G.T := mul_le_mul_of_nonneg_left hτ' K0
  have a2 : G.Kc * G.M * G.T * |τ| ≤ G.Kc * G.M * G.T * G.T :=
    mul_le_mul_of_nonneg_left hτ' (mul_nonneg K0 G.hT)
  have := hS.s1; have := hS.s2
  exact ⟨by linarith, by linarith, by linarith⟩

/-- `γ` stays within `γ₀/2` of `γ₀`. -/
lemma γ_bounds {τ : ℝ} (hτ : τ ∈ Icc (-G.T) G.T) :
    G.γ0 / 2 ≤ G.γ τ ∧ G.γ τ ≤ 3 * G.γ0 / 2 := by
  obtain ⟨h1, -, -, -, -⟩ := G.boot_all hG hS.s1 hS.s2 τ hτ
  obtain ⟨t1, t2, -⟩ := G.in_tube hG hS hτ
  have hf := (G.tube (G.ξ τ) _ _ t1 t2).1
  have hf0 := (G.tube 0 G.b 0 (by simp) (by simp)).1
  have hτ' : |τ| ≤ G.T := abs_le.mpr ⟨by linarith [hτ.1], hτ.2⟩
  have K0 : 0 ≤ G.Kc * G.M := mul_nonneg G.Kc_nonneg G.hM
  have a1 : |G.Px τ + G.a| ≤ G.Kc * G.M * G.T :=
    h1.trans (mul_le_mul_of_nonneg_left hτ' K0)
  have key : G.γ τ - G.γ0 = G.v * (G.w τ * (G.Px τ + G.a)
      - G.a * (G.f3 0 G.b 0 - G.f3 (G.ξ τ) (G.y τ) (G.z τ))) := by
    unfold γ E w; ring
  have hw : |G.w τ| ≤ 2 := by
    unfold w; have := G.hM1
    rw [abs_le] at hf ⊢; constructor <;> linarith
  have bnd : |G.w τ * (G.Px τ + G.a) - G.a * (G.f3 0 G.b 0 - G.f3 (G.ξ τ) (G.y τ) (G.z τ))|
      ≤ 2 * (G.Kc * G.M * G.T) + 2 * G.a * G.M := by
    have ha := G.ha
    have e1 : |G.w τ * (G.Px τ + G.a)| ≤ 2 * (G.Kc * G.M * G.T) := by
      rw [abs_mul]; exact mul_le_mul hw a1 (abs_nonneg _) (by norm_num)
    have e2 : |G.a * (G.f3 0 G.b 0 - G.f3 (G.ξ τ) (G.y τ) (G.z τ))| ≤ 2 * G.a * G.M := by
      rw [abs_mul, abs_of_pos ha]
      have : |G.f3 0 G.b 0 - G.f3 (G.ξ τ) (G.y τ) (G.z τ)| ≤ 2 * G.M := by
        rw [abs_le] at hf hf0 ⊢; constructor <;> linarith
      nlinarith
    calc _ ≤ |G.w τ * (G.Px τ + G.a)| + |G.a * (G.f3 0 G.b 0 - G.f3 (G.ξ τ) (G.y τ) (G.z τ))| :=
          abs_sub _ _
      _ ≤ _ := add_le_add e1 e2
  have hv := G.hv
  have : |G.γ τ - G.γ0| ≤ G.γ0 / 2 := by
    rw [key, abs_mul, abs_of_pos hv]
    exact (mul_le_mul_of_nonneg_left bnd hv.le).trans hS.sγ
  rw [abs_le] at this
  constructor <;> linarith

/-- the comoving speed `-ξ̇ ∈ [a/2, S]`. -/
lemma speed {τ : ℝ} (hτ : τ ∈ Icc (-G.T) G.T) :
    G.a / 2 ≤ -(G.Px τ - G.γ τ * G.v * G.w τ) ∧ -(G.Px τ - G.γ τ * G.v * G.w τ) ≤ G.S := by
  obtain ⟨t1, t2, t3⟩ := G.in_tube hG hS hτ
  obtain ⟨g1, g2⟩ := G.γ_bounds hG hS hτ
  have hf := (G.tube (G.ξ τ) _ _ t1 t2).1
  have hM1 := G.hM1; have hv := G.hv; have hγ0 := G.hγ0; have hδa := G.hδa
  have w1 : 1 / 2 ≤ G.w τ := by unfold w; rw [abs_le] at hf; linarith
  have w2 : G.w τ ≤ 2 := by unfold w; rw [abs_le] at hf; linarith
  rw [abs_le] at t3
  have γ0' : 0 ≤ G.γ τ := by linarith
  have p1 : 0 ≤ G.γ τ * G.v * G.w τ := by positivity
  have p2 : G.γ τ * G.v * G.w τ ≤ 3 * G.γ0 / 2 * G.v * 2 := by
    have := mul_le_mul_of_nonneg_left w2 (mul_nonneg γ0' hv.le)
    have := mul_le_mul_of_nonneg_right g2 hv.le
    nlinarith
  unfold S
  constructor <;> linarith

/-- `|ξ(τ)|` grows linearly: `(a/2)|τ| ≤ |ξ(τ)| ≤ S |τ|`. -/
theorem ξ_lin {τ : ℝ} (hτ : τ ∈ Icc (-G.T) G.T) :
    G.a / 2 * |τ| ≤ |G.ξ τ| ∧ |G.ξ τ| ≤ G.S * |τ| := by
  rcases le_total 0 τ with h0 | h0
  · have := mvt_two (g := G.ξ) (g' := fun x => G.Px x - G.γ x * G.v * G.w x)
      (lo := -G.S) (hi := -(G.a / 2)) h0
      (fun x hx => hG.dξ x ⟨by linarith [hx.1, G.hT], hx.2.trans hτ.2⟩)
      (fun x hx => by
        have := G.speed hG hS (τ := x) ⟨by linarith [hx.1, G.hT], hx.2.le.trans hτ.2⟩
        constructor <;> linarith [this.1, this.2])
    rw [G.ξ0, sub_zero] at this
    obtain ⟨h1, h2⟩ := this
    have ha := G.ha
    have e1 : -(G.a / 2) * τ = -(G.a / 2 * τ) := by ring
    have e2 : -G.S * τ = -(G.S * τ) := by ring
    rw [e1] at h2; rw [e2] at h1
    have : 0 ≤ G.a / 2 * τ := by positivity
    rw [abs_of_nonneg h0, abs_of_nonpos (by linarith)]
    constructor <;> linarith
  · have := mvt_two (g := fun x => G.ξ (-x)) (g' := fun x => -(G.Px (-x) - G.γ (-x) * G.v * G.w (-x)))
      (t := -τ) (lo := G.a / 2) (hi := G.S) (by linarith)
      (fun x hx => hd_neg (hG.dξ (-x) ⟨by linarith [hx.2, hτ.1], by linarith [hx.1, G.hT]⟩))
      (fun x hx => G.speed hG hS (τ := -x) ⟨by linarith [hx.2.le, hτ.1], by linarith [hx.1, G.hT]⟩)
    simp only [neg_neg, neg_zero, G.ξ0, sub_zero] at this
    obtain ⟨h1, h2⟩ := this
    have ha := G.ha
    have : 0 ≤ G.a / 2 * -τ := mul_nonneg (by positivity) (by linarith)
    rw [abs_of_nonpos h0, abs_of_nonneg (by linarith)]
    constructor <;> linarith

end GeoUnit
end Tail
end WarpF
