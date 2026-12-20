import WarpF.TailJet
import WarpF.TailMetric
import WarpF.GeoUnit
import WarpF.FarField
import WarpF.Boost
import WarpF.TailInt
import WarpF.WallBridge

/-!
# Exponential tails: assembly (unit lapse)

Inputs: a metric `C` with `N ≡ 1` whose `f` equals the far-field profile `P.f = F(q)` on the
half-space `y > R₀`; for every large `b` a geodesic (Hamilton's equations, `GeoUnit.Geodesic`)
through `(ξ,y,z) = (0,b,0)` with Eulerian momentum `(-a,0,0)` and `γ(0) = γ₀`, defined on
`[-T, T]`, `T = m^{-2/5}`, `m = e^{-λ b}`. Assumption 1 on all admissible segments is the only
other hypothesis; the conclusion is `False`.
-/

open Real Filter Topology MeasureTheory

namespace WarpF
namespace Tail

/-- spatial point `(t,ξ,y,z) = (0,ξ,y,z)`. -/
def pt (ξ y z : ℝ) : P4 := ![0, ξ, y, z]

@[simp] lemma pt1 (ξ y z : ℝ) : pt ξ y z 1 = ξ := rfl
@[simp] lemma pt2 (ξ y z : ℝ) : pt ξ y z 2 = y := rfl
@[simp] lemma pt3 (ξ y z : ℝ) : pt ξ y z 3 = z := rfl

lemma pd_congr {F G : P4 → ℝ} {X : P4} (h : F =ᶠ[𝓝 X] G) (i : Fin 4) : pd i F X = pd i G X := by
  unfold pd; rw [h.fderiv_eq]

lemma pdpd_congr {F G : P4 → ℝ} {X : P4} (h : F =ᶠ[𝓝 X] G) (i j : Fin 4) :
    pd i (pd j F) X = pd i (pd j G) X := by
  have h2 : pd j F =ᶠ[𝓝 X] pd j G := by
    filter_upwards [h.eventually_nhds] with Y hY
    exact pd_congr hY j
  exact pd_congr h2 i

structure Setup where
  P : FarProfile
  C : Config
  pa : ℝ
  γ0 : ℝ
  R0 : ℝ
  bgeo : ℝ
  hpa : 0 < pa
  hγ0 : 0 < γ0
  hN1 : ∀ X, C.N X = 1
  hv : 0 < C.v
  hfar : ∀ X, R0 < X 2 → C.f X = P.f X
  ξ : ℝ → ℝ → ℝ
  y : ℝ → ℝ → ℝ
  z : ℝ → ℝ → ℝ
  Px : ℝ → ℝ → ℝ
  Py : ℝ → ℝ → ℝ
  Pz : ℝ → ℝ → ℝ
  ξ0 : ∀ b, ξ b 0 = 0
  y0 : ∀ b, y b 0 = b
  z0 : ∀ b, z b 0 = 0
  Px0 : ∀ b, Px b 0 = -pa
  Py0 : ∀ b, Py b 0 = 0
  Pz0 : ∀ b, Pz b 0 = 0
  /-- Hamilton's equations for the geodesic of parameter `b` on `[-T, T]`, with
  `w = 1 - f`, `E = γ₀ + v (1 - f(0,b,0)) a`, `γ = E + v w P_x`. -/
  ham : ∀ b, bgeo ≤ b → ∀ τ ∈ Set.Icc (-TT P.lam b) (TT P.lam b),
    let w := 1 - C.f (pt (ξ b τ) (y b τ) (z b τ))
    let γ := (γ0 + C.v * (1 - C.f (pt 0 b 0)) * pa) + C.v * w * Px b τ
    HasDerivAt (ξ b) (Px b τ - γ * C.v * w) τ ∧ HasDerivAt (y b) (Py b τ) τ ∧
    HasDerivAt (z b) (Pz b τ) τ ∧
    HasDerivAt (Px b) (-(γ * C.v * Px b τ * pd 1 C.f (pt (ξ b τ) (y b τ) (z b τ)))) τ ∧
    HasDerivAt (Py b) (-(γ * C.v * Px b τ * pd 2 C.f (pt (ξ b τ) (y b τ) (z b τ)))) τ ∧
    HasDerivAt (Pz b) (-(γ * C.v * Px b τ * pd 3 C.f (pt (ξ b τ) (y b τ) (z b τ)))) τ

namespace Setup
variable (S : Setup)

noncomputable def f3 (X Y Z : ℝ) : ℝ := S.C.f (pt X Y Z)
noncomputable def g1 (X Y Z : ℝ) : ℝ := pd 1 S.C.f (pt X Y Z)
noncomputable def g2 (X Y Z : ℝ) : ℝ := pd 2 S.C.f (pt X Y Z)
noncomputable def g3 (X Y Z : ℝ) : ℝ := pd 3 S.C.f (pt X Y Z)

/-- the bound for `f` and its first two derivatives, in units of `m`. -/
noncomputable def Mf : ℝ := S.P.Cu * exp (S.P.lam * S.P.K0) * (1 + S.P.D1 + (S.P.D1 ^ 2 + S.P.D2))

lemma D1_nonneg : 0 ≤ S.P.D1 := by
  unfold FarProfile.D1; have := S.P.cm_ge; have := (abs_nonneg _).trans (S.P.hB1 0); linarith
lemma D2_nonneg : 0 ≤ S.P.D2 := by
  unfold FarProfile.D2; have := S.P.cm_ge; have := (abs_nonneg _).trans (S.P.hB2 0); nlinarith
lemma Mf_nonneg : 0 ≤ S.Mf := by
  unfold Mf; have := S.D1_nonneg; have := S.D2_nonneg; have := S.P.hCu; positivity

/-- conditions on `b` for the far-field bounds. -/
structure FarB (b : ℝ) : Prop where
  b4 : 4 ≤ b
  q0 : S.P.q0 ≤ b - S.P.K0
  R0 : S.R0 < b - 1 / 2
  big : 4 * S.P.Cu * S.P.cm / S.P.cl ≤ b - 1 / 2

variable {S}

lemma FarB.tube {b : ℝ} (hb : S.FarB b) {X : P4} (hy : |X 2 - b| ≤ 1 / 2) (hz : |X 3| ≤ 1 / 2) :
    FarProfile.InTube S.P b X := ⟨by linarith [hb.b4], hb.q0, hy, hz⟩

lemma FarB.near {b : ℝ} (hb : S.FarB b) {X : P4} (hy : |X 2 - b| ≤ 1 / 2) :
    S.C.f =ᶠ[𝓝 X] S.P.f := by
  have : S.R0 < X 2 := by have := (abs_le.mp hy).1; linarith [hb.R0]
  filter_upwards [(continuous_apply 2).continuousAt.eventually (isOpen_Ioi.mem_nhds this)]
    with Y hY using S.hfar Y hY

section bounds
variable {b : ℝ} (hb : S.FarB b) {X : P4} (hy : |X 2 - b| ≤ 1 / 2) (hz : |X 3| ≤ 1 / 2)
include hb hy hz

lemma FarB.f_le : |S.C.f X| ≤ S.Mf * exp (-(S.P.lam * b)) := by
  have e : S.C.f X = S.P.f X := (hb.near hy).eq_of_nhds
  rw [e]
  refine ((hb.tube hy hz).f_le).trans ?_
  unfold Setup.Mf
  have := S.D1_nonneg; have := S.D2_nonneg; have := S.P.hCu
  have : 0 ≤ S.P.Cu * exp (S.P.lam * S.P.K0) * exp (-(S.P.lam * b)) := by positivity
  nlinarith

lemma FarB.pdf_le (i : Fin 4) : |pd i S.C.f X| ≤ S.Mf * exp (-(S.P.lam * b)) := by
  rw [pd_congr (hb.near hy)]
  refine ((hb.tube hy hz).pdf_le i).trans ?_
  unfold Setup.Mf
  have := S.D1_nonneg; have := S.D2_nonneg; have := S.P.hCu
  have : 0 ≤ S.P.Cu * exp (S.P.lam * S.P.K0) * exp (-(S.P.lam * b)) := by positivity
  nlinarith

lemma FarB.pdpdf_le (i j : Fin 4) : |pd i (pd j S.C.f) X| ≤ S.Mf * exp (-(S.P.lam * b)) := by
  rw [pdpd_congr (hb.near hy)]
  refine ((hb.tube hy hz).pdpdf_le i j).trans ?_
  unfold Setup.Mf
  have := S.D1_nonneg; have := S.D2_nonneg; have := S.P.hCu
  have : 0 ≤ S.P.Cu * exp (S.P.lam * S.P.K0) * exp (-(S.P.lam * b)) := by positivity
  nlinarith

lemma FarB.lap_eq : pd 2 (pd 2 S.C.f) X + pd 3 (pd 3 S.C.f) X
    = pd 2 (pd 2 S.P.f) X + pd 3 (pd 3 S.P.f) X := by
  rw [pdpd_congr (hb.near hy), pdpd_congr (hb.near hy)]

end bounds

noncomputable def m (b : ℝ) : ℝ := mm S.P.lam b
noncomputable def T (b : ℝ) : ℝ := TT S.P.lam b
noncomputable def γS (b τ : ℝ) : ℝ :=
  (S.γ0 + S.C.v * (1 - S.C.f (pt 0 b 0)) * S.pa)
    + S.C.v * (1 - S.C.f (pt (S.ξ b τ) (S.y b τ) (S.z b τ))) * S.Px b τ
noncomputable def δ0 : ℝ := S.pa / 2
noncomputable def KcS : ℝ := (S.γ0 + 2 * S.C.v * S.pa + S.C.v * 2 * (S.pa + S.δ0)) * S.C.v * (S.pa + S.δ0)

/-- all conditions on `b`. -/
structure Good (b : ℝ) : Prop where
  far : S.FarB b
  geo : S.bgeo ≤ b
  M1 : S.Mf * S.m b ≤ 1 / 2
  s1 : S.KcS * (S.Mf * S.m b) * S.T b < S.δ0
  s2 : S.KcS * (S.Mf * S.m b) * S.T b * S.T b < 1 / 2
  sγ : S.C.v * (2 * (S.KcS * (S.Mf * S.m b) * S.T b) + 2 * S.pa * (S.Mf * S.m b)) ≤ S.γ0 / 2

/-- the geodesic of parameter `b` as a `GeoUnit`. -/
noncomputable def geo {b : ℝ} (hb : S.Good b) : GeoUnit where
  v := S.C.v
  a := S.pa
  γ0 := S.γ0
  b := b
  M := S.Mf * S.m b
  δ0 := S.δ0
  T := S.T b
  f3 := S.f3
  gx := S.g1
  gy := S.g2
  gz := S.g3
  ξ := S.ξ b
  y := S.y b
  z := S.z b
  Px := S.Px b
  Py := S.Py b
  Pz := S.Pz b
  hv := S.hv
  ha := S.hpa
  hγ0 := S.hγ0
  hM := mul_nonneg S.Mf_nonneg (mm_pos _ _).le
  hM1 := hb.M1
  hδ := by unfold δ0; have := S.hpa; positivity
  hδa := by unfold δ0; rfl
  hT := (TT_pos _ _).le
  ξ0 := S.ξ0 b
  y0 := S.y0 b
  z0 := S.z0 b
  Px0 := S.Px0 b
  Py0 := S.Py0 b
  Pz0 := S.Pz0 b
  tube := fun X Y Z hy hz => by
    have hy' : |pt X Y Z 2 - b| ≤ 1 / 2 := by simpa using hy
    have hz' : |pt X Y Z 3| ≤ 1 / 2 := by simpa using hz
    exact ⟨hb.far.f_le hy' hz', hb.far.pdf_le hy' hz' 1, hb.far.pdf_le hy' hz' 2,
      hb.far.pdf_le hy' hz' 3⟩

lemma geo_geodesic {b : ℝ} (hb : S.Good b) : (S.geo hb).Geodesic := by
  have h := S.ham b hb.geo
  refine ⟨fun τ hτ => (h τ hτ).1, fun τ hτ => (h τ hτ).2.1, fun τ hτ => (h τ hτ).2.2.1,
    fun τ hτ => (h τ hτ).2.2.2.1, fun τ hτ => (h τ hτ).2.2.2.2.1, fun τ hτ => (h τ hτ).2.2.2.2.2⟩

lemma geo_small {b : ℝ} (hb : S.Good b) : (S.geo hb).Small := ⟨hb.s1, hb.s2, hb.sγ⟩

lemma geo_γ {b : ℝ} (hb : S.Good b) (τ : ℝ) : (S.geo hb).γ τ = S.γS b τ := rfl
lemma geo_Kc {b : ℝ} (hb : S.Good b) : (S.geo hb).Kc = S.KcS := rfl

lemma tendsto_exp_lin {c : ℝ} (hc : 0 < c) (K : ℝ) :
    Tendsto (fun b : ℝ => K * exp (-(c * b))) atTop (𝓝 0) := by
  have : Tendsto (fun b : ℝ => exp (-(c * b))) atTop (𝓝 0) :=
    Real.tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop hc)
  simpa using this.const_mul K

lemma mT (b : ℝ) : S.m b * S.T b = exp (-(3 / 5 * S.P.lam * b)) := by
  unfold m T mm TT; rw [← exp_add]; congr 1; ring
lemma mTT (b : ℝ) : S.m b * S.T b * S.T b = exp (-(1 / 5 * S.P.lam * b)) := by
  rw [S.mT]; unfold T TT; rw [← exp_add]; congr 1; ring
lemma m_eq (b : ℝ) : S.m b = exp (-(1 * S.P.lam * b)) := by unfold m mm; congr 1; ring

lemma eventually_good : ∀ᶠ b in atTop, S.Good b := by
  have hl := S.P.hlam
  have l1 : (0:ℝ) < 1 * S.P.lam := by linarith
  have l3 : (0:ℝ) < 3 / 5 * S.P.lam := by linarith
  have l5 : (0:ℝ) < 1 / 5 * S.P.lam := by linarith
  have hδ : 0 < S.δ0 := by unfold δ0; have := S.hpa; positivity
  have e1 := (tendsto_exp_lin l1 S.Mf).eventually (gt_mem_nhds (show (0:ℝ) < 1 / 2 by norm_num))
  have e2 := (tendsto_exp_lin l3 (S.KcS * S.Mf)).eventually (gt_mem_nhds hδ)
  have e3 := (tendsto_exp_lin l5 (S.KcS * S.Mf)).eventually
    (gt_mem_nhds (show (0:ℝ) < 1 / 2 by norm_num))
  have t4 := ((tendsto_exp_lin l3 (S.C.v * 2 * S.KcS * S.Mf)).add
    (tendsto_exp_lin l1 (S.C.v * 2 * S.pa * S.Mf)))
  rw [add_zero] at t4
  have e4 := t4.eventually (gt_mem_nhds (show (0:ℝ) < S.γ0 / 2 by have := S.hγ0; positivity))
  filter_upwards [e1, e2, e3, e4, eventually_ge_atTop 4, eventually_ge_atTop (S.P.q0 + S.P.K0),
    eventually_gt_atTop (S.R0 + 1 / 2), eventually_ge_atTop (4 * S.P.Cu * S.P.cm / S.P.cl + 1 / 2),
    eventually_ge_atTop S.bgeo] with b h1 h2 h3 h4 h5 h6 h7 h8 h9
  refine ⟨⟨h5, by linarith, by linarith, by linarith⟩, h9, ?_, ?_, ?_, ?_⟩
  · rw [S.m_eq]; linarith
  · have : S.KcS * (S.Mf * S.m b) * S.T b = S.KcS * S.Mf * (S.m b * S.T b) := by ring
    rw [this, S.mT]; exact h2
  · have : S.KcS * (S.Mf * S.m b) * S.T b * S.T b = S.KcS * S.Mf * (S.m b * S.T b * S.T b) := by
      ring
    rw [this, S.mTT]; exact h3
  · have : S.C.v * (2 * (S.KcS * (S.Mf * S.m b) * S.T b) + 2 * S.pa * (S.Mf * S.m b))
        = S.C.v * 2 * S.KcS * S.Mf * (S.m b * S.T b) + S.C.v * 2 * S.pa * S.Mf * S.m b := by ring
    rw [this, S.mT, S.m_eq]; exact h4.le

noncomputable def b0 : ℝ := Classical.choose (eventually_atTop.mp S.eventually_good)
lemma good {b : ℝ} (hb : S.b0 ≤ b) : S.Good b :=
  Classical.choose_spec (eventually_atTop.mp S.eventually_good) b hb

/-- the jet along the geodesic. -/
noncomputable def J (b τ : ℝ) : Jet := S.C.jetAt (pt (S.ξ b τ) (S.y b τ) (S.z b τ))
noncomputable def L : ℝ := 3 * S.γ0 / 2 + 3 * S.pa / 2
noncomputable def Sspd : ℝ := S.pa + S.δ0 + 3 * S.γ0 / 2 * S.C.v * 2
noncomputable def c3 : ℝ := √S.P.cm - 1
noncomputable def Ct : ℝ := 4 * S.P.Cu * exp (S.P.lam * S.P.K0)
noncomputable def tl (b τ : ℝ) : ℝ := S.Ct * S.m b * exp (-(S.P.lam * S.c3 * |S.ξ b τ|))

lemma c3_pos : 0 < S.c3 := by
  unfold c3
  have : 1 < S.P.cm := by unfold FarProfile.cm; have := S.P.ha; have : 0 < 1 / S.P.a ^ 2 := by positivity
                          linarith
  have : 1 < √S.P.cm := by rw [Real.lt_sqrt (by norm_num)]; linarith
  linarith

lemma Sspd_pos : 0 < S.Sspd := by
  unfold Sspd δ0; have := S.hpa; have := S.hγ0; have := S.hv; positivity

section along
variable {b τ : ℝ} (hb : S.b0 ≤ b) (hτ : |τ| ≤ S.T b)
include hb hτ

lemma Icc_of : τ ∈ Set.Icc (-S.T b) (S.T b) := ⟨by linarith [(abs_le.mp hτ).1], (abs_le.mp hτ).2⟩

lemma tubeτ : |S.y b τ - b| ≤ 1 / 2 ∧ |S.z b τ| ≤ 1 / 2 ∧ |S.Px b τ + S.pa| ≤ S.δ0 :=
  (S.geo (S.good hb)).in_tube (S.geo_geodesic _) (S.geo_small _) (S.Icc_of hb hτ)

lemma γτ : S.γ0 / 2 ≤ S.γS b τ ∧ S.γS b τ ≤ 3 * S.γ0 / 2 :=
  (S.geo (S.good hb)).γ_bounds (S.geo_geodesic _) (S.geo_small _) (S.Icc_of hb hτ)

lemma bootτ : |S.Py b τ| ≤ S.KcS * (S.Mf * S.m b) * S.T b ∧
    |S.Pz b τ| ≤ S.KcS * (S.Mf * S.m b) * S.T b := by
  have h := (S.geo (S.good hb)).boot_all (S.geo_geodesic _) (S.good hb).s1 (S.good hb).s2 τ
    (S.Icc_of hb hτ)
  have K0 : 0 ≤ S.KcS * (S.Mf * S.m b) := mul_nonneg (S.geo (S.good hb)).Kc_nonneg
    (mul_nonneg S.Mf_nonneg (mm_pos _ _).le)
  have := mul_le_mul_of_nonneg_left hτ K0
  exact ⟨h.2.1.trans this, h.2.2.1.trans this⟩

lemma ξτ : S.pa / 2 * |τ| ≤ |S.ξ b τ| ∧ |S.ξ b τ| ≤ S.Sspd * |τ| :=
  (S.geo (S.good hb)).ξ_lin (S.geo_geodesic _) (S.geo_small _) (S.Icc_of hb hτ)

lemma unitjet : UnitJet (S.J b τ) (S.Mf * S.m b) := by
  obtain ⟨hy, hz, -⟩ := S.tubeτ hb hτ
  have hy' : |pt (S.ξ b τ) (S.y b τ) (S.z b τ) 2 - b| ≤ 1 / 2 := by simpa using hy
  have hz' : |pt (S.ξ b τ) (S.y b τ) (S.z b τ) 3| ≤ 1 / 2 := by simpa using hz
  have F := (S.good hb).far
  obtain ⟨hN, hqx, hqy, hqz, h1, h2, h3, h4, h5, h6⟩ :=
    unit_jet S.C S.hN1 (pt (S.ξ b τ) (S.y b τ) (S.z b τ))
  have M1 : S.Mf * S.m b ≤ 1 / 2 := (S.good hb).M1
  have me : S.m b = exp (-(S.P.lam * b)) := rfl
  rw [me] at M1
  have fl := F.f_le hy' hz'
  have e1 : ∀ i, |pd i S.C.f (pt (S.ξ b τ) (S.y b τ) (S.z b τ))| ≤ S.Mf * S.m b := by
    intro i; rw [me]; exact F.pdf_le hy' hz' i
  have e2 : ∀ i j, |pd i (pd j S.C.f) (pt (S.ξ b τ) (S.y b τ) (S.z b τ))| ≤ S.Mf * S.m b := by
    intro i j; rw [me]; exact F.pdpdf_le hy' hz' i j
  have hw : |1 - S.C.f (pt (S.ξ b τ) (S.y b τ) (S.z b τ))| ≤ 2 := by
    rw [abs_le] at fl ⊢; constructor <;> linarith
  exact { N := hN, qx := hqx, qy := hqy, qz := hqz, v := S.hv.le,
          A1 := by rw [me]; linarith
          w := hw
          px := e1 1, py := e1 2, pz := e1 3,
          hxx := e2 1 1, hxy := e2 1 2, hxz := e2 1 3, hyy := e2 2 2,
          hyz := e2 2 3, hzz := e2 3 3,
          mxx := h1, mxy := h2, mxz := h3, myy := h4, myz := h5, mzz := h6 }

lemma hP3 : |S.Px b τ| ≤ S.L ∧ |S.Py b τ| ≤ S.L ∧ |S.Pz b τ| ≤ S.L := by
  obtain ⟨-, -, hx⟩ := S.tubeτ hb hτ
  obtain ⟨hy, hz⟩ := S.bootτ hb hτ
  have s1 := (S.good hb).s1
  have := S.hpa; have := S.hγ0
  unfold L; unfold δ0 at hx s1
  rw [abs_le] at hx
  refine ⟨?_, by linarith, by linarith⟩
  rw [abs_le]; constructor <;> linarith

lemma hPx_le : S.Px b τ ≤ -(S.pa / 2) := by
  obtain ⟨-, -, hx⟩ := S.tubeτ hb hτ
  unfold δ0 at hx; rw [abs_le] at hx; linarith

lemma hγL : S.γ0 / 2 ≤ S.γS b τ ∧ S.γS b τ ≤ S.L := by
  obtain ⟨h1, h2⟩ := S.γτ hb hτ
  have := S.hpa; unfold L; exact ⟨h1, by linarith⟩

lemma ξsq (hc : |τ| ≤ 1 / S.Sspd * √b) : S.ξ b τ ^ 2 ≤ b := by
  have h := (S.ξτ hb hτ).2
  have sp := S.Sspd_pos
  have b0 : 0 ≤ b := by linarith [(S.good hb).far.b4]
  have : S.Sspd * |τ| ≤ √b := by
    calc S.Sspd * |τ| ≤ S.Sspd * (1 / S.Sspd * √b) := mul_le_mul_of_nonneg_left hc sp.le
      _ = √b := by field_simp
  have h2 : |S.ξ b τ| ≤ √b := h.trans this
  have := sq_le_sq' (abs_le.mp h2).1 (abs_le.mp h2).2
  rwa [Real.sq_sqrt b0] at this

lemma lapmid (hc : |τ| ≤ 1 / S.Sspd * √b) :
    S.P.cl / (2 * S.P.cm) * exp (-(S.P.lam * (1 + 1 / (2 * S.P.a ^ 2) + S.P.B0))) * S.m b
      ≤ (S.J b τ).hyy + (S.J b τ).hzz := by
  obtain ⟨hy, hz, -⟩ := S.tubeτ hb hτ
  have hy' : |pt (S.ξ b τ) (S.y b τ) (S.z b τ) 2 - b| ≤ 1 / 2 := by simpa using hy
  have hz' : |pt (S.ξ b τ) (S.y b τ) (S.z b τ) 3| ≤ 1 / 2 := by simpa using hz
  have F := (S.good hb).far
  have hx : pt (S.ξ b τ) (S.y b τ) (S.z b τ) 1 ^ 2 ≤ b := by simpa using S.ξsq hb hτ hc
  have := (F.tube hy' hz').lap_mid F.b4 F.big hx
  show _ ≤ pd 2 (pd 2 S.C.f) _ + pd 3 (pd 3 S.C.f) _
  rw [F.lap_eq hy' hz']
  exact this

lemma laptail : -S.tl b τ ≤ (S.J b τ).hyy + (S.J b τ).hzz := by
  obtain ⟨hy, hz, -⟩ := S.tubeτ hb hτ
  have hy' : |pt (S.ξ b τ) (S.y b τ) (S.z b τ) 2 - b| ≤ 1 / 2 := by simpa using hy
  have hz' : |pt (S.ξ b τ) (S.y b τ) (S.z b τ) 3| ≤ 1 / 2 := by simpa using hz
  have F := (S.good hb).far
  have big : 2 * S.P.Cu * S.P.cm / S.P.cl ≤ b - 1 / 2 := by
    have := F.big; have := S.P.hCu; have := S.P.hcl; have := S.P.cm_ge
    have : 0 ≤ 2 * S.P.Cu * S.P.cm / S.P.cl := by positivity
    have e : 4 * S.P.Cu * S.P.cm / S.P.cl = 2 * (2 * S.P.Cu * S.P.cm / S.P.cl) := by ring
    linarith
  have h := (F.tube hy' hz').lap_tail big
  show _ ≤ pd 2 (pd 2 S.C.f) _ + pd 3 (pd 3 S.C.f) _
  rw [F.lap_eq hy' hz']
  refine le_trans (le_of_eq ?_) h
  simp only [tl, Ct, c3, m, mm, pt1]

end along

lemma KcS_nonneg : 0 ≤ S.KcS := by
  unfold KcS δ0; have := S.hpa; have := S.hγ0; have := S.hv; positivity

lemma ξ_cont {b : ℝ} (hb : S.b0 ≤ b) : ContinuousOn (S.ξ b) (Set.Icc (-S.T b) (S.T b)) :=
  fun τ hτ => ((S.ham b (S.good hb).geo τ hτ).1.continuousAt).continuousWithinAt
lemma y_cont {b : ℝ} (hb : S.b0 ≤ b) : ContinuousOn (S.y b) (Set.Icc (-S.T b) (S.T b)) :=
  fun τ hτ => ((S.ham b (S.good hb).geo τ hτ).2.1.continuousAt).continuousWithinAt
lemma z_cont {b : ℝ} (hb : S.b0 ≤ b) : ContinuousOn (S.z b) (Set.Icc (-S.T b) (S.T b)) :=
  fun τ hτ => ((S.ham b (S.good hb).geo τ hτ).2.2.1.continuousAt).continuousWithinAt
lemma Px_cont {b : ℝ} (hb : S.b0 ≤ b) : ContinuousOn (S.Px b) (Set.Icc (-S.T b) (S.T b)) :=
  fun τ hτ => ((S.ham b (S.good hb).geo τ hτ).2.2.2.1.continuousAt).continuousWithinAt
lemma Py_cont {b : ℝ} (hb : S.b0 ≤ b) : ContinuousOn (S.Py b) (Set.Icc (-S.T b) (S.T b)) :=
  fun τ hτ => ((S.ham b (S.good hb).geo τ hτ).2.2.2.2.1.continuousAt).continuousWithinAt
lemma Pz_cont {b : ℝ} (hb : S.b0 ≤ b) : ContinuousOn (S.Pz b) (Set.Icc (-S.T b) (S.T b)) :=
  fun τ hτ => ((S.ham b (S.good hb).geo τ hτ).2.2.2.2.2.continuousAt).continuousWithinAt

lemma pt_cont {b : ℝ} (hb : S.b0 ≤ b) :
    ContinuousOn (fun τ => pt (S.ξ b τ) (S.y b τ) (S.z b τ)) (Set.Icc (-S.T b) (S.T b)) := by
  apply continuousOn_pi.2; intro i
  fin_cases i
  · exact continuousOn_const
  · exact S.ξ_cont hb
  · exact S.y_cont hb
  · exact S.z_cont hb

lemma tl_cont {b : ℝ} (hb : S.b0 ≤ b) : ContinuousOn (S.tl b) (Set.Icc (-S.T b) (S.T b)) := by
  unfold tl
  exact continuousOn_const.mul ((((S.ξ_cont hb).abs).const_smul (S.P.lam * S.c3)).neg.rexp)

lemma tl_int {b : ℝ} (hb : S.b0 ≤ b) :
    ∫ τ in (-S.T b)..(S.T b), S.tl b τ ≤ S.Ct * (2 / (S.P.lam * S.c3 * (S.pa / 2))) * S.m b := by
  unfold tl
  rw [intervalIntegral.integral_const_mul]
  have hk : 0 < S.P.lam * S.c3 := mul_pos S.P.hlam S.c3_pos
  have hk0 : 0 < S.pa / 2 := by have := S.hpa; positivity
  have h := int_tail hk hk0 (TT_pos _ _).le (S.ξ_cont hb)
    (fun τ hτ => (S.ξτ hb (abs_le.mpr ⟨hτ.1, hτ.2⟩)).1)
  have C0 : 0 ≤ S.Ct * S.m b := by unfold Ct m; have := S.P.hCu; have := mm_pos S.P.lam b; positivity
  calc S.Ct * S.m b * ∫ τ in (-S.T b)..(S.T b), exp (-(S.P.lam * S.c3 * |S.ξ b τ|))
      ≤ S.Ct * S.m b * (2 / (S.P.lam * S.c3 * (S.pa / 2))) := mul_le_mul_of_nonneg_left h C0
    _ = _ := by ring

lemma G_cont {b : ℝ} (hb : S.b0 ≤ b) :
    ContinuousOn (fun τ => -Guu (S.J b τ) (S.γS b τ) (S.Px b τ) (S.Py b τ) (S.Pz b τ))
      (Set.Icc (-S.T b) (S.T b)) := by
  have e : (fun τ => -Guu (S.J b τ) (S.γS b τ) (S.Px b τ) (S.Py b τ) (S.Pz b τ)) = fun τ =>
      -((S.J b τ).v * S.γS b τ * S.Px b τ * ((S.J b τ).hyy + (S.J b τ).hzz))
      + remPoly (S.J b τ).v (S.J b τ).w (S.J b τ).px (S.J b τ).py (S.J b τ).pz (S.J b τ).hxx
        (S.J b τ).hxy (S.J b τ).hxz (S.γS b τ) (S.Px b τ) (S.Py b τ) (S.Pz b τ) := by
    funext τ
    obtain ⟨hN, hqx, hqy, hqz, h1, h2, h3, h4, h5, h6⟩ :=
      unit_jet S.C S.hN1 (pt (S.ξ b τ) (S.y b τ) (S.z b τ))
    exact Guu_unit _ hN hqx hqy hqz h1 h2 h3 h4 h5 h6 _ _ _ _
  rw [e]
  have hp := S.pt_cont hb
  have cf : ContinuousOn (fun τ => S.C.f (pt (S.ξ b τ) (S.y b τ) (S.z b τ))) _ :=
    S.C.cf.continuous.comp_continuousOn hp
  have c1 : ∀ i, ContinuousOn (fun τ => pd i S.C.f (pt (S.ξ b τ) (S.y b τ) (S.z b τ)))
      (Set.Icc (-S.T b) (S.T b)) := fun i => (S.C.cpf i).comp_continuousOn hp
  have c2 : ∀ i j, ContinuousOn (fun τ => pd i (pd j S.C.f) (pt (S.ξ b τ) (S.y b τ) (S.z b τ)))
      (Set.Icc (-S.T b) (S.T b)) := fun i j => (S.C.cppf i j).comp_continuousOn hp
  have hx := S.Px_cont hb; have hy := S.Py_cont hb; have hz := S.Pz_cont hb
  have cg : ContinuousOn (S.γS b) (Set.Icc (-S.T b) (S.T b)) := by
    unfold γS; exact continuousOn_const.add ((continuousOn_const.mul (continuousOn_const.sub cf)).mul hx)
  have c11 := c1 1; have c12 := c1 2; have c13 := c1 3
  have d11 := c2 1 1; have d12 := c2 1 2; have d13 := c2 1 3; have d22 := c2 2 2; have d33 := c2 3 3
  simp only [J, Config.jetAt, remPoly]
  fun_prop

/-! ### Normalization `γ² = 1 + |P|²` is conserved by Hamilton's equations -/

lemma pt_split (a b c : ℝ) : pt a b c = a • ev 1 + b • ev 2 + c • ev 3 := by
  ext k; fin_cases k <;> simp [pt, ev]

lemma hasDerivAt_fpt {ξ y z : ℝ → ℝ} {ξ' y' z' τ : ℝ} (hξ : HasDerivAt ξ ξ' τ)
    (hy : HasDerivAt y y' τ) (hz : HasDerivAt z z' τ) :
    HasDerivAt (fun s => S.C.f (pt (ξ s) (y s) (z s)))
      (ξ' * pd 1 S.C.f (pt (ξ τ) (y τ) (z τ)) + y' * pd 2 S.C.f (pt (ξ τ) (y τ) (z τ))
        + z' * pd 3 S.C.f (pt (ξ τ) (y τ) (z τ))) τ := by
  have hc : HasDerivAt (fun s => pt (ξ s) (y s) (z s)) (pt ξ' y' z') τ := by
    apply hasDerivAt_pi.2; intro i
    fin_cases i
    · simpa [pt] using hasDerivAt_const τ (0:ℝ)
    · simpa [pt] using hξ
    · simpa [pt] using hy
    · simpa [pt] using hz
  have hf := ((S.C.cf.differentiable (by norm_num)) (pt (ξ τ) (y τ) (z τ))).hasFDerivAt
  have := hf.comp_hasDerivAt τ hc
  have e : fderiv ℝ S.C.f (pt (ξ τ) (y τ) (z τ)) (pt ξ' y' z') =
      ξ' * pd 1 S.C.f (pt (ξ τ) (y τ) (z τ)) + y' * pd 2 S.C.f (pt (ξ τ) (y τ) (z τ))
        + z' * pd 3 S.C.f (pt (ξ τ) (y τ) (z τ)) := by
    rw [pt_split ξ' y' z']; simp only [map_add, map_smul, smul_eq_mul, pd]
  rw [← e]; exact this

lemma norm_conserved {b : ℝ} (hb : S.b0 ≤ b) (hn : S.γ0 = √(1 + S.pa ^ 2)) {τ : ℝ}
    (hτ : |τ| ≤ S.T b) :
    S.γS b τ ^ 2 = 1 + S.Px b τ ^ 2 + S.Py b τ ^ 2 + S.Pz b τ ^ 2 := by
  set I := Set.Icc (-S.T b) (S.T b)
  let Q : ℝ → ℝ := fun s => S.γS b s ^ 2 - S.Px b s ^ 2 - S.Py b s ^ 2 - S.Pz b s ^ 2
  have hd : ∀ s ∈ I, HasDerivAt Q 0 s := by
    intro s hs
    obtain ⟨h1, h2, h3, h4, h5, h6⟩ := S.ham b (S.good hb).geo s hs
    have hF := S.hasDerivAt_fpt h1 h2 h3
    have hγd : HasDerivAt (S.γS b) _ s :=
      (hasDerivAt_const s _).add ((((hasDerivAt_const s (1:ℝ)).sub hF).const_mul S.C.v).mul h4)
    have hQ := (((hγd.pow 2).sub (h4.pow 2)).sub (h5.pow 2)).sub (h6.pow 2)
    convert hQ using 1
    simp only [γS, Pi.sub_apply]; ring
  have hcont : ContinuousOn Q I := fun s hs => (hd s hs).continuousAt.continuousWithinAt
  have hT := TT_pos S.P.lam b
  have h0 : (0:ℝ) ∈ I := ⟨by unfold T; linarith, by unfold T; linarith⟩
  have hτI : τ ∈ I := ⟨by linarith [(abs_le.mp hτ).1], (abs_le.mp hτ).2⟩
  have key : ∀ x ∈ I, Q x = Q (-S.T b) :=
    constant_of_has_deriv_right_zero hcont
      (fun x hx => (hd x (Set.Ico_subset_Icc_self hx)).hasDerivWithinAt)
  have e1 := key τ hτI
  have e0 := key 0 h0
  have q0 : Q 0 = 1 := by
    simp only [Q, γS, S.Px0, S.Py0, S.Pz0, S.ξ0, S.y0, S.z0, hn]
    have : √(1 + S.pa ^ 2) ^ 2 = 1 + S.pa ^ 2 := Real.sq_sqrt (by positivity)
    nlinarith [this]
  have : Q τ = 1 := by rw [e1, ← e0, q0]
  simp only [Q] at this; linarith

/-- the family of jets along the geodesics, for `b ≥ max b₀ B`. -/
noncomputable def fam (B : ℝ) : JetFamily where
  lam := S.P.lam
  v := S.C.v
  a0 := S.pa / 2
  g0 := S.γ0 / 2
  L := S.L
  c1 := S.P.cl / (2 * S.P.cm) * exp (-(S.P.lam * (1 + 1 / (2 * S.P.a ^ 2) + S.P.B0)))
  c2 := 1 / S.Sspd
  CM := S.Mf
  CP := S.KcS * S.Mf
  CR := 16 * ((4 * S.C.v ^ 2 + S.C.v) * S.Mf * (3 + 4 * S.L + 3 * S.L ^ 2) ^ 4)
  CT := S.Ct * (2 / (S.P.lam * S.c3 * (S.pa / 2)))
  b0 := max S.b0 B
  hlam := S.P.hlam
  hv := S.hv
  ha0 := by have := S.hpa; positivity
  hg0 := by have := S.hγ0; positivity
  hc1 := by have := S.P.hcl; have := S.P.cm_ge; have : 0 < S.P.cm := by linarith
            positivity
  hc2 := by have := S.Sspd_pos; positivity
  hCM := S.Mf_nonneg
  hCP := mul_nonneg S.KcS_nonneg S.Mf_nonneg
  J := S.J
  γ := S.γS
  Px := S.Px
  Py := S.Py
  Pz := S.Pz
  Rm := fun b τ => Rmu (S.J b τ) (S.γS b τ) ![S.Px b τ, S.Py b τ, S.Pz b τ]
  tail := S.tl
  unitN := fun b τ => unit_jet S.C S.hN1 _
  vJ := fun b τ => rfl
  hγ := fun b hb τ hτ => S.hγL (le_of_max_le_left hb) hτ
  hP := fun b hb τ hτ => S.hP3 (le_of_max_le_left hb) hτ
  hPx := fun b hb τ hτ => S.hPx_le (le_of_max_le_left hb) hτ
  hPperp := fun b hb τ hτ => by
    have h := S.bootτ (le_of_max_le_left hb) hτ
    have e : S.KcS * (S.Mf * S.m b) * S.T b = S.KcS * S.Mf * mm S.P.lam b * TT S.P.lam b := by
      unfold m T; ring
    rw [e] at h; exact h
  hjet := fun b hb τ hτ => by
    have U := S.unitjet (le_of_max_le_left hb) hτ
    exact ⟨U.w, U.px, U.py, U.pz, U.hxx, U.hxy, U.hxz⟩
  hlap_mid := fun b hb τ hτ hc => S.lapmid (le_of_max_le_left hb) hτ hc
  hlap := fun b hb τ hτ => S.laptail (le_of_max_le_left hb) hτ
  tail_nonneg := fun b hb τ hτ => by
    unfold tl Ct m; have := S.P.hCu; have := mm_pos S.P.lam b; positivity
  inttail := fun b hb => by
    apply ContinuousOn.intervalIntegrable
    rw [Set.uIcc_of_le (by have := TT_pos S.P.lam b; linarith)]
    exact S.tl_cont (le_of_max_le_left hb)
  tail_int := fun b hb => S.tl_int (le_of_max_le_left hb)
  intG := fun b hb => by
    apply ContinuousOn.intervalIntegrable
    rw [Set.uIcc_of_le (by have := TT_pos S.P.lam b; linarith)]
    exact S.G_cont (le_of_max_le_left hb)
  hR := fun b hb τ hτ => by
    have hb' := le_of_max_le_left hb
    have U := S.unitjet hb' hτ
    obtain ⟨g1, g2⟩ := S.hγL hb' hτ
    obtain ⟨p1, p2, p3⟩ := S.hP3 hb' hτ
    have hg : 0 ≤ S.γS b τ := le_trans (by have := S.hγ0; positivity) g1
    have h := U.Rmu_le (P := ![S.Px b τ, S.Py b τ, S.Pz b τ]) hg g2
      (by intro i; fin_cases i <;> simpa)
    refine h.trans (le_of_eq ?_)
    show _ = _ * S.m b
    simp only [J, Config.jetAt]; ring

/-- **Exponential tails vs. Assumption 1 (unit lapse).** With the far-field profile
`f = F(q)` on `y > R₀` and the geodesics of `Setup` (Hamilton's equations), Assumption 1 cannot
hold on all the segments `|τ| ≤ T(b)`, `b ≥ B`, with the same `ε₀ > 0` and `K_Q`. -/
theorem not_assumption1 {ε₀ KQ B : ℝ} (hε : 0 < ε₀)
    (hQ : ∀ b, B ≤ b →
      (∀ τ, |τ| ≤ S.T b →
        S.T b ^ 2 * Rmu (S.J b τ) (S.γS b τ) ![S.Px b τ, S.Py b τ, S.Pz b τ] ≤ ε₀ ^ 2) →
      S.T b ^ 3 * ∫ τ in (-S.T b)..(S.T b),
        -Guu (S.J b τ) (S.γS b τ) (S.Px b τ) (S.Py b τ) (S.Pz b τ) * g (τ / S.T b) ^ 2 ≤ KQ) :
    False :=
  (S.fam B).not_assQ hε (fun b hb hR => hQ b (le_of_max_le_right hb) hR)


end Setup
end Tail
end WarpF
