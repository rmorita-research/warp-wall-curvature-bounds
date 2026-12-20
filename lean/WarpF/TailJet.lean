import WarpF.TailQ
import WarpF.F6

open Real

namespace WarpF
namespace Tail

/-- explicit remainder of `-G(u,u) + v γ P_x Δ_⊥ f` at unit lapse (19 monomials). -/
noncomputable def remPoly (v w px py pz hxx hxy hxz γ Px Py Pz : ℝ) : ℝ :=
  (1 : ℝ) * (v ^ 2 * Py * Py * px * px) + (1 : ℝ) * (v ^ 2 * Pz * Pz * px * px) + (-1/4 : ℝ) * (v ^ 2 * Py * Py * py * py) + (-1/4 : ℝ) * (v ^ 2 * Pz * Pz * pz * pz) + (1/4 : ℝ) * (v ^ 2 * Py * Py * pz * pz) + (1/4 : ℝ) * (v ^ 2 * Pz * Pz * py * py) + (1/4 : ℝ) * (v ^ 2 * γ * γ * py * py) + (1/4 : ℝ) * (v ^ 2 * γ * γ * pz * pz) + (3/4 : ℝ) * (v ^ 2 * Px * Px * py * py) + (3/4 : ℝ) * (v ^ 2 * Px * Px * pz * pz) + (1 : ℝ) * (v * Py * γ * hxy) + (1 : ℝ) * (v * Pz * γ * hxz) + (-1 : ℝ) * (v ^ 2 * Py * Py * w * hxx) + (-1 : ℝ) * (v ^ 2 * Pz * Pz * w * hxx) + (1 : ℝ) * (v ^ 2 * Py * Px * w * hxy) + (1 : ℝ) * (v ^ 2 * Pz * Px * w * hxz) + (-1 : ℝ) * (v ^ 2 * Py * Pz * py * pz) + (-2 : ℝ) * (v ^ 2 * Px * Py * px * py) + (-2 : ℝ) * (v ^ 2 * Px * Pz * px * pz)

lemma remPoly_bound {v w px py pz hxx hxy hxz γ Px Py Pz A δ L V2 : ℝ}
    (hv1 : |v| ≤ V2) (hv2 : |v ^ 2| ≤ V2) (hγ : |γ| ≤ L) (hPx : |Px| ≤ L) (hPy : |Py| ≤ L)
    (hPz : |Pz| ≤ L) (hPyd : |Py| ≤ δ) (hPzd : |Pz| ≤ δ) (hw : |w| ≤ 2)
    (hpx : |px| ≤ A) (hpy : |py| ≤ A) (hpz : |pz| ≤ A) (hhxx : |hxx| ≤ A) (hhxy : |hxy| ≤ A)
    (hhxz : |hxz| ≤ A) :
    |remPoly v w px py pz hxx hxy hxz γ Px Py Pz|
      ≤ 10 * (V2 * L * L * A * A) + 10 * (V2 * δ * L * A) := by
  have hV : 0 ≤ V2 := (abs_nonneg _).trans hv1
  have hL : 0 ≤ L := (abs_nonneg _).trans hγ
  have hδ : 0 ≤ δ := (abs_nonneg _).trans hPyd
  have hA : 0 ≤ A := (abs_nonneg _).trans hpx
  have b0 : |(1 : ℝ) * (v ^ 2 * Py * Py * px * px)| ≤ (1 : ℝ) * (V2 * L * L * A * A) := by
    have hX : |v ^ 2 * Py * Py * px * px| ≤ V2 * L * L * A * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(1 : ℝ)| * |v ^ 2 * Py * Py * px * px| ≤ |(1 : ℝ)| * (V2 * L * L * A * A) := by gcongr
      _ = (1 : ℝ) * (V2 * L * L * A * A) := by norm_num
  have b1 : |(1 : ℝ) * (v ^ 2 * Pz * Pz * px * px)| ≤ (1 : ℝ) * (V2 * L * L * A * A) := by
    have hX : |v ^ 2 * Pz * Pz * px * px| ≤ V2 * L * L * A * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(1 : ℝ)| * |v ^ 2 * Pz * Pz * px * px| ≤ |(1 : ℝ)| * (V2 * L * L * A * A) := by gcongr
      _ = (1 : ℝ) * (V2 * L * L * A * A) := by norm_num
  have b2 : |(-1/4 : ℝ) * (v ^ 2 * Py * Py * py * py)| ≤ (1/4 : ℝ) * (V2 * L * L * A * A) := by
    have hX : |v ^ 2 * Py * Py * py * py| ≤ V2 * L * L * A * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(-1/4 : ℝ)| * |v ^ 2 * Py * Py * py * py| ≤ |(-1/4 : ℝ)| * (V2 * L * L * A * A) := by gcongr
      _ = (1/4 : ℝ) * (V2 * L * L * A * A) := by norm_num
  have b3 : |(-1/4 : ℝ) * (v ^ 2 * Pz * Pz * pz * pz)| ≤ (1/4 : ℝ) * (V2 * L * L * A * A) := by
    have hX : |v ^ 2 * Pz * Pz * pz * pz| ≤ V2 * L * L * A * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(-1/4 : ℝ)| * |v ^ 2 * Pz * Pz * pz * pz| ≤ |(-1/4 : ℝ)| * (V2 * L * L * A * A) := by gcongr
      _ = (1/4 : ℝ) * (V2 * L * L * A * A) := by norm_num
  have b4 : |(1/4 : ℝ) * (v ^ 2 * Py * Py * pz * pz)| ≤ (1/4 : ℝ) * (V2 * L * L * A * A) := by
    have hX : |v ^ 2 * Py * Py * pz * pz| ≤ V2 * L * L * A * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(1/4 : ℝ)| * |v ^ 2 * Py * Py * pz * pz| ≤ |(1/4 : ℝ)| * (V2 * L * L * A * A) := by gcongr
      _ = (1/4 : ℝ) * (V2 * L * L * A * A) := by norm_num
  have b5 : |(1/4 : ℝ) * (v ^ 2 * Pz * Pz * py * py)| ≤ (1/4 : ℝ) * (V2 * L * L * A * A) := by
    have hX : |v ^ 2 * Pz * Pz * py * py| ≤ V2 * L * L * A * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(1/4 : ℝ)| * |v ^ 2 * Pz * Pz * py * py| ≤ |(1/4 : ℝ)| * (V2 * L * L * A * A) := by gcongr
      _ = (1/4 : ℝ) * (V2 * L * L * A * A) := by norm_num
  have b6 : |(1/4 : ℝ) * (v ^ 2 * γ * γ * py * py)| ≤ (1/4 : ℝ) * (V2 * L * L * A * A) := by
    have hX : |v ^ 2 * γ * γ * py * py| ≤ V2 * L * L * A * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(1/4 : ℝ)| * |v ^ 2 * γ * γ * py * py| ≤ |(1/4 : ℝ)| * (V2 * L * L * A * A) := by gcongr
      _ = (1/4 : ℝ) * (V2 * L * L * A * A) := by norm_num
  have b7 : |(1/4 : ℝ) * (v ^ 2 * γ * γ * pz * pz)| ≤ (1/4 : ℝ) * (V2 * L * L * A * A) := by
    have hX : |v ^ 2 * γ * γ * pz * pz| ≤ V2 * L * L * A * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(1/4 : ℝ)| * |v ^ 2 * γ * γ * pz * pz| ≤ |(1/4 : ℝ)| * (V2 * L * L * A * A) := by gcongr
      _ = (1/4 : ℝ) * (V2 * L * L * A * A) := by norm_num
  have b8 : |(3/4 : ℝ) * (v ^ 2 * Px * Px * py * py)| ≤ (3/4 : ℝ) * (V2 * L * L * A * A) := by
    have hX : |v ^ 2 * Px * Px * py * py| ≤ V2 * L * L * A * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(3/4 : ℝ)| * |v ^ 2 * Px * Px * py * py| ≤ |(3/4 : ℝ)| * (V2 * L * L * A * A) := by gcongr
      _ = (3/4 : ℝ) * (V2 * L * L * A * A) := by norm_num
  have b9 : |(3/4 : ℝ) * (v ^ 2 * Px * Px * pz * pz)| ≤ (3/4 : ℝ) * (V2 * L * L * A * A) := by
    have hX : |v ^ 2 * Px * Px * pz * pz| ≤ V2 * L * L * A * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(3/4 : ℝ)| * |v ^ 2 * Px * Px * pz * pz| ≤ |(3/4 : ℝ)| * (V2 * L * L * A * A) := by gcongr
      _ = (3/4 : ℝ) * (V2 * L * L * A * A) := by norm_num
  have b10 : |(1 : ℝ) * (v * Py * γ * hxy)| ≤ (1 : ℝ) * (V2 * δ * L * A) := by
    have hX : |v * Py * γ * hxy| ≤ V2 * δ * L * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(1 : ℝ)| * |v * Py * γ * hxy| ≤ |(1 : ℝ)| * (V2 * δ * L * A) := by gcongr
      _ = (1 : ℝ) * (V2 * δ * L * A) := by norm_num
  have b11 : |(1 : ℝ) * (v * Pz * γ * hxz)| ≤ (1 : ℝ) * (V2 * δ * L * A) := by
    have hX : |v * Pz * γ * hxz| ≤ V2 * δ * L * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(1 : ℝ)| * |v * Pz * γ * hxz| ≤ |(1 : ℝ)| * (V2 * δ * L * A) := by gcongr
      _ = (1 : ℝ) * (V2 * δ * L * A) := by norm_num
  have b12 : |(-1 : ℝ) * (v ^ 2 * Py * Py * w * hxx)| ≤ (2 : ℝ) * (V2 * δ * L * A) := by
    have hX : |v ^ 2 * Py * Py * w * hxx| ≤ V2 * δ * L * 2 * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(-1 : ℝ)| * |v ^ 2 * Py * Py * w * hxx| ≤ |(-1 : ℝ)| * (V2 * δ * L * 2 * A) := by gcongr
      _ = (2 : ℝ) * (V2 * δ * L * A) := by norm_num; ring
  have b13 : |(-1 : ℝ) * (v ^ 2 * Pz * Pz * w * hxx)| ≤ (2 : ℝ) * (V2 * δ * L * A) := by
    have hX : |v ^ 2 * Pz * Pz * w * hxx| ≤ V2 * δ * L * 2 * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(-1 : ℝ)| * |v ^ 2 * Pz * Pz * w * hxx| ≤ |(-1 : ℝ)| * (V2 * δ * L * 2 * A) := by gcongr
      _ = (2 : ℝ) * (V2 * δ * L * A) := by norm_num; ring
  have b14 : |(1 : ℝ) * (v ^ 2 * Py * Px * w * hxy)| ≤ (2 : ℝ) * (V2 * δ * L * A) := by
    have hX : |v ^ 2 * Py * Px * w * hxy| ≤ V2 * δ * L * 2 * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(1 : ℝ)| * |v ^ 2 * Py * Px * w * hxy| ≤ |(1 : ℝ)| * (V2 * δ * L * 2 * A) := by gcongr
      _ = (2 : ℝ) * (V2 * δ * L * A) := by norm_num; ring
  have b15 : |(1 : ℝ) * (v ^ 2 * Pz * Px * w * hxz)| ≤ (2 : ℝ) * (V2 * δ * L * A) := by
    have hX : |v ^ 2 * Pz * Px * w * hxz| ≤ V2 * δ * L * 2 * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(1 : ℝ)| * |v ^ 2 * Pz * Px * w * hxz| ≤ |(1 : ℝ)| * (V2 * δ * L * 2 * A) := by gcongr
      _ = (2 : ℝ) * (V2 * δ * L * A) := by norm_num; ring
  have b16 : |(-1 : ℝ) * (v ^ 2 * Py * Pz * py * pz)| ≤ (1 : ℝ) * (V2 * L * L * A * A) := by
    have hX : |v ^ 2 * Py * Pz * py * pz| ≤ V2 * L * L * A * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(-1 : ℝ)| * |v ^ 2 * Py * Pz * py * pz| ≤ |(-1 : ℝ)| * (V2 * L * L * A * A) := by gcongr
      _ = (1 : ℝ) * (V2 * L * L * A * A) := by norm_num
  have b17 : |(-2 : ℝ) * (v ^ 2 * Px * Py * px * py)| ≤ (2 : ℝ) * (V2 * L * L * A * A) := by
    have hX : |v ^ 2 * Px * Py * px * py| ≤ V2 * L * L * A * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(-2 : ℝ)| * |v ^ 2 * Px * Py * px * py| ≤ |(-2 : ℝ)| * (V2 * L * L * A * A) := by gcongr
      _ = (2 : ℝ) * (V2 * L * L * A * A) := by norm_num
  have b18 : |(-2 : ℝ) * (v ^ 2 * Px * Pz * px * pz)| ≤ (2 : ℝ) * (V2 * L * L * A * A) := by
    have hX : |v ^ 2 * Px * Pz * px * pz| ≤ V2 * L * L * A * A := by
      simp only [abs_mul]
      gcongr
    rw [abs_mul]
    calc |(-2 : ℝ)| * |v ^ 2 * Px * Pz * px * pz| ≤ |(-2 : ℝ)| * (V2 * L * L * A * A) := by gcongr
      _ = (2 : ℝ) * (V2 * L * L * A * A) := by norm_num
  unfold remPoly
  have tri : |(1 : ℝ) * (v ^ 2 * Py * Py * px * px) + (1 : ℝ) * (v ^ 2 * Pz * Pz * px * px) + (-1/4 : ℝ) * (v ^ 2 * Py * Py * py * py) + (-1/4 : ℝ) * (v ^ 2 * Pz * Pz * pz * pz) + (1/4 : ℝ) * (v ^ 2 * Py * Py * pz * pz) + (1/4 : ℝ) * (v ^ 2 * Pz * Pz * py * py) + (1/4 : ℝ) * (v ^ 2 * γ * γ * py * py) + (1/4 : ℝ) * (v ^ 2 * γ * γ * pz * pz) + (3/4 : ℝ) * (v ^ 2 * Px * Px * py * py) + (3/4 : ℝ) * (v ^ 2 * Px * Px * pz * pz) + (1 : ℝ) * (v * Py * γ * hxy) + (1 : ℝ) * (v * Pz * γ * hxz) + (-1 : ℝ) * (v ^ 2 * Py * Py * w * hxx) + (-1 : ℝ) * (v ^ 2 * Pz * Pz * w * hxx) + (1 : ℝ) * (v ^ 2 * Py * Px * w * hxy) + (1 : ℝ) * (v ^ 2 * Pz * Px * w * hxz) + (-1 : ℝ) * (v ^ 2 * Py * Pz * py * pz) + (-2 : ℝ) * (v ^ 2 * Px * Py * px * py) + (-2 : ℝ) * (v ^ 2 * Px * Pz * px * pz)| ≤ |(1 : ℝ) * (v ^ 2 * Py * Py * px * px)| + |(1 : ℝ) * (v ^ 2 * Pz * Pz * px * px)| + |(-1/4 : ℝ) * (v ^ 2 * Py * Py * py * py)| + |(-1/4 : ℝ) * (v ^ 2 * Pz * Pz * pz * pz)| + |(1/4 : ℝ) * (v ^ 2 * Py * Py * pz * pz)| + |(1/4 : ℝ) * (v ^ 2 * Pz * Pz * py * py)| + |(1/4 : ℝ) * (v ^ 2 * γ * γ * py * py)| + |(1/4 : ℝ) * (v ^ 2 * γ * γ * pz * pz)| + |(3/4 : ℝ) * (v ^ 2 * Px * Px * py * py)| + |(3/4 : ℝ) * (v ^ 2 * Px * Px * pz * pz)| + |(1 : ℝ) * (v * Py * γ * hxy)| + |(1 : ℝ) * (v * Pz * γ * hxz)| + |(-1 : ℝ) * (v ^ 2 * Py * Py * w * hxx)| + |(-1 : ℝ) * (v ^ 2 * Pz * Pz * w * hxx)| + |(1 : ℝ) * (v ^ 2 * Py * Px * w * hxy)| + |(1 : ℝ) * (v ^ 2 * Pz * Px * w * hxz)| + |(-1 : ℝ) * (v ^ 2 * Py * Pz * py * pz)| + |(-2 : ℝ) * (v ^ 2 * Px * Py * px * py)| + |(-2 : ℝ) * (v ^ 2 * Px * Pz * px * pz)| := by
    repeat (first | exact le_rfl | refine (abs_add_le _ _).trans (add_le_add_left ?_ _))
  linarith [b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18]

/-- the 4-velocity `u = γ n + P_x e_x + P_y e_y + P_z e_z` in the Eulerian frame. -/
def uvec (γ Px Py Pz : ℝ) : Option (Fin 3) → ℝ
  | none => γ
  | some 0 => Px
  | some 1 => Py
  | some 2 => Pz

/-- `G(u,u)` from the Einstein tensor of Lemma 2. -/
noncomputable def Guu (j : Jet) (γ Px Py Pz : ℝ) : ℝ :=
  ∑ a, ∑ b, uvec γ Px Py Pz a * uvec γ Px Py Pz b * j.G a b

/-- At unit lapse, `-G(u,u) = -v γ P_x Δ_⊥ f + remPoly` (Lemma 2 contracted). -/
lemma Guu_unit (j : Jet) (hN : j.N = 1) (hqx : j.qx = 0) (hqy : j.qy = 0) (hqz : j.qz = 0)
    (h1 : j.mxx = 0) (h2 : j.mxy = 0) (h3 : j.mxz = 0) (h4 : j.myy = 0) (h5 : j.myz = 0)
    (h6 : j.mzz = 0) (γ Px Py Pz : ℝ) :
    -Guu j γ Px Py Pz = -(j.v * γ * Px * (j.hyy + j.hzz))
      + remPoly j.v j.w j.px j.py j.pz j.hxx j.hxy j.hxz γ Px Py Pz := by
  simp only [Guu, Fintype.sum_option, Fin.sum_univ_three, uvec]
  simp [Jet.G, Jet.Ric, Jet.scal, Jet.R, Jet.η, Jet.E, Jet.S, Jet.Sab, Jet.B, Jet.Baxb, Jet.Bxxa,
    Jet.Bxyz, Jet.V, Jet.P2, Jet.p, Jet.q, Jet.h, Jet.m, Fintype.sum_option, Fin.sum_univ_three,
    hN, hqx, hqy, hqz, h1, h2, h3, h4, h5, h6, remPoly]
  ring

/-- Pointwise lower bound: `-G(u,u) ≥ -v γ P_x Δ_⊥ f - 10 V₂ L (L A² + δ A)`. -/
lemma negGuu_lower (j : Jet) (hN : j.N = 1) (hqx : j.qx = 0) (hqy : j.qy = 0) (hqz : j.qz = 0)
    (h1 : j.mxx = 0) (h2 : j.mxy = 0) (h3 : j.mxz = 0) (h4 : j.myy = 0) (h5 : j.myz = 0)
    (h6 : j.mzz = 0) {γ Px Py Pz A δ L V2 : ℝ}
    (hv1 : |j.v| ≤ V2) (hv2 : |j.v ^ 2| ≤ V2) (hγ : |γ| ≤ L) (hPx : |Px| ≤ L) (hPy : |Py| ≤ L)
    (hPz : |Pz| ≤ L) (hPyd : |Py| ≤ δ) (hPzd : |Pz| ≤ δ) (hw : |j.w| ≤ 2)
    (hpx : |j.px| ≤ A) (hpy : |j.py| ≤ A) (hpz : |j.pz| ≤ A) (hhxx : |j.hxx| ≤ A)
    (hhxy : |j.hxy| ≤ A) (hhxz : |j.hxz| ≤ A) :
    -(j.v * γ * Px * (j.hyy + j.hzz)) - (10 * (V2 * L * L * A * A) + 10 * (V2 * δ * L * A))
      ≤ -Guu j γ Px Py Pz := by
  rw [Guu_unit j hN hqx hqy hqz h1 h2 h3 h4 h5 h6]
  have := remPoly_bound hv1 hv2 hγ hPx hPy hPz hPyd hPzd hw hpx hpy hpz hhxx hhxy hhxz
  have := neg_abs_le (remPoly j.v j.w j.px j.py j.pz j.hxx j.hxy j.hxz γ Px Py Pz)
  linarith

/-- The far-field data of the paper's argument, at unit lapse, with `-G(γ̇,γ̇)` computed from
Lemma 2. Along the segment of parameter `b` (proper time `|τ| ≤ T`), the 2-jet of `f` is
`J b τ` and the 4-velocity is `u = γ n + P` (Eulerian components). Assumed (from the geodesic
bootstrap of the paper): `1 ≤ γ ≤ L`, `|P| ≤ L` componentwise, `P_x ≤ -a₀ < 0`, the transverse
momentum `|P_y|, |P_z| ≤ C_P m T`, the jet `|∇f|, |∂ₓ∂ f| ≤ C_M m`, `|1-f| ≤ 2`; and the sign
structure of `Δ_⊥ f`: `Δ_⊥ f ≥ c₁ m` for `|τ| ≤ c₂ √b`, `Δ_⊥ f ≥ -tail` on the segment with
`∫ tail ≤ C_T m`. -/
structure JetFamily where
  lam : ℝ
  v : ℝ
  a0 : ℝ
  g0 : ℝ
  L : ℝ
  c1 : ℝ
  c2 : ℝ
  CM : ℝ
  CP : ℝ
  CR : ℝ
  CT : ℝ
  b0 : ℝ
  hlam : 0 < lam
  hv : 0 < v
  ha0 : 0 < a0
  hg0 : 0 < g0
  hc1 : 0 < c1
  hc2 : 0 < c2
  hCM : 0 ≤ CM
  hCP : 0 ≤ CP
  J : ℝ → ℝ → Jet
  γ : ℝ → ℝ → ℝ
  Px : ℝ → ℝ → ℝ
  Py : ℝ → ℝ → ℝ
  Pz : ℝ → ℝ → ℝ
  Rm : ℝ → ℝ → ℝ
  tail : ℝ → ℝ → ℝ
  unitN : ∀ b τ, (J b τ).N = 1 ∧ (J b τ).qx = 0 ∧ (J b τ).qy = 0 ∧ (J b τ).qz = 0 ∧
    (J b τ).mxx = 0 ∧ (J b τ).mxy = 0 ∧ (J b τ).mxz = 0 ∧ (J b τ).myy = 0 ∧ (J b τ).myz = 0 ∧
    (J b τ).mzz = 0
  vJ : ∀ b τ, (J b τ).v = v
  hγ : ∀ b, b0 ≤ b → ∀ τ, |τ| ≤ TT lam b → g0 ≤ γ b τ ∧ γ b τ ≤ L
  hP : ∀ b, b0 ≤ b → ∀ τ, |τ| ≤ TT lam b → |Px b τ| ≤ L ∧ |Py b τ| ≤ L ∧ |Pz b τ| ≤ L
  hPx : ∀ b, b0 ≤ b → ∀ τ, |τ| ≤ TT lam b → Px b τ ≤ -a0
  hPperp : ∀ b, b0 ≤ b → ∀ τ, |τ| ≤ TT lam b →
    |Py b τ| ≤ CP * mm lam b * TT lam b ∧ |Pz b τ| ≤ CP * mm lam b * TT lam b
  hjet : ∀ b, b0 ≤ b → ∀ τ, |τ| ≤ TT lam b → |(J b τ).w| ≤ 2 ∧
    |(J b τ).px| ≤ CM * mm lam b ∧ |(J b τ).py| ≤ CM * mm lam b ∧ |(J b τ).pz| ≤ CM * mm lam b ∧
    |(J b τ).hxx| ≤ CM * mm lam b ∧ |(J b τ).hxy| ≤ CM * mm lam b ∧
    |(J b τ).hxz| ≤ CM * mm lam b
  hlap_mid : ∀ b, b0 ≤ b → ∀ τ, |τ| ≤ TT lam b → |τ| ≤ c2 * √b → c1 * mm lam b ≤ (J b τ).hyy + (J b τ).hzz
  hlap : ∀ b, b0 ≤ b → ∀ τ, |τ| ≤ TT lam b → -tail b τ ≤ (J b τ).hyy + (J b τ).hzz
  tail_nonneg : ∀ b, b0 ≤ b → ∀ τ, |τ| ≤ TT lam b → 0 ≤ tail b τ
  inttail : ∀ b, b0 ≤ b → IntervalIntegrable (tail b) MeasureTheory.volume (-TT lam b) (TT lam b)
  tail_int : ∀ b, b0 ≤ b → ∫ τ in (-TT lam b)..(TT lam b), tail b τ ≤ CT * mm lam b
  intG : ∀ b, b0 ≤ b → IntervalIntegrable (fun τ => -Guu (J b τ) (γ b τ) (Px b τ) (Py b τ) (Pz b τ))
    MeasureTheory.volume (-TT lam b) (TT lam b)
  hR : ∀ b, b0 ≤ b → ∀ τ, |τ| ≤ TT lam b → Rm b τ ≤ CR * mm lam b

namespace JetFamily
variable (F : JetFamily)

noncomputable def V2 : ℝ := F.v + F.v ^ 2
noncomputable def CE : ℝ := 10 * F.V2 * F.L * (F.L * F.CM ^ 2 + F.CP * F.CM)

lemma L_ge (hb : F.b0 ≤ b) : 0 ≤ F.L := by
  have := F.hγ b hb 0 (by simp [(TT_pos _ _).le]); have := F.hg0; linarith

/-- `-G(u,u) ≥ v γ (-P_x) Δ_⊥ f - C_E m² (1+T)` on the segment. -/
lemma pointwise (hb : F.b0 ≤ b) (hτ : |τ| ≤ TT F.lam b) :
    F.v * F.γ b τ * (-F.Px b τ) * ((F.J b τ).hyy + (F.J b τ).hzz)
      - F.CE * mm F.lam b ^ 2 * (1 + TT F.lam b)
      ≤ -Guu (F.J b τ) (F.γ b τ) (F.Px b τ) (F.Py b τ) (F.Pz b τ) := by
  obtain ⟨hN, hqx, hqy, hqz, h1, h2, h3, h4, h5, h6⟩ := F.unitN b τ
  obtain ⟨hw, hpx, hpy, hpz, hhxx, hhxy, hhxz⟩ := F.hjet b hb τ hτ
  obtain ⟨hPx, hPy, hPz⟩ := F.hP b hb τ hτ
  obtain ⟨hPyd, hPzd⟩ := F.hPperp b hb τ hτ
  obtain ⟨g1, g2⟩ := F.hγ b hb τ hτ
  have hv := F.hv
  have hγ : |F.γ b τ| ≤ F.L := by have := F.hg0; rw [abs_of_pos (by linarith)]; exact g2
  have hv1 : |(F.J b τ).v| ≤ F.V2 := by
    rw [F.vJ, abs_of_pos hv]; unfold V2; nlinarith
  have hv2 : |(F.J b τ).v ^ 2| ≤ F.V2 := by
    rw [F.vJ, abs_of_pos (by positivity)]; unfold V2; nlinarith
  have low := negGuu_lower (F.J b τ) hN hqx hqy hqz h1 h2 h3 h4 h5 h6 hv1 hv2 hγ hPx hPy hPz
    hPyd hPzd hw hpx hpy hpz hhxx hhxy hhxz
  rw [F.vJ] at low
  set m := mm F.lam b
  set T := TT F.lam b
  have mpos : 0 < m := mm_pos _ _
  have Tpos : 0 < T := TT_pos _ _
  have hL : 0 ≤ F.L := by have := F.hg0; linarith
  have V2pos : 0 ≤ F.V2 := by unfold V2; positivity
  have CM := F.hCM; have CP := F.hCP
  have err : 10 * (F.V2 * F.L * F.L * (F.CM * m) * (F.CM * m))
      + 10 * (F.V2 * (F.CP * m * T) * F.L * (F.CM * m)) ≤ F.CE * m ^ 2 * (1 + T) := by
    unfold CE
    have a1 : 0 ≤ F.V2 * F.L * (F.L * F.CM ^ 2) * m ^ 2 * T := by positivity
    have a2 : 0 ≤ F.V2 * F.L * (F.CP * F.CM) * m ^ 2 := by positivity
    nlinarith
  have : -(F.v * F.γ b τ * F.Px b τ * ((F.J b τ).hyy + (F.J b τ).hzz))
      = F.v * F.γ b τ * (-F.Px b τ) * ((F.J b τ).hyy + (F.J b τ).hzz) := by ring
  linarith

/-- The jet family gives the hypotheses of `Family`. -/
noncomputable def toFamily : Family where
  lam := F.lam
  c1 := F.v * (F.g0 * F.a0) * F.c1
  c2 := F.c2
  CE := F.CE
  CR := F.CR
  CT := F.v * F.L * F.L * F.CT
  b0 := F.b0
  hlam := F.hlam
  hc1 := by have := F.hv; have := F.ha0; have := F.hc1; have := F.hg0; positivity
  hc2 := F.hc2
  hCE := by
    unfold CE V2
    have := F.hv; have := F.hCM; have := F.hCP
    have hL : 0 ≤ F.L := by
      have := F.hγ F.b0 le_rfl 0 (by simp [(TT_pos _ _).le]); have := F.hg0; linarith
    positivity
  ρ := fun b τ => -Guu (F.J b τ) (F.γ b τ) (F.Px b τ) (F.Py b τ) (F.Pz b τ)
  Rm := F.Rm
  tail := fun b τ => F.v * F.L * F.L * F.tail b τ
  intρ := F.intG
  inttail := fun b hb => (F.inttail b hb).const_mul _
  tail_nonneg := fun b hb τ hτ => by
    have := F.hv; have := F.L_ge hb; have := F.tail_nonneg b hb τ hτ
    have : 0 ≤ F.L := by linarith
    positivity
  tail_int := fun b hb => by
    simp only [intervalIntegral.integral_const_mul]
    have := F.tail_int b hb
    have hL := F.L_ge hb
    have : 0 ≤ F.v * F.L * F.L := by have := F.hv; positivity
    nlinarith
  hR := F.hR
  hlo := fun b hb τ hτ => by
    have key := F.pointwise hb hτ
    have hl := F.hlap b hb τ hτ
    have t0 := F.tail_nonneg b hb τ hτ
    obtain ⟨g1, g2⟩ := F.hγ b hb τ hτ
    have px := F.hPx b hb τ hτ
    have pL := (abs_le.mp (F.hP b hb τ hτ).1).1
    have hv := F.hv; have ha := F.ha0; have := F.hg0
    -- `v γ (-P_x) Δ ≥ -v γ (-P_x) tail ≥ -v L L tail`
    have s0 : 0 ≤ F.v * F.γ b τ * (-F.Px b τ) := by
      have : 0 ≤ F.γ b τ := by linarith
      have : 0 ≤ -F.Px b τ := by linarith
      positivity
    have s1 : F.v * F.γ b τ * (-F.Px b τ) ≤ F.v * F.L * F.L := by
      have : F.γ b τ * (-F.Px b τ) ≤ F.L * F.L := by nlinarith
      nlinarith
    have e1 : -(F.v * F.γ b τ * (-F.Px b τ) * F.tail b τ)
        ≤ F.v * F.γ b τ * (-F.Px b τ) * ((F.J b τ).hyy + (F.J b τ).hzz) := by
      nlinarith [mul_le_mul_of_nonneg_left hl s0]
    have e2 : F.v * F.γ b τ * (-F.Px b τ) * F.tail b τ ≤ F.v * F.L * F.L * F.tail b τ :=
      mul_le_mul_of_nonneg_right s1 t0
    show _ ≤ -Guu _ _ _ _ _
    nlinarith
  hmid := fun b hb τ hτT hτ => by
    have key := F.pointwise hb hτT
    have hl := F.hlap_mid b hb τ hτT hτ
    have t0 := F.tail_nonneg b hb τ hτT
    obtain ⟨g1, g2⟩ := F.hγ b hb τ hτT
    have px := F.hPx b hb τ hτT
    have hv := F.hv; have ha := F.ha0; have hc := F.hc1; have hg := F.hg0
    have mpos := mm_pos F.lam b
    have s2 : F.v * (F.g0 * F.a0) ≤ F.v * F.γ b τ * (-F.Px b τ) := by
      have : F.g0 * F.a0 ≤ F.γ b τ * (-F.Px b τ) :=
        mul_le_mul g1 (by linarith) ha.le (by linarith)
      nlinarith
    have c1m : 0 ≤ F.c1 * mm F.lam b := by positivity
    have e1 : F.v * (F.g0 * F.a0) * (F.c1 * mm F.lam b)
        ≤ F.v * F.γ b τ * (-F.Px b τ) * ((F.J b τ).hyy + (F.J b τ).hzz) := by
      have hγ0 : 0 ≤ F.γ b τ := by linarith
      have hp : 0 ≤ -F.Px b τ := by linarith
      have := mul_le_mul s2 hl c1m (mul_nonneg (mul_nonneg hv.le hγ0) hp)
      linarith
    have t1 : 0 ≤ F.v * F.L * F.L * F.tail b τ := by
      have := F.L_ge hb
      positivity
    show _ ≤ -Guu _ _ _ _ _
    nlinarith

/-- **Exponential tails, derived from Lemma 2 at unit lapse.** -/
theorem not_assQ {ε₀ KQ : ℝ} (hε : 0 < ε₀) : ¬ AssQ F.toFamily ε₀ KQ :=
  Family.not_assQ F.toFamily hε

end JetFamily

end Tail
end WarpF
