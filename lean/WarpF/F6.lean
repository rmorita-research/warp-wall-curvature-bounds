import WarpF.Riemann
import WarpF.Norms
import WarpF.Pointwise

/-!
# The pointwise inequality (F6) and the identities (Fid), from Lemma 2

For a jet of a thin wall (`∇f = α n`, `Hess f = β n nᵀ + α Hess s`, so on the transverse
block `p_⊥ = α ν n̂`, `h_⊥ = β ν² n̂ n̂ᵀ + α H_⊥` with `n̂` a unit vector in the `(y,z)` plane),
we prove that the numbers `toPt j` satisfy `Fid` and `F6`.
-/

open Real

namespace WarpF
namespace Jet
variable (j : Jet)

/-- `∂ₓΦ` for `Φ = v² w f_x / N + N_x` (`∂ₓ w = -f_x`). -/
noncomputable def dPhi : ℝ :=
  j.v^2 * (j.w * j.hxx - j.px^2) / j.N - j.v^2 * j.w * j.px * j.qx / j.N^2 + j.mxx

/-- Wall structure of the transverse block of the jet. -/
structure Wall where
  α : ℝ
  β : ℝ
  ν : ℝ
  c1 : ℝ
  c2 : ℝ
  Hyy : ℝ
  Hyz : ℝ
  Hzz : ℝ
  unit : c1^2 + c2^2 = 1
  py : j.py = α * ν * c1
  pz : j.pz = α * ν * c2
  hyy : j.hyy = β * ν^2 * c1^2 + α * Hyy
  hyz : j.hyz = β * ν^2 * c1 * c2 + α * Hyz
  hzz : j.hzz = β * ν^2 * c2^2 + α * Hzz

variable {j}

/-- `κ_⊥ = ‖TF (Hess s)_⊥‖ + |tr (Hess s)_⊥|/√2`. -/
noncomputable def Wall.κ (W : j.Wall) : ℝ :=
  √(((W.Hyy - W.Hzz)/2)^2 + W.Hyz^2 + W.Hyz^2 + ((W.Hzz - W.Hyy)/2)^2) + |W.Hyy + W.Hzz| / √2

variable (j)

/-- The numbers entering the proof of Theorem F at this point. -/
noncomputable def toPt (W : j.Wall) : Pt where
  N := j.N
  ρ := j.ρ
  Q := j.V^2 * j.P2
  sx := j.myy + j.mzz
  dPhi := j.dPhi
  Exx := j.E 0 0
  Gnn := j.G none none
  Gxx := j.G (some 0) (some 0)
  Gyy := j.G (some 1) (some 1)
  Gzz := j.G (some 2) (some 2)
  Gxy := j.G (some 0) (some 1)
  Gxz := j.G (some 0) (some 2)
  Gyz := j.G (some 1) (some 2)
  Gnx := j.G none (some 0)
  Gny := j.G none (some 1)
  Gnz := j.G none (some 2)
  r := 2 * √2 * j.v * |j.py * j.qz - j.pz * j.qy| / j.N + √2 * j.v * |W.α| * W.κ

/-! ### Einstein tensor by contraction (agrees with eq:einstein of the paper) -/

lemma G_nn : j.G none none = -(1/4) * j.V^2 * j.P2 := by
  simp [G, Ric, scal, R, η, E, S, Sab, B, Fintype.sum_option, Fin.sum_univ_three, P2, p]; ring

lemma G_xx : j.G (some 0) (some 0) = (j.myy + j.mzz) / j.N - 3/4 * j.V^2 * j.P2 := by
  simp [G, Ric, scal, R, η, E, S, Sab, B, Fintype.sum_option, Fin.sum_univ_three, P2, p, m]; ring

lemma G_nx : j.G none (some 0) =
    j.V/2 * (j.hyy + j.hzz - (j.py*j.qy + j.pz*j.qz)/j.N) := by
  simp [G, Ric, scal, R, η, E, S, Sab, B, Baxb, Fintype.sum_option, Fin.sum_univ_three, P2, p, h, q]
  ring

lemma G_ny : j.G none (some 1) = -j.Bxxa 1 := by
  simp [G, Ric, scal, R, η, E, S, Sab, B, Baxb, Fintype.sum_option, Fin.sum_univ_three]
lemma G_nz : j.G none (some 2) = -j.Bxxa 2 := by
  simp [G, Ric, scal, R, η, E, S, Sab, B, Baxb, Fintype.sum_option, Fin.sum_univ_three]

lemma G_xy : j.G (some 0) (some 1) = -j.E 0 1 := by
  simp [G, Ric, scal, R, η, E, S, Sab, B, Fintype.sum_option, Fin.sum_univ_three]
lemma G_xz : j.G (some 0) (some 2) = -j.E 0 2 := by
  simp [G, Ric, scal, R, η, E, S, Sab, B, Fintype.sum_option, Fin.sum_univ_three]

lemma G_yz : j.G (some 1) (some 2) = -j.E 1 2 + j.Sab 1 2 := by
  simp [G, Ric, scal, R, η, E, S, Sab, B, Fintype.sum_option, Fin.sum_univ_three]

lemma G_yy_zz : j.G (some 1) (some 1) - j.G (some 2) (some 2) =
    -(j.E 1 1 - j.E 2 2) + (j.Sab 1 1 - j.Sab 2 2) := by
  simp [G, Ric, scal, R, η, E, S, Sab, B, Fintype.sum_option, Fin.sum_univ_three]; ring

lemma G_yy_add_zz (hN : j.N ≠ 0) : j.N * (j.G (some 1) (some 1) + j.G (some 2) (some 2)) / 2
    = j.dPhi + (j.myy + j.mzz) / 2 := by
  simp [G, Ric, scal, R, η, E, S, Sab, B, Fintype.sum_option, Fin.sum_univ_three, dPhi, V, P2,
    p, m, h, q]
  field_simp; ring

/-! ### (Fid) -/

theorem fid (W : j.Wall) (hN : j.N ≠ 0) : (j.toPt W).Fid where
  nn := by simp only [toPt, G_nn]; ring
  xx := by simp only [toPt, G_xx]; field_simp
  perp := by simp only [toPt]; rw [G_yy_add_zz j hN]
  exx := by
    simp only [toPt, dPhi]
    simp [E, V, P2, p, h, q]
    field_simp; ring


/-! ### Frobenius norm: counting the index symmetries -/

lemma sum_R_sq : (∑ a, ∑ b, ∑ c, ∑ d, j.R a b c d ^ 2) =
    4 * ((j.E 0 0)^2 + (j.E 1 1)^2 + (j.E 2 2)^2 + 2*(j.E 0 1)^2 + 2*(j.E 0 2)^2 + 2*(j.E 1 2)^2)
    + 8 * ((j.Bxxa 1)^2 + (j.Bxxa 2)^2 + j.Bxyz^2
        + (j.Baxb 1 1)^2 + (j.Baxb 1 2)^2 + (j.Baxb 2 1)^2 + (j.Baxb 2 2)^2)
    + 4 * ((j.Sab 1 1)^2 + 2*(j.Sab 1 2)^2 + (j.Sab 2 2)^2) := by
  have e10 : j.E 1 0 = j.E 0 1 := by simp [E, m, p]
  have e20 : j.E 2 0 = j.E 0 2 := by simp [E, m, p]
  have e21 : j.E 2 1 = j.E 1 2 := by simp [E, m, p]; ring
  have s21 : j.Sab 2 1 = j.Sab 1 2 := by simp [Sab, p]; ring
  simp only [Fintype.sum_option, Fin.sum_univ_three, R, B, S, e10, e20, e21, s21]
  simp
  ring

/-! ### Auxiliary bounds -/

lemma sqrt3_le (a b c D : ℝ) (hD : 0 ≤ D) :
    √(a^2 + b^2 + c^2 + D) ≤ |a| + |b| + |c| + √D := by
  have h1 := sqrt_add_sq_le (D + a^2 + b^2) c (by positivity)
  have h2 := sqrt_add_sq_le (D + a^2) b (by positivity)
  have h3 := sqrt_add_sq_le D a hD
  rw [show a^2 + b^2 + c^2 + D = D + a^2 + b^2 + c^2 by ring]
  linarith

lemma sqrt_neg4 (a1 a2 a3 a4 : ℝ) :
    √((-a1)^2 + (-a2)^2 + (-a3)^2 + (-a4)^2) = √(a1^2 + a2^2 + a3^2 + a4^2) := by
  congr 1; ring

lemma s_half : √2 / 2 * √2 = 1 := by
  rw [div_mul_eq_mul_div, Real.mul_self_sqrt (by norm_num)]; norm_num

/-- The transverse block `B_{a x b}` of the magnetic part, for a wall. -/
lemma block_bound (W : j.Wall) (hN : 0 < j.N) (hV : 0 ≤ j.V) :
    √((j.Baxb 1 1)^2 + (j.Baxb 1 2)^2 + (j.Baxb 2 1)^2 + (j.Baxb 2 2)^2) ≤
      |j.G none (some 0)| + j.V / 2 * |W.α| * W.κ
        + j.V / 2 * |j.py * j.qz - j.pz * j.qy| / j.N := by
  obtain ⟨α, β, ν, c1, c2, Hyy, Hyz, Hzz, hu, hpy, hpz, hhyy, hhyz, hhzz⟩ := W
  simp only [Wall.κ]
  set T := Hyy + Hzz
  set qt := -c2 * j.qy + c1 * j.qz
  set g := j.G none (some 0)
  set k2 := j.V / 2 * α
  set k3 := -(j.V / 2 * (α * ν * qt / j.N))
  have hg : g = j.V/2 * (j.hyy + j.hzz - (j.py*j.qy + j.pz*j.qz)/j.N) := G_nx j
  have hNe : j.N ≠ 0 := hN.ne'
  -- decomposition B = g n̂n̂ᵀ + k2 (H - T n̂n̂ᵀ) + k3 n̂t̂ᵀ  (exact modulo c1²+c2²=1)
  have hz : c1^2 + c2^2 - 1 = 0 := by linarith
  have d11 : j.Baxb 1 1 = (g*(c1*c1) + k2*(Hyy - T*(c1*c1))) + k3*(c1*(-c2)) := by
    have key : j.Baxb 1 1 - ((g*(c1*c1) + k2*(Hyy - T*(c1*c1))) + k3*(c1*(-c2)))
        = -(j.V*c1*ν*(j.N*β*c1*ν - α*j.qy)/2) / j.N * (c1^2 + c2^2 - 1) := by
      rw [hg]; simp [Baxb, h, p, q, k2, k3, qt, T, hhyy, hhzz, hpy, hpz]; field_simp; ring
    rw [hz, mul_zero, sub_eq_zero] at key; exact key
  have d12 : j.Baxb 1 2 = (g*(c1*c2) + k2*(Hyz - T*(c1*c2))) + k3*(c1*c1) := by
    have key : j.Baxb 1 2 - ((g*(c1*c2) + k2*(Hyz - T*(c1*c2))) + k3*(c1*c1))
        = -(j.V*c1*ν*(j.N*β*c2*ν - α*j.qz)/2) / j.N * (c1^2 + c2^2 - 1) := by
      rw [hg]; simp [Baxb, h, p, q, k2, k3, qt, T, hhyy, hhzz, hhyz, hpy, hpz]; field_simp; ring
    rw [hz, mul_zero, sub_eq_zero] at key; exact key
  have d21 : j.Baxb 2 1 = (g*(c2*c1) + k2*(Hyz - T*(c2*c1))) + k3*(c2*(-c2)) := by
    have key : j.Baxb 2 1 - ((g*(c2*c1) + k2*(Hyz - T*(c2*c1))) + k3*(c2*(-c2)))
        = -(j.V*c2*ν*(j.N*β*c1*ν - α*j.qy)/2) / j.N * (c1^2 + c2^2 - 1) := by
      rw [hg]; simp [Baxb, h, p, q, k2, k3, qt, T, hhyy, hhzz, hhyz, hpy, hpz]; field_simp; ring
    rw [hz, mul_zero, sub_eq_zero] at key; exact key
  have d22 : j.Baxb 2 2 = (g*(c2*c2) + k2*(Hzz - T*(c2*c2))) + k3*(c2*c1) := by
    have key : j.Baxb 2 2 - ((g*(c2*c2) + k2*(Hzz - T*(c2*c2))) + k3*(c2*c1))
        = -(j.V*c2*ν*(j.N*β*c2*ν - α*j.qz)/2) / j.N * (c1^2 + c2^2 - 1) := by
      rw [hg]; simp [Baxb, h, p, q, k2, k3, qt, T, hhyy, hhzz, hhyz, hpy, hpz]; field_simp; ring
    rw [hz, mul_zero, sub_eq_zero] at key; exact key
  rw [d11, d12, d21, d22]
  have m1 := mink4 (g*(c1*c1) + k2*(Hyy - T*(c1*c1))) (g*(c1*c2) + k2*(Hyz - T*(c1*c2)))
    (g*(c2*c1) + k2*(Hyz - T*(c2*c1))) (g*(c2*c2) + k2*(Hzz - T*(c2*c2)))
    (k3*(c1*(-c2))) (k3*(c1*c1)) (k3*(c2*(-c2))) (k3*(c2*c1))
  have m2 := mink4 (g*(c1*c1)) (g*(c1*c2)) (g*(c2*c1)) (g*(c2*c2))
    (k2*(Hyy - T*(c1*c1))) (k2*(Hyz - T*(c1*c2))) (k2*(Hyz - T*(c2*c1))) (k2*(Hzz - T*(c2*c2)))
  rw [sqrt4_smul, sqrt4_smul] at m2
  rw [sqrt4_smul] at m1
  have u1 : √((c1*c1)^2 + (c1*c2)^2 + (c2*c1)^2 + (c2*c2)^2) = 1 := by
    rw [show (c1*c1)^2 + (c1*c2)^2 + (c2*c1)^2 + (c2*c2)^2 = (c1^2+c2^2)^2 by ring, hu]; simp
  have u3 : √((c1*(-c2))^2 + (c1*c1)^2 + (c2*(-c2))^2 + (c2*c1)^2) = 1 := by
    rw [show (c1*(-c2))^2 + (c1*c1)^2 + (c2*(-c2))^2 + (c2*c1)^2 = (c1^2+c2^2)^2 by ring, hu]
    simp
  -- the H-part: TF(H) + T (I/2 - n̂n̂ᵀ)
  have m3 := mink4 ((Hyy - Hzz)/2) Hyz Hyz ((Hzz - Hyy)/2)
    (T*(1/2 - c1*c1)) (T*(-(c1*c2))) (T*(-(c2*c1))) (T*(1/2 - c2*c2))
  rw [sqrt4_smul] at m3
  have u2 : √((1/2 - c1*c1)^2 + (-(c1*c2))^2 + (-(c2*c1))^2 + (1/2 - c2*c2)^2) = √2 / 2 := by
    rw [show (1/2 - c1*c1)^2 + (-(c1*c2))^2 + (-(c2*c1))^2 + (1/2 - c2*c2)^2
        = (c1^2+c2^2)^2 - (c1^2+c2^2) + 1/2 by ring, hu]
    rw [show (1:ℝ)^2 - 1 + 1/2 = 2 / 4 by norm_num, Real.sqrt_div' _ (by norm_num : (0:ℝ) ≤ 4),
      show (4:ℝ) = 2^2 by norm_num, Real.sqrt_sq (by norm_num)]
  have e2 : (Hyy - T*(c1*c1)) = (Hyy - Hzz)/2 + T*(1/2 - c1*c1) := by simp only [T]; ring
  have e3 : (Hyz - T*(c1*c2)) = Hyz + T*(-(c1*c2)) := by ring
  have e4 : (Hyz - T*(c2*c1)) = Hyz + T*(-(c2*c1)) := by ring
  have e5 : (Hzz - T*(c2*c2)) = (Hzz - Hyy)/2 + T*(1/2 - c2*c2) := by simp only [T]; ring
  rw [← e2, ← e3, ← e4, ← e5, u2] at m3
  rw [u1] at m2; rw [u3] at m1
  have hk2 : |k2| = j.V / 2 * |α| := by
    simp only [k2]; rw [abs_mul, abs_of_nonneg (by positivity : 0 ≤ j.V / 2)]
  have hk3 : |k3| = j.V / 2 * |j.py * j.qz - j.pz * j.qy| / j.N := by
    simp only [k3, qt]; rw [abs_neg, abs_mul, abs_of_nonneg (by positivity : 0 ≤ j.V / 2),
      abs_div, abs_of_pos hN, hpy, hpz]
    rw [show α * ν * (-c2 * j.qy + c1 * j.qz) = α * ν * c1 * j.qz - α * ν * c2 * j.qy by ring]
    ring
  have hs2 : |T| * (√2 / 2) = |Hyy + Hzz| / √2 := by
    have hh : √2 / 2 = 1 / √2 := by
      rw [eq_div_iff (by positivity)]; exact s_half
    rw [hh]; simp only [T]; ring
  have := mul_le_mul_of_nonneg_left m3 (abs_nonneg k2)
  rw [hs2] at this
  rw [hk2] at this m2; rw [hk3] at m1
  linarith


/-! ### Pieces of the electric and spatial parts -/

lemma E_tr (hN : j.N ≠ 0) : j.N * (j.E 1 1 + j.E 2 2) = (j.myy + j.mzz) - 3/4 * (j.N * (j.V^2 * j.P2)) := by
  simp [E, m, p, P2]; field_simp; ring

lemma S_tf (hV : 0 ≤ j.V) :
    √(((j.Sab 1 1 - j.Sab 2 2)/2)^2 + (j.Sab 1 2)^2 + (j.Sab 1 2)^2 + ((j.Sab 2 2 - j.Sab 1 1)/2)^2)
      = √2 / 8 * (j.V^2 * j.P2) := by
  have h2 : (√2)^2 = 2 := Real.sq_sqrt (by norm_num)
  rw [show ((j.Sab 1 1 - j.Sab 2 2)/2)^2 + (j.Sab 1 2)^2 + (j.Sab 1 2)^2 + ((j.Sab 2 2 - j.Sab 1 1)/2)^2
      = (√2 / 8 * (j.V^2 * j.P2))^2 by
        simp [Sab, p, P2]; ring_nf; rw [h2]; ring]
  exact Real.sqrt_sq (by unfold P2; positivity)

lemma S_norm : √((j.Sab 1 1)^2 + 2*(j.Sab 1 2)^2 + (j.Sab 2 2)^2) = j.V^2 * j.P2 / 4 := by
  rw [show (j.Sab 1 1)^2 + 2*(j.Sab 1 2)^2 + (j.Sab 2 2)^2 = (j.V^2 * j.P2 / 4)^2 by
    simp [Sab, p, P2]; ring]
  exact Real.sqrt_sq (by unfold P2; positivity)

lemma E_sym12 : j.E 1 2 = j.E 1 2 := rfl

/-! ### (F6) -/

theorem f6 (W : j.Wall) (hN : 0 < j.N) (hv : 0 ≤ j.v) : (j.toPt W).F6 := by
  have hNe : j.N ≠ 0 := hN.ne'
  have hV : 0 ≤ j.V := div_nonneg hv hN.le
  have hNV : j.N * j.V = j.v := by unfold V; field_simp
  set s := √2 with hs
  have hs0 : 0 ≤ s := Real.sqrt_nonneg 2
  have hs2 : s * s = 2 := Real.mul_self_sqrt (by norm_num)
  have hsq : s ^ 2 = 2 := by rw [sq]; exact hs2
  set eE := (j.E 0 0)^2 + (j.E 1 1)^2 + (j.E 2 2)^2 + 2*(j.E 0 1)^2 + 2*(j.E 0 2)^2 + 2*(j.E 1 2)^2
  set blk := (j.Baxb 1 1)^2 + (j.Baxb 1 2)^2 + (j.Baxb 2 1)^2 + (j.Baxb 2 2)^2
  set eB := (j.Bxxa 1)^2 + (j.Bxxa 2)^2 + j.Bxyz^2 + blk
  set eS := (j.Sab 1 1)^2 + 2*(j.Sab 1 2)^2 + (j.Sab 2 2)^2
  have hE0 : 0 ≤ eE := by positivity
  have hB0 : 0 ≤ eB := by positivity
  have hS0 : 0 ≤ eS := by positivity
  -- ρ = 2 √(|E|² + 2|B|² + |S|²) ≤ 2(|E| + √2 |B| + |S|)
  have hρ : j.ρ ≤ 2 * (√eE + s * √eB + √eS) := by
    have e : j.ρ = 2 * √(eE + 2 * eB + eS) := by
      unfold ρ; rw [sum_R_sq]
      rw [show 4 * ((j.E 0 0)^2 + (j.E 1 1)^2 + (j.E 2 2)^2 + 2*(j.E 0 1)^2 + 2*(j.E 0 2)^2
          + 2*(j.E 1 2)^2) + 8 * ((j.Bxxa 1)^2 + (j.Bxxa 2)^2 + j.Bxyz^2
          + (j.Baxb 1 1)^2 + (j.Baxb 1 2)^2 + (j.Baxb 2 1)^2 + (j.Baxb 2 2)^2)
          + 4 * ((j.Sab 1 1)^2 + 2*(j.Sab 1 2)^2 + (j.Sab 2 2)^2)
          = 2^2 * (eE + 2 * eB + eS) by simp only [eE, eB, blk, eS]; ring]
      rw [Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]
    rw [e]
    have h1 := sqrt_add_le (eE + 2*eB) eS (by positivity) hS0
    have h2 := sqrt_add_le eE (2*eB) hE0 (by positivity)
    rw [Real.sqrt_mul (by norm_num)] at h2
    linarith
  -- electric part
  have hEb : √eE ≤ |j.E 0 0| + s * |j.E 0 1| + s * |j.E 0 2| + s * (j.toPt W).lam
      + s / 8 * (j.V^2 * j.P2) + s / 2 * |j.E 1 1 + j.E 2 2| := by
    set D := (j.E 1 1)^2 + 2*(j.E 1 2)^2 + (j.E 2 2)^2
    have h1 : eE = (j.E 0 0)^2 + (s * j.E 0 1)^2 + (s * j.E 0 2)^2 + D := by
      simp only [eE, D, mul_pow, hsq]; ring
    have h2 := sqrt3_le (j.E 0 0) (s * j.E 0 1) (s * j.E 0 2) D (by positivity)
    rw [← h1, abs_mul, abs_mul, abs_of_nonneg hs0] at h2
    -- D = TF + (s/2 tr)²
    set dE := (j.E 1 1 - j.E 2 2)/2
    have h3 : D = (dE^2 + (j.E 1 2)^2 + (j.E 1 2)^2 + (-dE)^2) + (s/2 * (j.E 1 1 + j.E 2 2))^2 := by
      simp only [D, dE, mul_pow, div_pow, hsq]; ring
    have h4 := sqrt_add_sq_le (dE^2 + (j.E 1 2)^2 + (j.E 1 2)^2 + (-dE)^2) (s/2 * (j.E 1 1 + j.E 2 2))
      (by positivity)
    rw [← h3, abs_mul, abs_of_nonneg (by positivity : 0 ≤ s/2)] at h4
    -- TF(E) = -TF(G) + TF(S)
    set dG := ((j.toPt W).Gyy - (j.toPt W).Gzz)/2
    set dS := (j.Sab 1 1 - j.Sab 2 2)/2
    have hd : dE = -dG + dS := by
      simp only [dE, dG, dS, toPt]; have := G_yy_zz j; linarith
    have hyz : j.E 1 2 = -(j.toPt W).Gyz + j.Sab 1 2 := by
      simp only [toPt]; rw [G_yz]; ring
    have h5 := mink4 (-dG) (-(j.toPt W).Gyz) (-(j.toPt W).Gyz) (-(-dG)) dS (j.Sab 1 2) (j.Sab 1 2) (-dS)
    rw [sqrt_neg4] at h5
    rw [← hd, ← hyz, show -(-dG) + -dS = -dE by rw [hd]; ring] at h5
    have h6 : √(dG^2 + (j.toPt W).Gyz^2 + (j.toPt W).Gyz^2 + (-dG)^2) = s * (j.toPt W).lam := by
      unfold Pt.lam; rw [hs, ← Real.sqrt_mul (by norm_num)]; congr 1; simp only [dG]; ring
    have h7 : √(dS^2 + (j.Sab 1 2)^2 + (j.Sab 1 2)^2 + (-dS)^2) = s / 8 * (j.V^2 * j.P2) := by
      rw [← S_tf j hV]; congr 1; simp only [dS]; ring
    rw [h6, h7] at h5
    linarith
  -- magnetic part
  have hBb : √eB ≤ |j.Bxxa 1| + |j.Bxxa 2| + |j.Bxyz| + √blk := by
    have := sqrt3_le (j.Bxxa 1) (j.Bxxa 2) j.Bxyz blk (by positivity)
    simpa [eB, sq_abs] using this
  have hBxyz : j.N * |j.Bxyz| = j.V / 2 * |j.py * j.qz - j.pz * j.qy| := by
    unfold Bxyz; rw [abs_mul, abs_neg, abs_div, abs_of_nonneg hV, abs_of_pos (by positivity : 0 < 2 * j.N)]
    field_simp
  have hblk := block_bound j W hN hV
  -- spatial part
  have hSb : √eS = j.V^2 * j.P2 / 4 := S_norm j
  -- trace
  have htr : j.N * |j.E 1 1 + j.E 2 2| ≤ |j.myy + j.mzz| + 3/4 * (j.N * (j.V^2 * j.P2)) := by
    rw [← abs_of_pos hN, ← abs_mul, E_tr j hNe, abs_of_pos hN]
    have hU : 0 ≤ j.N * (j.V^2 * j.P2) := by unfold P2; positivity
    have := abs_sub (j.myy + j.mzz) (3/4 * (j.N * (j.V^2 * j.P2)))
    rw [abs_of_nonneg (by positivity : 0 ≤ 3/4 * (j.N * (j.V^2 * j.P2)))] at this
    exact this
  -- assemble
  have hlam : (j.toPt W).lam = √(((j.G (some 1) (some 1) - j.G (some 2) (some 2))/2)^2
      + (j.G (some 1) (some 2))^2) := rfl
  rw [hlam] at hEb
  unfold Pt.F6
  rw [hlam]
  simp only [toPt]
  rw [G_xy, G_xz, G_ny, G_nz, abs_neg, abs_neg, abs_neg, abs_neg]
  have k1 := mul_le_mul_of_nonneg_left hρ hN.le
  have k2 := mul_le_mul_of_nonneg_left hEb hN.le
  have k3 := mul_le_mul_of_nonneg_left hBb hN.le
  have k4 := mul_le_mul_of_nonneg_left hblk hN.le
  have k5 := mul_le_mul_of_nonneg_left k3 (by positivity : (0:ℝ) ≤ 2 * s)
  have k7 := mul_le_mul_of_nonneg_left htr (by positivity : (0:ℝ) ≤ s)
  rw [hSb] at k1
  have hNVk : j.N * (j.V / 2 * |W.α| * W.κ) = j.v / 2 * |W.α| * W.κ := by rw [← hNV]; ring
  have hNVp : j.N * (j.V / 2 * |j.py * j.qz - j.pz * j.qy| / j.N)
      = j.v / j.N / 2 * |j.py * j.qz - j.pz * j.qy| := by
    rw [← hNV]; field_simp
  have hVv : j.V = j.v / j.N := rfl
  rw [mul_add, mul_add, hNVk, hNVp] at k4
  have k6 := mul_le_mul_of_nonneg_left k4 (by positivity : (0:ℝ) ≤ 2 * s)
  rw [hVv] at hBxyz
  rw [← hs]
  have k8 : 2 * s * (j.N * |j.Bxyz|) = 2 * s * (j.v / j.N / 2 * |j.py * j.qz - j.pz * j.qy|) := by
    rw [hBxyz]
  have hr : 2 * s * j.v * |j.py * j.qz - j.pz * j.qy| / j.N
      = 2 * s * (j.v / j.N / 2 * |j.py * j.qz - j.pz * j.qy|) * 2 := by field_simp
  rw [hr]
  have k6' : 2 * s * (j.N * √blk) ≤ 2 * s * (j.N * |j.G none (some 0)| + j.v / 2 * |W.α| * W.κ
      + j.v / j.N / 2 * |j.py * j.qz - j.pz * j.qy|) := k6
  linarith

end Jet
end WarpF
