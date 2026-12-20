import Mathlib

/-!
# Theorem F (warp-wall paper): pointwise part

All quantities are real numbers at one spatial point, in the Eulerian frame.
`Q = V^2 P_⊥^2` (so `N*Q = v^2 P_⊥^2 / N`), `sx = N_yy + N_zz`, `dPhi = ∂ₓΦ`,
`r` = the pointwise density of the remainder `𝓡`.
The curvature identities (eq. Fid of the paper) and the pointwise inequality (F6)
enter as hypotheses; `Boost H` says that every boosted observer satisfies the
defining inequality of `η̃ ≤ H`... more precisely that `H ≥ η̃`-type bound holds:
`-G(u,u) ≤ H ρ e^{8ζ}` for `u = cosh ζ n + sinh ζ e`.
-/

open Real

namespace WarpF

structure Pt where
  N : ℝ
  ρ : ℝ
  Q : ℝ
  sx : ℝ
  dPhi : ℝ
  Exx : ℝ
  Gnn : ℝ
  Gxx : ℝ
  Gyy : ℝ
  Gzz : ℝ
  Gxy : ℝ
  Gxz : ℝ
  Gyz : ℝ
  Gnx : ℝ
  Gny : ℝ
  Gnz : ℝ
  r : ℝ

namespace Pt
variable (p : Pt)

/-- `G(e,e)` for a spatial vector `e`. -/
def quad (e1 e2 e3 : ℝ) : ℝ :=
  p.Gxx*e1^2 + p.Gyy*e2^2 + p.Gzz*e3^2 + 2*p.Gxy*e1*e2 + 2*p.Gxz*e1*e3 + 2*p.Gyz*e2*e3

/-- `G(n,e)`. -/
def mom (e1 e2 e3 : ℝ) : ℝ := p.Gnx*e1 + p.Gny*e2 + p.Gnz*e3

/-- eigenvalue `λ ≥ 0` of the trace-free part of the transverse block `G_⊥`. -/
noncomputable def lam : ℝ := Real.sqrt (((p.Gyy - p.Gzz)/2)^2 + p.Gyz^2)

/-- Every boosted observer `u = cosh ζ n + sinh ζ e` obeys `-G(u,u) ≤ H ρ e^{8ζ}`
(this is what `H = η̃` means at this point). -/
def Boost (H : ℝ) : Prop :=
  ∀ ζ e1 e2 e3 : ℝ, 0 ≤ ζ → e1^2 + e2^2 + e3^2 = 1 →
    -(cosh ζ ^ 2 * p.Gnn + 2 * cosh ζ * sinh ζ * p.mom e1 e2 e3 + sinh ζ ^ 2 * p.quad e1 e2 e3)
      ≤ H * p.ρ * exp (8 * ζ)

/-- Pointwise identities (eq. Fid), taken from the curvature lemma. -/
structure Fid : Prop where
  nn : p.Gnn = -p.Q / 4
  xx : p.N * p.Gxx = p.sx - 3/4 * (p.N * p.Q)
  perp : p.N * (p.Gyy + p.Gzz) / 2 = p.dPhi + p.sx / 2
  exx : p.N * p.Exx = p.dPhi + (p.N * p.Q) / 4

/-- The pointwise inequality (F6) (new form with constants `2√2` and `√2 + 1/2`). -/
def F6 : Prop :=
  p.N * p.ρ ≤ 2 * (p.N * |p.Exx|) + 2 * Real.sqrt 2 * (p.N * (|p.Gxy| + |p.Gxz| + p.lam))
    + Real.sqrt 2 * |p.sx| + (Real.sqrt 2 + 1/2) * (p.N * p.Q)
    + 2 * Real.sqrt 2 * (p.N * (|p.Gnx| + |p.Gny| + |p.Gnz|)) + p.r

/-- `K₈ = 1 / max_ζ (sinh² ζ e^{-8ζ})`, attained at `tanh ζ = 1/4`. -/
noncomputable def K8 : ℝ := 9375 / 81

/-! ### Boost parametrised by `b = e^{2ζ}` -/

lemma boost_b {H : ℝ} (hB : p.Boost H) {b : ℝ} (hb1 : 1 ≤ b) (e1 e2 e3 : ℝ)
    (he : e1^2 + e2^2 + e3^2 = 1) :
    -((b + 2 + b⁻¹) / 4 * p.Gnn + (b - b⁻¹) / 2 * p.mom e1 e2 e3
        + (b - 2 + b⁻¹) / 4 * p.quad e1 e2 e3) ≤ H * p.ρ * b ^ 4 := by
  have hb : 0 < b := by linarith
  set ζ := Real.log b / 2 with hζ
  have hζ0 : 0 ≤ ζ := by simp only [hζ]; have := Real.log_nonneg hb1; linarith
  have ha : exp ζ ^ 2 = b := by
    rw [← Real.exp_nat_mul]; simp only [hζ]; push_cast
    rw [show (2:ℝ) * (Real.log b / 2) = Real.log b by ring, Real.exp_log hb]
  have hpos : 0 < exp ζ := exp_pos ζ
  have h8 : exp (8 * ζ) = b ^ 4 := by
    rw [show (8:ℝ) * ζ = ((8:ℕ):ℝ) * ζ by norm_num, Real.exp_nat_mul, ← ha]; ring
  have hc : cosh ζ ^ 2 = (b + 2 + b⁻¹) / 4 := by
    rw [cosh_eq, exp_neg, ← ha]; field_simp; ring
  have hs : sinh ζ ^ 2 = (b - 2 + b⁻¹) / 4 := by
    rw [sinh_eq, exp_neg, ← ha]; field_simp; ring
  have hcs : 2 * cosh ζ * sinh ζ = (b - b⁻¹) / 2 := by
    rw [cosh_eq, sinh_eq, exp_neg, ← ha]; field_simp; ring
  have := hB ζ e1 e2 e3 hζ0 he
  rw [hc, hs, hcs, h8] at this
  exact this

lemma mom_neg (e1 e2 e3 : ℝ) : p.mom (-e1) (-e2) (-e3) = -p.mom e1 e2 e3 := by
  unfold mom; ring
lemma quad_neg (e1 e2 e3 : ℝ) : p.quad (-e1) (-e2) (-e3) = p.quad e1 e2 e3 := by
  unfold quad; ring

/-- Symmetrised boost bound: both signs of `e`. -/
lemma boost_sym {H : ℝ} (hB : p.Boost H) {b : ℝ} (hb : 1 ≤ b) (e1 e2 e3 : ℝ)
    (he : e1^2 + e2^2 + e3^2 = 1) :
    (b - b⁻¹) / 2 * |p.mom e1 e2 e3| ≤
      H * p.ρ * b ^ 4 + (b + 2 + b⁻¹) / 4 * p.Gnn + (b - 2 + b⁻¹) / 4 * p.quad e1 e2 e3 ∧
    -((b - 2 + b⁻¹) / 4 * p.quad e1 e2 e3) ≤ H * p.ρ * b ^ 4 + (b + 2 + b⁻¹) / 4 * p.Gnn := by
  have h1 := p.boost_b hB hb e1 e2 e3 he
  have h2 := p.boost_b hB hb (-e1) (-e2) (-e3) (by rw [← he]; ring)
  rw [mom_neg, quad_neg] at h2
  constructor
  · 
    rcases abs_cases (p.mom e1 e2 e3) with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h] <;> nlinarith
  · linarith

/-! ### Consequences used in the proof -/

variable {p}

/-- (F0): the Eulerian observer, `Q ≤ 4Hρ`. -/
lemma F0 {H : ℝ} (hB : p.Boost H) (hF : p.Fid) : p.Q ≤ 4 * H * p.ρ := by
  have := hB 0 1 0 0 le_rfl (by norm_num)
  simp [quad, mom, hF.nn] at this
  linarith

/-- Observer inequality (Fobs) for a unit vector. -/
lemma obs_unit {H : ℝ} (hB : p.Boost H) (hF : p.Fid) (e1 e2 e3 : ℝ)
    (he : e1^2 + e2^2 + e3^2 = 1) :
    -p.quad e1 e2 e3 ≤ K8 * H * p.ρ - 4 * p.Q := by
  have h := (p.boost_sym hB (b := 5/3) (by norm_num) e1 e2 e3 he).2
  rw [hF.nn] at h; unfold K8; norm_num at h ⊢; linarith

/-- (Fobs), homogeneous form for any vector `u`. -/
lemma obs {H : ℝ} (hB : p.Boost H) (hF : p.Fid) (u1 u2 u3 : ℝ) :
    -p.quad u1 u2 u3 ≤ (K8 * H * p.ρ - 4 * p.Q) * (u1^2 + u2^2 + u3^2) := by
  set n2 := u1^2 + u2^2 + u3^2
  rcases (show 0 ≤ n2 by positivity).eq_or_lt with h0 | hpos
  · have h1 : u1 = 0 := by nlinarith [sq_nonneg u1, sq_nonneg u2, sq_nonneg u3]
    have h2 : u2 = 0 := by nlinarith [sq_nonneg u1, sq_nonneg u2, sq_nonneg u3]
    have h3 : u3 = 0 := by nlinarith [sq_nonneg u1, sq_nonneg u2, sq_nonneg u3]
    subst h1 h2 h3; simp [quad, n2]
  · set s := Real.sqrt n2
    have hs : 0 < s := Real.sqrt_pos.mpr hpos
    have hs2 : s ^ 2 = n2 := Real.sq_sqrt hpos.le
    have he : (u1/s)^2 + (u2/s)^2 + (u3/s)^2 = 1 := by
      field_simp; linarith
    have h := obs_unit hB hF _ _ _ he
    have hq : p.quad (u1/s) (u2/s) (u3/s) = p.quad u1 u2 u3 / n2 := by
      unfold quad; rw [← hs2]; field_simp
    rw [hq] at h
    have e : -(p.quad u1 u2 u3 / n2) * n2 = -p.quad u1 u2 u3 := by field_simp
    rw [← e]; exact mul_le_mul_of_nonneg_right h hpos.le

lemma lam_ge (p : Pt) : |p.Gyy - p.Gzz| / 2 ≤ p.lam := by
  unfold lam
  rw [show |p.Gyy - p.Gzz| / 2 = Real.sqrt (((p.Gyy - p.Gzz)/2)^2) by
    rw [Real.sqrt_sq_eq_abs, abs_div]; norm_num]
  exact Real.sqrt_le_sqrt (by nlinarith [sq_nonneg p.Gyz])

/-- (F4): with the eigenvector of the smaller eigenvalue of `G_⊥`. -/
lemma F4 {H : ℝ} (hB : p.Boost H) (hF : p.Fid) :
    p.lam ≤ K8 * H * p.ρ - 4 * p.Q + (p.Gyy + p.Gzz) / 2 := by
  set M := K8 * H * p.ρ - 4 * p.Q
  have hob := obs hB hF
  set a := p.Gyy; set c := p.Gzz; set g := p.Gyz
  have hl2 : p.lam ^ 2 = ((a - c)/2)^2 + g^2 := Real.sq_sqrt (by positivity)
  by_cases hg : g = 0
  · have h1 := hob 0 1 0; have h2 := hob 0 0 1
    simp [quad] at h1 h2
    have : p.lam = |a - c| / 2 := by
      unfold lam; rw [show p.Gyz = g from rfl, hg]
      rw [show ((a - c)/2)^2 + (0:ℝ)^2 = ((a-c)/2)^2 by ring, Real.sqrt_sq_eq_abs, abs_div]
      norm_num
    rw [this]; rcases abs_cases (a - c) with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h] <;> linarith
  · set μ := (a + c)/2 - p.lam
    have h := hob 0 g (μ - a)
    have hq : p.quad 0 g (μ - a) = μ * (g^2 + (μ - a)^2) := by
      unfold quad
      have : (a - μ) * (c - μ) = g ^ 2 := by simp only [μ]; nlinarith [hl2]
      linear_combination (a - μ) * this
    rw [hq] at h
    have hpos : 0 < g^2 + (μ - a)^2 := by positivity
    have : -μ ≤ M := by
      by_contra hc; push Not at hc
      nlinarith
    simp only [μ] at this; linarith

/-- `(G_yy)_+ + (G_zz)_+ ≤ (tr G_⊥)_+ + λ`. (The paper's `½|tr| + λ` is false
pointwise, e.g. `G_yy = G_zz = 1`; it holds only after integration.) -/
lemma pos_parts (p : Pt) :
    max p.Gyy 0 + max p.Gzz 0 ≤ max (p.Gyy + p.Gzz) 0 + p.lam := by
  have := lam_ge p
  rcases abs_cases (p.Gyy - p.Gzz) with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h] at this <;>
  · rcases le_total p.Gyy 0 with h1 | h1 <;> rcases le_total p.Gzz 0 with h2 | h2 <;>
    rcases le_total (p.Gyy + p.Gzz) 0 with h3 | h3 <;>
    simp [*] <;> linarith


/-! ### The master pointwise inequality -/

lemma qx : p.quad 1 0 0 = p.Gxx := by unfold quad; ring
lemma qy : p.quad 0 1 0 = p.Gyy := by unfold quad; ring
lemma qz : p.quad 0 0 1 = p.Gzz := by unfold quad; ring
lemma qxy (σ : ℝ) : p.quad 1 σ 0 = p.Gxx + σ^2 * p.Gyy + 2*σ*p.Gxy := by unfold quad; ring
lemma qxz (σ : ℝ) : p.quad 1 0 σ = p.Gxx + σ^2 * p.Gzz + 2*σ*p.Gxz := by unfold quad; ring

/-- All pointwise steps (F0)–(F6) combined. With `T = K₈ H N ρ`, `W = H N ρ`, `U = N Q`,
`cs = cosh ζ sinh ζ = (b-b⁻¹)/4`, `t = tanh ζ = sinh² ζ / cs`, `b = e^{2ζ}`. -/
theorem master {H b : ℝ} (hB : p.Boost H) (hF : p.Fid) (h6 : p.F6)
    (hN : 0 < p.N) (hρ : 0 ≤ p.ρ) (hH : 0 ≤ H) (hQ : 0 ≤ p.Q) (hb : 1 < b) :
    p.N * p.ρ ≤ (6 + 8*Real.sqrt 2 + 4*Real.sqrt 2*(((b - 2 + b⁻¹) / 4) / ((b - b⁻¹) / 4)))
        * (K8 * H * (p.N * p.ρ))
      + (3*Real.sqrt 2*b^4/((b - b⁻¹) / 4)) * (H * (p.N * p.ρ))
      - (49/2 + 34*Real.sqrt 2 + 67/4*Real.sqrt 2*(((b - 2 + b⁻¹) / 4) / ((b - b⁻¹) / 4)))
        * (p.N * p.Q) + p.r
      + (2 + 5*Real.sqrt 2 + 5/2*Real.sqrt 2*(((b - 2 + b⁻¹) / 4) / ((b - b⁻¹) / 4))) * p.sx
      + (2 + 4*Real.sqrt 2 + 3*Real.sqrt 2*(((b - 2 + b⁻¹) / 4) / ((b - b⁻¹) / 4))) * p.dPhi := by
  set s := Real.sqrt 2 with hsdef
  set cs := (b - b⁻¹) / 4 with hcsdef
  set s2 := (b - 2 + b⁻¹) / 4 with hs2def
  set t := s2 / cs with htdef
  set T := K8 * H * (p.N * p.ρ) with hTdef
  set W := H * (p.N * p.ρ) with hWdef
  set U := p.N * p.Q with hUdef
  have hs : 0 ≤ s := Real.sqrt_nonneg 2
  have hbinv : b⁻¹ < 1 := inv_lt_one_of_one_lt₀ hb
  have hbinv0 : 0 < b⁻¹ := by positivity
  have hcs : 0 < cs := by rw [hcsdef]; linarith
  have hs2 : 0 ≤ s2 := by
    have h1 : b * b⁻¹ = 1 := mul_inv_cancel₀ (by linarith)
    have h2 : 0 ≤ (b - 1) * (1 - b⁻¹) := mul_nonneg (by linarith) (by linarith)
    rw [hs2def]; nlinarith
  have ht : 0 ≤ t := div_nonneg hs2 hcs.le
  have hW : 0 ≤ W := by positivity
  have hU : 0 ≤ U := by positivity
  have hTW : T = 9375/81 * W := by rw [hTdef, hWdef, K8]; ring
  -- (F0)
  have h0 : U ≤ 4 * W := by
    have := mul_le_mul_of_nonneg_left (F0 hB hF) hN.le
    rw [hUdef, hWdef]; linarith
  have hT475 : 19/4 * U ≤ T := by linarith
  -- observers multiplied by N
  have hobN : ∀ u1 u2 u3 : ℝ, -(p.N * p.quad u1 u2 u3) ≤ (T - 4*U) * (u1^2+u2^2+u3^2) := by
    intro u1 u2 u3
    have := mul_le_mul_of_nonneg_left (obs hB hF u1 u2 u3) hN.le
    rw [hTdef, hUdef]; linarith
  have hx := hobN 1 0 0
  have hy := hobN 0 1 0
  have hz := hobN 0 0 1
  have hxy1 := hobN 1 1 0
  have hxy2 := hobN 1 (-1) 0
  have hxz1 := hobN 1 0 1
  have hxz2 := hobN 1 0 (-1)
  rw [qx] at hx; rw [qy] at hy; rw [qz] at hz
  rw [qxy] at hxy1 hxy2; rw [qxz] at hxz1 hxz2
  norm_num at hx hy hz hxy1 hxy2 hxz1 hxz2
  have hxx := hF.xx; have hperp := hF.perp; have hexx := hF.exx
  rw [← hUdef] at hxx hexx
  have hyz : p.N * p.Gyy + p.N * p.Gzz = 2 * p.dPhi + p.sx := by linarith
  -- (a) |sx|
  have ha : |p.sx| ≤ p.sx + 2*T - 19/2*U := by
    rw [abs_le]; constructor <;> linarith
  have hsxp : max p.sx 0 ≤ p.sx + T - 19/4*U := by
    apply max_le <;> linarith
  -- (c) |∂Φ|
  have hc : |p.dPhi| ≤ p.dPhi + p.sx + 3*T - 51/4*U := by
    rw [abs_le]; constructor <;> linarith
  -- (d) N|Exx|
  have hd : p.N * |p.Exx| ≤ p.dPhi + p.sx + 3*T - 25/2*U := by
    have e : p.N * |p.Exx| = |p.dPhi + U/4| := by
      rw [← hexx, abs_mul, abs_of_pos hN]
    rw [e]
    have := abs_add_le p.dPhi (U/4)
    rw [abs_of_nonneg (by positivity : 0 ≤ U/4)] at this
    linarith
  -- (e) N(|Gxy|+|Gxz|)
  have he : p.N * (|p.Gxy| + |p.Gxz|) ≤ 2*T - 35/4*U + 3/2*p.sx + p.dPhi := by
    have e1 : |p.N * p.Gxy| ≤ T - 4*U + (p.N*p.Gxx + p.N*p.Gyy)/2 := by
      rw [abs_le]; constructor <;> linarith
    have e2 : |p.N * p.Gxz| ≤ T - 4*U + (p.N*p.Gxx + p.N*p.Gzz)/2 := by
      rw [abs_le]; constructor <;> linarith
    rw [abs_mul, abs_of_pos hN] at e1 e2
    linarith
  -- (f) Nλ
  have hf : p.N * p.lam ≤ T - 4*U + p.dPhi + p.sx/2 := by
    have := mul_le_mul_of_nonneg_left (F4 hB hF) hN.le
    rw [hTdef, hUdef]; linarith
  -- (g) Σ N (G_ee)_+
  have hg : p.N * (max p.Gxx 0 + max p.Gyy 0 + max p.Gzz 0) ≤
      4*T - 67/4*U + 5/2*p.sx + 3*p.dPhi := by
    have g1 : max (p.N * p.Gxx) 0 ≤ p.sx + T - 19/4*U := by
      apply max_le <;> linarith
    have g2 := mul_le_mul_of_nonneg_left (pos_parts p) hN.le
    rw [mul_add, mul_add, mul_max_of_nonneg _ _ hN.le, mul_max_of_nonneg _ _ hN.le,
      mul_max_of_nonneg _ _ hN.le, mul_zero, mul_add] at g2
    -- (tr G_⊥)₊ ≤ tr G_⊥ + (tr G_⊥)₋ and (tr G_⊥)₋ ≤ 2(K₈Hρ − 4Q) from the y, z observers
    have g3 : max (p.N * p.Gyy + p.N * p.Gzz) 0 ≤ 2 * p.dPhi + p.sx + 2*T - 8*U := by
      apply max_le <;> linarith
    rw [mul_add, mul_add, mul_max_of_nonneg _ _ hN.le, mul_max_of_nonneg _ _ hN.le,
      mul_max_of_nonneg _ _ hN.le, mul_zero]
    linarith
  -- (h) momentum
  have hmom1 : ∀ e1 e2 e3 : ℝ, e1^2+e2^2+e3^2 = 1 →
      (2*cs) * (p.N * |p.mom e1 e2 e3|) ≤ b^4 * W + s2 * (p.N * p.quad e1 e2 e3) := by
    intro e1 e2 e3 hu
    have h := (p.boost_sym hB (b := b) (by linarith) e1 e2 e3 hu).1
    have hc2 : 0 ≤ (b + 2 + b⁻¹)/4 := by linarith
    rw [hF.nn] at h
    have hneg : (b + 2 + b⁻¹) / 4 * (-p.Q / 4) ≤ 0 := by
      have := mul_nonneg hc2 hQ; linarith
    have := mul_le_mul_of_nonneg_left h hN.le
    have e : (2*cs) * (p.N * |p.mom e1 e2 e3|) = p.N * ((b - b⁻¹) / 2 * |p.mom e1 e2 e3|) := by
      rw [hcsdef]; ring
    rw [e, hWdef, hs2def]
    have := mul_le_mul_of_nonneg_left hneg hN.le
    linarith
  have hmx := hmom1 1 0 0 (by norm_num)
  have hmy := hmom1 0 1 0 (by norm_num)
  have hmz := hmom1 0 0 1 (by norm_num)
  rw [qx] at hmx; rw [qy] at hmy; rw [qz] at hmz
  simp only [mom] at hmx hmy hmz
  norm_num at hmx hmy hmz
  have hqx : p.N * p.Gxx ≤ p.N * max p.Gxx 0 := mul_le_mul_of_nonneg_left (le_max_left _ _) hN.le
  have hqy : p.N * p.Gyy ≤ p.N * max p.Gyy 0 := mul_le_mul_of_nonneg_left (le_max_left _ _) hN.le
  have hqz : p.N * p.Gzz ≤ p.N * max p.Gzz 0 := mul_le_mul_of_nonneg_left (le_max_left _ _) hN.le
  have hmsum : (2*cs) * (p.N * (|p.Gnx| + |p.Gny| + |p.Gnz|)) ≤
      3 * b^4 * W + s2 * (4*T - 67/4*U + 5/2*p.sx + 3*p.dPhi) := by
    have k0 := mul_le_mul_of_nonneg_left hg hs2
    have k1 := mul_le_mul_of_nonneg_left hqx hs2
    have k2 := mul_le_mul_of_nonneg_left hqy hs2
    have k3 := mul_le_mul_of_nonneg_left hqz hs2
    linarith
  have hm2 : 2*s*(p.N * (|p.Gnx| + |p.Gny| + |p.Gnz|)) ≤
      (3*s*b^4/cs) * W + 4*s*t*T - 67/4*s*t*U + 5/2*s*t*p.sx + 3*s*t*p.dPhi := by
    have := mul_le_mul_of_nonneg_left hmsum (div_nonneg hs hcs.le)
    have e : s / cs * (2 * cs * (p.N * (|p.Gnx| + |p.Gny| + |p.Gnz|)))
        = 2*s*(p.N * (|p.Gnx| + |p.Gny| + |p.Gnz|)) := by field_simp
    rw [e] at this
    refine this.trans (le_of_eq ?_)
    rw [htdef]; field_simp; ring
  -- (F6) and combination
  have h6' := h6
  unfold F6 at h6'
  rw [← hsdef, ← hUdef] at h6'
  have q1 := mul_le_mul_of_nonneg_left he (by positivity : (0:ℝ) ≤ 2*s)
  have q2 := mul_le_mul_of_nonneg_left hf (by positivity : (0:ℝ) ≤ 2*s)
  have q3 := mul_le_mul_of_nonneg_left ha hs
  have hlin : p.N * (|p.Gxy| + |p.Gxz| + p.lam) = p.N * (|p.Gxy| + |p.Gxz|) + p.N * p.lam := by ring
  rw [hlin] at h6'
  linarith

end Pt
end WarpF
