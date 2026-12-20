import Mathlib

/-!
# Riemann tensor of the lapse–shift metric at one point (Lemma 2 of the paper)

`ds² = -N² dt² + (dx - v f dt)² + dy² + dz²`, Eulerian orthonormal frame `(n, x, y, z)`.
Indices: `none` = `n`, `some 0,1,2` = `x,y,z`.
The nonzero components are those of Lemma 2 (`eq:riem`), computed independently in SymPy
and Julia; here they are the *definition* of the curvature at a jet.
We build the full tensor `R_{abcd}` with all index symmetries, contract it to the Einstein
tensor, and compute the Frobenius norm `ρ = |Riem|_E` over all 256 frame components.
-/

open Real

namespace WarpF

/-- 2-jet of `f` and `N` at a point. `w = 1 - f`, `p = ∇f`, `h = Hess f`, `q = ∇N`,
`m = Hess N`. -/
structure Jet where
  N : ℝ
  v : ℝ
  w : ℝ
  px : ℝ
  py : ℝ
  pz : ℝ
  hxx : ℝ
  hxy : ℝ
  hxz : ℝ
  hyy : ℝ
  hyz : ℝ
  hzz : ℝ
  qx : ℝ
  qy : ℝ
  qz : ℝ
  mxx : ℝ
  mxy : ℝ
  mxz : ℝ
  myy : ℝ
  myz : ℝ
  mzz : ℝ

namespace Jet
variable (j : Jet)

noncomputable def V : ℝ := j.v / j.N

/-- `∇f` as a function of the spatial index. -/
def p : Fin 3 → ℝ := ![j.px, j.py, j.pz]
def q : Fin 3 → ℝ := ![j.qx, j.qy, j.qz]
def h : Fin 3 → Fin 3 → ℝ := ![![j.hxx, j.hxy, j.hxz], ![j.hxy, j.hyy, j.hyz], ![j.hxz, j.hyz, j.hzz]]
def m : Fin 3 → Fin 3 → ℝ := ![![j.mxx, j.mxy, j.mxz], ![j.mxy, j.myy, j.myz], ![j.mxz, j.myz, j.mzz]]

/-- `|∇_⊥ f|²`. -/
def P2 : ℝ := j.py ^ 2 + j.pz ^ 2

/-- Electric part `E_{ij} = R_{n i n j}` (Lemma 2). -/
noncomputable def E : Fin 3 → Fin 3 → ℝ := fun i k =>
  match i, k with
  | 0, 0 => j.mxx / j.N + j.V^2 * (j.w * j.hxx - j.px^2 + j.P2 / 4) - j.V^2 * j.w * j.px * j.qx / j.N
  | 0, a | a, 0 => j.m 0 a / j.N + j.V^2 / 2 * (j.w * j.h 0 a - 2 * j.px * j.p a - j.w * j.p a * j.qx / j.N)
  | a, b => j.m a b / j.N - 3/4 * j.V^2 * j.p a * j.p b

/-- `R_{n x x a}` for `a = y, z`. -/
noncomputable def Bxxa (a : Fin 3) : ℝ := j.V / 2 * (j.h 0 a + (j.p a * j.qx - 2 * j.px * j.q a) / j.N)
/-- `R_{n a x b}`. -/
noncomputable def Baxb (a b : Fin 3) : ℝ := j.V / 2 * (j.h a b - j.p a * j.q b / j.N)
/-- `R_{n x y z}`. -/
noncomputable def Bxyz : ℝ := -(j.V / (2 * j.N)) * (j.py * j.qz - j.pz * j.qy)

/-- Magnetic part `B_{ijk} = R_{n i j k}`, antisymmetric in `j k`. -/
noncomputable def B : Fin 3 → Fin 3 → Fin 3 → ℝ := fun i k l =>
  match i, k, l with
  | 0, 0, 0 => 0
  | 0, 0, a => j.Bxxa a
  | 0, a, 0 => -j.Bxxa a
  | 0, 1, 2 => j.Bxyz
  | 0, 2, 1 => -j.Bxyz
  | 0, _, _ => 0
  | a, 0, b => if b = 0 then 0 else j.Baxb a b
  | a, b, 0 => -j.Baxb a b
  | _, _, _ => 0

/-- `R_{x a x b} = -¼ V² p_a p_b`. -/
noncomputable def Sab (a b : Fin 3) : ℝ := -(1/4) * j.V^2 * j.p a * j.p b

/-- Spatial part `S_{ijkl} = R_{ijkl}`: only `R_{xaxb}` and its symmetric images. -/
noncomputable def S : Fin 3 → Fin 3 → Fin 3 → Fin 3 → ℝ := fun i k l n =>
  match i, k, l, n with
  | 0, 0, _, _ => 0
  | _, _, 0, 0 => 0
  | 0, a, 0, b => j.Sab a b
  | a, 0, b, 0 => j.Sab a b
  | 0, a, b, 0 => -j.Sab a b
  | a, 0, 0, b => -j.Sab a b
  | _, _, _, _ => 0

/-- Full Riemann tensor in the Eulerian frame. -/
noncomputable def R : Option (Fin 3) → Option (Fin 3) → Option (Fin 3) → Option (Fin 3) → ℝ
  | none, some i, none, some k => j.E i k
  | some i, none, some k, none => j.E i k
  | none, some i, some k, none => -j.E i k
  | some i, none, none, some k => -j.E i k
  | none, some i, some k, some l => j.B i k l
  | some i, none, some k, some l => -j.B i k l
  | some k, some l, none, some i => j.B i k l
  | some k, some l, some i, none => -j.B i k l
  | some i, some k, some l, some n => j.S i k l n
  | _, _, _, _ => 0

/-- frame metric `η = diag(-1,1,1,1)`. -/
def η : Option (Fin 3) → ℝ
  | none => -1
  | some _ => 1

/-- Ricci tensor `Ric_{bd} = η^{ac} R_{abcd}`. -/
noncomputable def Ric (b d : Option (Fin 3)) : ℝ := ∑ a, η a * j.R a b a d
noncomputable def scal : ℝ := ∑ b, η b * j.Ric b b
/-- Einstein tensor in the frame. -/
noncomputable def G (b d : Option (Fin 3)) : ℝ :=
  j.Ric b d - (if b = d then η b else 0) / 2 * j.scal

/-- `ρ = |Riem|_E`, Frobenius norm over all frame components. -/
noncomputable def ρ : ℝ := Real.sqrt (∑ a, ∑ b, ∑ c, ∑ d, j.R a b c d ^ 2)

end Jet
end WarpF
