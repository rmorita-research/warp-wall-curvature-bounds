import WarpF.F6
import WarpF.TheoremF

/-!
# Theorem F from Lemma 2 alone

Hypotheses: the curvature of each jet is given by Lemma 2 (built into `Jet.R`), the jets
are those of a thin wall (`Jet.Wall`), `H` bounds `e^{-8ζ}(-G(u,u))/ρ` for every boosted
observer (`Jet.BoostG`, i.e. `H ≥ η̃`), integrability, and the two boundary terms.
-/

open Real MeasureTheory

namespace WarpF
namespace Jet
variable (j : Jet)

/-- Observer `u = cosh ζ n + sinh ζ e` in frame components. -/
noncomputable def obs (ζ e1 e2 e3 : ℝ) : Option (Fin 3) → ℝ
  | none => cosh ζ
  | some i => sinh ζ * ![e1, e2, e3] i

/-- `-G(u,u) ≤ H ρ e^{8ζ}` for every boosted observer at this point. -/
def BoostG (H : ℝ) : Prop :=
  ∀ ζ e1 e2 e3 : ℝ, 0 ≤ ζ → e1^2 + e2^2 + e3^2 = 1 →
    -(∑ a, ∑ b, j.G a b * obs ζ e1 e2 e3 a * obs ζ e1 e2 e3 b) ≤ H * j.ρ * exp (8 * ζ)

set_option maxHeartbeats 2000000 in
lemma G_symm (a b : Option (Fin 3)) : j.G a b = j.G b a := by
  have e10 : j.E 1 0 = j.E 0 1 := by simp [E, m, p]
  have e20 : j.E 2 0 = j.E 0 2 := by simp [E, m, p]
  have e21 : j.E 2 1 = j.E 1 2 := by simp [E, m, p]; ring
  have s21 : j.Sab 2 1 = j.Sab 1 2 := by simp [Sab, p]; ring
  rcases a with _ | a <;> rcases b with _ | b
  · rfl
  all_goals (try fin_cases a) <;> (try fin_cases b) <;>
    simp [G, Ric, scal, R, η, B, S, Fintype.sum_option, Fin.sum_univ_three, e10, e20, e21, s21]
    <;> ring

lemma boostG_toPt {H : ℝ} (W : j.Wall) (hB : j.BoostG H) : (j.toPt W).Boost H := by
  intro ζ e1 e2 e3 hζ he
  have h := hB ζ e1 e2 e3 hζ he
  have sym := j.G_symm
  convert h using 2
  swap; · rfl
  simp only [Fintype.sum_option, Fin.sum_univ_three, obs, toPt, Pt.mom, Pt.quad]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons,
    Matrix.tail_cons]
  rw [sym (some 0) none, sym (some 1) none, sym (some 2) none, sym (some 1) (some 0),
    sym (some 2) (some 0), sym (some 2) (some 1)]
  ring

end Jet

variable {α : Type*} [MeasurableSpace α] {μ : Measure α}

/-- **Theorem F** with only Lemma 2 (curvature components) as input:
`η̃ ≥ 1/(c_F K₈ + 4(𝓡/X − d_F)₊ + 4aδ/X)` with `c_F = 18.63`, `d_F = 74.2`. -/
theorem thmF_lemma2 (J : α → Jet) (Wl : ∀ x, (J x).Wall) {H δ : ℝ}
    (hB : ∀ x, (J x).BoostG H) (hN : ∀ x, 0 < (J x).N) (hv : ∀ x, 0 ≤ (J x).v)
    (hH : 0 ≤ H) (hδ : 0 ≤ δ)
    (i1 : Integrable (fun x => (J x).N * (J x).ρ) μ)
    (i2 : Integrable (fun x => (J x).N * ((J x).V ^ 2 * (J x).P2)) μ)
    (i3 : Integrable (fun x => ((J x).toPt (Wl x)).r) μ)
    (i4 : Integrable (fun x => (J x).myy + (J x).mzz) μ)
    (i5 : Integrable (fun x => (J x).dPhi) μ)
    (hsx : ∫ x, (J x).myy + (J x).mzz ∂μ ≤ δ) (hPhi : ∫ x, (J x).dPhi ∂μ ≤ δ)
    (hX : 0 < ∫ x, (J x).N * ((J x).V ^ 2 * (J x).P2) ∂μ) :
    1 / (18.63 * Pt.K8
        + 4 * max ((∫ x, ((J x).toPt (Wl x)).r ∂μ)
            / (∫ x, (J x).N * ((J x).V ^ 2 * (J x).P2) ∂μ) - 74.2) 0
        + 4 * aF (1153/1000) * δ / (∫ x, (J x).N * ((J x).V ^ 2 * (J x).P2) ∂μ)) ≤ H :=
  thmF (P := fun x => (J x).toPt (Wl x))
    (fun x => (J x).boostG_toPt (Wl x) (hB x))
    (fun x => (J x).fid (Wl x) (hN x).ne')
    (fun x => (J x).f6 (Wl x) (hN x) (hv x))
    hN (fun x => Real.sqrt_nonneg _) (fun x => by simp only [Jet.toPt, Jet.P2]; positivity)
    hH hδ i1 i2 i3 i4 i5 hsx hPhi hX

end WarpF
