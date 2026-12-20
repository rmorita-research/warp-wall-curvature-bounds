import WarpF.Bridge
import WarpF.Main

/-!
# Theorem F directly from the metric

Here nothing about the curvature is assumed: the Einstein tensor and `ρ = |Riem|` are computed
from the metric `ds² = -N² dt² + (dξ + v(1-f) dt)² + dy² + dz²` with genuine derivatives
(`Config.Rframe`), and `Config.lemma2` identifies them with the paper's Lemma 2.
-/

open Real MeasureTheory

namespace WarpF
namespace Config
variable (C : Config)

/-- Ricci, scalar, Einstein tensor and `ρ` of the actual metric, Eulerian frame. -/
noncomputable def Ric (X : P4) (b d : Option (Fin 3)) : ℝ := ∑ a, Jet.η a * C.Rframe X a b a d
noncomputable def scal (X : P4) : ℝ := ∑ b, Jet.η b * C.Ric X b b
noncomputable def G (X : P4) (b d : Option (Fin 3)) : ℝ :=
  C.Ric X b d - (if b = d then Jet.η b else 0) / 2 * C.scal X
noncomputable def ρ (X : P4) : ℝ := Real.sqrt (∑ a, ∑ b, ∑ c, ∑ d, C.Rframe X a b c d ^ 2)

lemma Rframe_fun (X : P4) : C.Rframe X = (C.jetAt X).R := by
  funext a b c d; exact C.lemma2 X a b c d

lemma G_eq (X : P4) (b d : Option (Fin 3)) : C.G X b d = (C.jetAt X).G b d := by
  simp only [G, scal, Ric, Jet.G, Jet.scal, Jet.Ric, Rframe_fun]

lemma ρ_eq (X : P4) : C.ρ X = (C.jetAt X).ρ := by
  simp only [ρ, Jet.ρ, Rframe_fun]

/-- the observer hypothesis for the actual metric at `X`. -/
def BoostM (H : ℝ) (X : P4) : Prop :=
  ∀ ζ e1 e2 e3 : ℝ, 0 ≤ ζ → e1^2 + e2^2 + e3^2 = 1 →
    -(∑ a, ∑ b, C.G X a b * Jet.obs ζ e1 e2 e3 a * Jet.obs ζ e1 e2 e3 b) ≤ H * C.ρ X * exp (8 * ζ)

lemma boostM_jet {H : ℝ} {X : P4} (h : C.BoostM H X) : (C.jetAt X).BoostG H := by
  intro ζ e1 e2 e3 hζ hu
  have := h ζ e1 e2 e3 hζ hu
  simpa only [G_eq, ρ_eq] using this

variable {α : Type*} [MeasurableSpace α] {μ : Measure α}

/-- **Theorem F from the metric.** `ι : α → ℝ⁴` parametrizes the spatial slice that is
integrated over (e.g. `t = 0`). All curvature quantities are those of the actual metric. -/
theorem thmF_metric (ι : α → P4) (Wl : ∀ x, (C.jetAt (ι x)).Wall) {H δ : ℝ}
    (hB : ∀ x, C.BoostM H (ι x)) (hv : 0 ≤ C.v) (hH : 0 ≤ H) (hδ : 0 ≤ δ)
    (i1 : Integrable (fun x => C.N (ι x) * C.ρ (ι x)) μ)
    (i2 : Integrable (fun x => (C.jetAt (ι x)).N * ((C.jetAt (ι x)).V ^ 2 * (C.jetAt (ι x)).P2)) μ)
    (i3 : Integrable (fun x => ((C.jetAt (ι x)).toPt (Wl x)).r) μ)
    (i4 : Integrable (fun x => (C.jetAt (ι x)).myy + (C.jetAt (ι x)).mzz) μ)
    (i5 : Integrable (fun x => (C.jetAt (ι x)).dPhi) μ)
    (hsx : ∫ x, (C.jetAt (ι x)).myy + (C.jetAt (ι x)).mzz ∂μ ≤ δ)
    (hPhi : ∫ x, (C.jetAt (ι x)).dPhi ∂μ ≤ δ)
    (hX : 0 < ∫ x, (C.jetAt (ι x)).N * ((C.jetAt (ι x)).V ^ 2 * (C.jetAt (ι x)).P2) ∂μ) :
    1 / (18.63 * Pt.K8
        + 4 * max ((∫ x, ((C.jetAt (ι x)).toPt (Wl x)).r ∂μ)
            / (∫ x, (C.jetAt (ι x)).N * ((C.jetAt (ι x)).V ^ 2 * (C.jetAt (ι x)).P2) ∂μ) - 74.2) 0
        + 4 * aF (1153/1000) * δ
            / (∫ x, (C.jetAt (ι x)).N * ((C.jetAt (ι x)).V ^ 2 * (C.jetAt (ι x)).P2) ∂μ)) ≤ H := by
  have i1' : Integrable (fun x => (C.jetAt (ι x)).N * (C.jetAt (ι x)).ρ) μ := by
    have h := i1; simp only [ρ_eq] at h; exact h
  exact thmF_lemma2 (fun x => C.jetAt (ι x)) Wl (fun x => C.boostM_jet (hB x))
    (fun x => C.Npos (ι x)) (fun _ => hv) hH hδ i1' i2 i3 i4 i5 hsx hPhi hX

end Config
end WarpF
