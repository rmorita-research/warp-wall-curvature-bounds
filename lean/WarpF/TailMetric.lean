import WarpF.TailJet
import WarpF.WallBridge

/-!
# Exponential tails: the unit-lapse jets come from the metric

For a configuration `C` (the metric `ds² = -N² dt² + (dξ + v(1-f)dt)² + dy² + dz²`) with
`N ≡ 1`, the 2-jets `C.jetAt X` have unit lapse and vanishing lapse derivatives, and by
`Config.lemma2` their curvature `Jet.R` is the Eulerian-frame Riemann tensor of the metric
computed from Fréchet derivatives. So a `JetFamily` may take `J b τ := C.jetAt (X b τ)` along
the segments `X b τ`, and `-Guu` is then `-G(u,u)` of the metric itself.
-/

open Real Filter Topology

namespace WarpF
namespace Tail

lemma unit_jet (C : Config) (hN1 : ∀ X, C.N X = 1) (X : P4) :
    (C.jetAt X).N = 1 ∧ (C.jetAt X).qx = 0 ∧ (C.jetAt X).qy = 0 ∧ (C.jetAt X).qz = 0 ∧
    (C.jetAt X).mxx = 0 ∧ (C.jetAt X).mxy = 0 ∧ (C.jetAt X).mxz = 0 ∧ (C.jetAt X).myy = 0 ∧
    (C.jetAt X).myz = 0 ∧ (C.jetAt X).mzz = 0 := by
  have hc : C.N =ᶠ[𝓝 X] fun _ => (1 : ℝ) := Eventually.of_forall hN1
  simp only [Config.jetAt, hN1, pd_of_eventuallyEq_const hc, pdpd_of_eventuallyEq_const hc,
    and_self]

lemma jet_v (C : Config) (X : P4) : (C.jetAt X).v = C.v := rfl

/-- the curvature of the jets is that of the metric (restating `Config.lemma2`). -/
lemma jet_R (C : Config) (X : P4) (a b c d : Option (Fin 3)) :
    (C.jetAt X).R a b c d = C.Rframe X a b c d := (C.lemma2 X a b c d).symm

end Tail
end WarpF
