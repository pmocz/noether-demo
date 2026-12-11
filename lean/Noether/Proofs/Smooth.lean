import Noether
import Noether.Generated.Smooth

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: smooth_maximum_principle_u stmt-hash=bc3df283d91c
theorem smooth_maximum_principle_u {n : ℕ} (u : Tensor [n]) (k : ℝ) (hyp0 : k ≥ (0 : ℝ)) (hyp1 : k ≤ (0.5 : ℝ)) :
    ∀ i0, ((((smooth u k) : Tensor [n]) i0) ≤ (Tensor.maximum u)) ∧ ((((smooth u k) : Tensor [n]) i0) ≥ (Tensor.minimum u)) := by
  intro i
  -- Each cell's new value is a convex combination of three old values (the weights
  -- `1 - 2k`, `k`, `k` are non-negative and sum to one), so it lies between their
  -- minimum and maximum.
  have bounds : ∀ j : ℤ, (u.roll j) i ≤ u.maximum ∧ u.minimum ≤ (u.roll j) i := fun j =>
    ⟨le_maximum u _, minimum_le u _⟩
  obtain ⟨hl, gl⟩ := bounds 1
  obtain ⟨hr, gr⟩ := bounds (-1)
  have hc := le_maximum u i
  have gc := minimum_le u i
  simp only [smooth, add_apply, mul_apply, replicate_apply]
  have w : 0 ≤ 1 - 2 * k := by linarith
  constructor
  · nlinarith [mul_nonneg w (sub_nonneg.2 hc), mul_nonneg hyp0 (sub_nonneg.2 hl),
      mul_nonneg hyp0 (sub_nonneg.2 hr)]
  · nlinarith [mul_nonneg w (sub_nonneg.2 gc), mul_nonneg hyp0 (sub_nonneg.2 gl),
      mul_nonneg hyp0 (sub_nonneg.2 gr)]

