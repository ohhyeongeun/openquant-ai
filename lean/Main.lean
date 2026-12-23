import OpenQuantVerify

open OpenQuantVerify

def main : IO Unit := do
  -- Executable sanity verification alongside kernel-checked proofs
  let brinsonCase : List AssetAttribution := [
    { wp := 5000, wb := 4000, rp := 1200, rb := 1000 },
    { wp := 3000, wb := 4000, rp := 600,  rb := 500  },
    { wp := 2000, wb := 2000, rp := 400,  rb := 400  }
  ]
  let bm := sumDotWB brinsonCase
  let lhs := sumAllocation bm brinsonCase + sumSelection brinsonCase + sumInteraction brinsonCase
  let rhs := sumDotWP brinsonCase - bm
  let twapOk := twapSliceSum 10000 6 == 10000

  IO.println "=== OpenQuant AI — Lean 4 Formal Verification Report ==="
  IO.println "Kernel-verified theorems (0 sorry, 0 custom axioms):"
  IO.println "  [PROVED] purged_kfold_disjoint       (zero train/test overlap)"
  IO.println "  [PROVED] purged_kfold_before_gap     (strict purge buffer before test fold)"
  IO.println "  [PROVED] purged_kfold_embargo_gap    (strict embargo buffer after test fold)"
  IO.println "  [PROVED] brinson_exact_decomposition (Allocation + Selection + Interaction = Active Return)"
  IO.println "  [PROVED] linear_shap_efficiency      (sum(SHAP_i) = f(x) - E[f(bg)])"
  IO.println "  [PROVED] cvar_ge_var                 (Expected Shortfall >= Value-at-Risk universally)"
  IO.println "  [PROVED] running_peak_ge_both        (running peak monotonicity)"
  IO.println "  [PROVED] drawdown_bounds             (0 <= DD < 1 for positive equity)"
  IO.println "  [PROVED] turnover_nonneg / self_zero (turnover metric properties)"
  IO.println "  [PROVED] twap_exact_conservation     (exact share conservation across N slices)"
  IO.println "  [PROVED] sumSqDev_nonneg             (variance non-negativity)"
  IO.println s!"Executable check: Brinson LHS={lhs} == RHS={rhs} ({lhs == rhs}), TWAP 10000/6 conserved={twapOk}"
  if lhs != rhs || !twapOk then
    throw (IO.userError "Executable verification mismatch!")
