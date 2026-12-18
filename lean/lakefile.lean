import Lake
open Lake DSL

package prlm

lean_lib Prlm where
  roots := #[`Prlm.Core, `Prlm.AlgoSearch, `Prlm.Skip, `Prlm.Sparse, `Prlm.Loop, `Prlm.Fix, `Prlm.Struct, `Prlm.Robust, `Prlm.Portfolio, `Prlm.Lazy, `Prlm.Certify, `Prlm.Select, `Prlm.Budget, `Prlm.Incremental, `Prlm.Change, `Prlm.ParetoPolicy, `Prlm.Frontier, `Prlm.Search, `Prlm.FactorPolicy, `Prlm.FactorPlan, `Prlm.ExecutableLearning, `Prlm.Viability]

@[default_target]
lean_exe prlm where
  root := `Main
