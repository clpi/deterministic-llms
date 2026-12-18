# Integrated local verification

The current combined gate passed after integrating master
`fee54d6ecd4606dbb36334ac4569af6019cdfc3e` (PR #16): **all 60 evaluator test
scripts passed**, with the source inventory unchanged during the run. The
cold Lean 4.19 gate passed with Incremental, Change, Frontier and ParetoPolicy
in one tree. `CURRENT.json` binds the actual source inventories, runtime
versions and compressed raw gate logs.

The initial 54-script run and subsequently added five frozen-cascade tests
remain recorded in `RECEIPT.json` and the earlier logs. Those are historical
observations from before the latest master integration. The current receipt
supersedes their test-count inventory, without rewriting their evidence.

These local receipts do not claim that remote CI ran. The repository workflow
discovers all current evaluator scripts and separately verifies the complete
HF archive inventory and frozen policy evidence cut.
