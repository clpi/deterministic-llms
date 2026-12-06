# Paired rescue/regression escalation

This extension estimates when a stronger answer is likely to repair an accepted
cheap answer and when it might damage one. Its decision score is fitted rescue
probability minus fitted regression probability. These are logistic ranking
estimates; no probability calibration guarantee or algorithmic priority is
claimed. The immutable family is declared by
`PAIRED_ESCALATION_CONTRACT.json`, SHA256
`c59f61c6ac5a2c52944da598a9b83ec67c09e00da0955bec5996c52029fcd3d7`,
before any successful Nemotron generation.

## Scope and controls

The family contains three fixed cheap consensus policies, `b1024-v3-s1`,
`b2048-v3-s1`, and `b4096-v3-s1`, crossed with seven gain thresholds
`[-1,0,.01,.025,.05,.10,1]`. Every policy is reported. The cheap stage's
abstention always escalates; an accepted answer escalates only when the score
is strictly above the threshold. A missing or failed strong answer retains an
accepted cheap answer and keeps all cost already charged. Strong-only and all
three cheap-only policies are explicit controls.

Each head is L2 logistic regression with penalty10 on every coefficient,
including the intercept. It starts at zero, performs600 full-batch gradient
steps, and uses the frozen step `1/(.25*n*d+10)`. This is a reproducible finite
fit, not a claim that600 steps exactly solve an optimization problem. With no
eligible training examples, both zero heads give gain zero. Constant targets
remain finite because regularization is retained.

Features use only the completed cheap decision: valid observations, support,
margin, agreement share, generated tokens, and the public subject. Scaling and
the subject vocabulary are fixed by the contract. Subject columns are sorted
from DEV; an unknown subject in the generic runtime maps to all-zero subject
columns. The primary paired analysis requires the declared seven-subject
population. No strong answer, its realized length, or a correctness label is a
runtime feature.

There is a structural limitation in this deliberately small frozen family:
each accepted `v3/s1` cheap policy stops at exactly three unanimous valid votes.
Consequently valid-observation count, support, margin, and agreement share are
constant within its accepted training population. Most question-level feature
variation comes from consumed tokens and subject, including token changes caused
by invalid earlier attempts. The paired targets still distinguish repair from
regression, but this gate is not a rich semantic difficulty predictor. The
implementation preserves the preregistered features and does not expand them
after observing results.

## Shared execution and accounting

`paired_escalation.decide(small_actions,strong_action,policy,fit,subject)` is a
lazy runtime adapter. It wraps the small stage in a bounded Action, invokes the
existing `selective_policy.decide` inside that callback, and uses
`hybrid_solver.decide` to reserve the8192-token stronger action before admitting
cheap work. A gate requesting escalation withholds the small answer from the
outer selective stage; the stronger callback is then admitted by the existing
engine. No independent cost accumulator controls admission.

The returned `accounting_decision` preserves the unmodified shared-engine
receipt. `small_decision` preserves the original cheap receipt. If the stronger
stage is invalid, the final answer can retain the accepted cheap answer with
origin `small_retained`; model cost still comes entirely from the shared engine.
Backend exceptions charge the full action bound. Contract overruns propagate
`ContractViolation`, and duplicated nested action IDs are rejected before
executing the duplicated callback. There is no correctness certificate.

Generated tokens are reported separately for the two models and in aggregate.
An equal token count across different models does not establish equal hardware
cost. Prompt/prefill, loading, execution, grading, and historical collection
remain outside this token comparison. The analysis launches no paid jobs.

## Label barriers and out-of-fold selection

Primary analysis reuses `cascade_analysis.validate_primary_sources` and requires
complete pinned Qwen3-1.7B GPU and Nemotron4B greedy8192 populations. Source and
dataset receipts are checked before inference. Validation can compare dataset
labels for integrity; the runtime receives no label interface.

The original even250 form DEV, and the original odd250 form TEST. Both belong
to an already examined benchmark. For each cheap policy, accepted DEV decisions
are assigned two targets: cheap wrong/strong correct and cheap correct/strong
wrong. Five fixed folds use `(original_index//2)%5`; each DEV prediction uses a
fit that excludes its fold. Public subject vocabulary uses all DEV metadata,
without labels from omitted folds. Cheap abstentions bypass the fitted gate.

All21 OOF DEV policies are evaluated against strong-only. Selection answers
three frozen queries: minimize tokens while matching strong-only error and
abstention counts; minimize errors under80% of strong-only tokens without more
abstentions; and the corresponding90% query. Remaining metrics and policy ID
break ties. An infeasible query stores `null`; it never invents a winner.

OOF predictions, selected IDs, all OOF fits, and full-DEV refits are persisted
before TEST grading. Every TEST policy prediction is also persisted before the
TEST label callback executes. TEST results report all21 policies plus paired
repairs and regressions against strong-only. There is no TEST-driven policy
selection. Even with these barriers, this reused population does not establish
fresh benchmark generalization, a future risk guarantee, or state of the art.

## Run and inspect

```sh
PYTHONPATH=/path/to/math-verify-0.8.0-dependencies \
  python harness/paired_escalation.py \
    --small /complete/qwen17 \
    --strong /complete/nemotron-primary \
    --dataset /pinned/math-test.jsonl \
    --provider /retained/provider.json \
    --strong-source FULL_IMMUTABLE_SOURCE_SHA \
    --output /new/paired-analysis

python -m unittest discover -s harness -p test_paired_escalation.py
```

Incomplete smoke artifacts fail the complete primary500 validator. Synthetic
fixtures use the generic `analyze` API and are designated `NONPRIMARY_DIAGNOSTIC`.
They cannot be published as a completed empirical model comparison.

Artifacts include complete baseline/OOF/TEST multipart archives, paired DEV
training examples, fitted heads, frozen selection, judgments, a full metrics
report, dependency hashes, and an ordered event chain. `audit(directory)`
recomputes all18 fits, reexecutes each saved gate through shared accounting,
checks all population/fold barriers, and rebuilds every metric and selection.
It uses retained equivalence keys and correctness judgments; it does not
independently regrade mathematical answers or attest provider billing. Local
event timestamps establish an inspectable process record, not external time
attestation.

Adversarial tests cover strong-output lookahead, exact worst-case reservation,
invalid/failed stronger output, overrun propagation, nested duplicate actions,
empty training populations, strict threshold comparisons, TEST-label
perturbation, OOF exclusions, corrupt fit identities, and rehashed metric
tampering. The companion cascade analysis retains subject-only routes and
strong-only controls, making the incremental question-level gating benefit an
empirical comparison.

## Prior art

Two-model cascades and conditional escalation are established methods.
[Is Escalation Worth It? v2](https://arxiv.org/abs/2605.06350v2), revised
October5,2026, studies the depth and deferral-score tradeoffs. A potentially
direct record, [Signed Rescue Routing](https://arxiv.org/abs/2609.07786), was
identified by search but could not be opened during this pass; no unverified
empirical result from it is used. This implementation is a controlled
replication/generalization of the paired decision principle and its integration
with audited action budgets. It makes no claim to invent rescue-minus-regression
scoring. See `ADAPTIVE_MATH_RESEARCH.md` for model/population distinctions.
