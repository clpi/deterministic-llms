# Live incremental integration: validation receipt

Validation of the bounded reference and its existing selective-policy dependency. The complete production design remains implementation scope. This is not a production performance or formal-refinement receipt.

## Source and environment

- Integration baseline: `clpi/deterministic-llms@6cc08eb44b39116824559bd9d9eb68f36744e8af`.
- Python: `3.12.16 (main, Oct 26 2026, 14:08:45) [Clang 23.1.3 ]`.
- Reconstructed from the pinned baseline after a workspace reset; every command below ran against the restored files.
- No model downloads, inference calls, paid compute, or external effect execution were needed.

| File | SHA-256 |
|---|---|
| `harness/live_incremental.py` | `271eee00f10a06668dff92af4598aa874525d23db4bd599cfea3280b40ca882c` |
| `harness/test_live_incremental.py` | `971c38fcfbd2d3f62eb8c385e4eadfaf91de2a7d8a4d4e4ca55ac4bcfe9f8136` |
| `harness/selective_policy.py` | `5e171cfe77dfe19cb0fd8f12aba6275997eaa081bab79d68e8d8693e40939162` |
| `harness/test_selective_policy.py` | `99cb58ca0e627d8a366850a740cc509c7c9601699417cb260c3a6165439eb769` |
| `tasks/SELECTIVE_POLICY_CONTRACT.json` | `cfdb316d1814ba6e7e2279aa9ef2e61ab3501ed23af230d63c031789b0e6ca26` |

## Results

| Check | Observed result |
|---|---|
| New live incremental suite | 23 tests passed; includes 10,816 finite transition comparisons and independent Boolean-model oracle. |
| Existing selective-policy suite | 16 tests passed; existing policy implementation unchanged. |
| Python compilation | New implementation and test module compiled. |
| Reference guide | Python example executed verbatim; all assertions passed. |
| Acceptance contract | JSON parsed; 31 distinct case IDs; transition count consistent. |

The 10,816 transitions are 64 exhaustive one-atom state pairs, 10,240 exhaustive two-atom single edits, and 512 deterministic three-atom bulk replacements. They are not a proof for all graphs up to the input cap.

## What review changed

- Clarified that support witnesses may differ after cold restoration while facts and policy results agree; added an explicit counterexample test.
- Defined overcommitted budget state after cap reduction rather than claiming an impossible unchanged current-cap invariant.
- Distinguished duplicate delivery of one attempt from a genuinely new execution attempt, which must reserve and pay again.
- Identified the existing pinned family hypergraph proof for later semantic reuse; no new Lean import or Python refinement is claimed.

## Exact commands and retained output

### python harness/test_live_incremental.py -v

Exit code: `0`.

```text
test_alternate_rooted_support_survives_then_expires (__main__.IncrementalTests.test_alternate_rooted_support_survives_then_expires) ... ok
test_bulk_replacement_three_atom_graphs_512 (__main__.IncrementalTests.test_bulk_replacement_three_atom_graphs_512) ... ok
test_checkpoint_preserves_facts_but_may_choose_another_valid_support (__main__.IncrementalTests.test_checkpoint_preserves_facts_but_may_choose_another_valid_support) ... ok
test_checkpoint_resume_after_incremental_alternate_support (__main__.IncrementalTests.test_checkpoint_resume_after_incremental_alternate_support) ... ok
test_checkpoint_reuses_ordinary_input_validation_and_rejects_tamper (__main__.IncrementalTests.test_checkpoint_reuses_ordinary_input_validation_and_rejects_tamper) ... ok
test_exhaustive_one_atom_all_state_pairs_64 (__main__.IncrementalTests.test_exhaustive_one_atom_all_state_pairs_64) ... ok
test_exhaustive_two_atom_single_edits_10240 (__main__.IncrementalTests.test_exhaustive_two_atom_single_edits_10240) ... ok
test_hyperedge_needs_every_premise_and_support_tracks_rules (__main__.IncrementalTests.test_hyperedge_needs_every_premise_and_support_tracks_rules) ... ok
test_identity_is_canonical_and_binds_all_inputs (__main__.IncrementalTests.test_identity_is_canonical_and_binds_all_inputs) ... ok
test_refuses_out_of_fragment_and_malformed_records (__main__.IncrementalTests.test_refuses_out_of_fragment_and_malformed_records) ... ok
test_root_withdrawal_removes_recursive_self_support (__main__.IncrementalTests.test_root_withdrawal_removes_recursive_self_support) ... ok
test_rule_insert_remove_and_same_id_replacement (__main__.IncrementalTests.test_rule_insert_remove_and_same_id_replacement) ... ok
test_scope_revision_and_failed_update_are_atomic (__main__.IncrementalTests.test_scope_revision_and_failed_update_are_atomic) ... ok
test_unaffected_region_and_noop_do_no_rule_work (__main__.IncrementalTests.test_unaffected_region_and_noop_do_no_rule_work) ... ok
test_universe_shrink_and_growth (__main__.IncrementalTests.test_universe_shrink_and_growth) ... ok
test_adapter_does_not_claim_current_observation_provenance (__main__.PolicyTests.test_adapter_does_not_claim_current_observation_provenance) ... ok
test_eligibility_tamper_wrong_action_and_unknown_atom_refused (__main__.PolicyTests.test_eligibility_tamper_wrong_action_and_unknown_atom_refused) ... ok
test_entire_snapshot_binding_is_conservative (__main__.PolicyTests.test_entire_snapshot_binding_is_conservative) ... ok
test_explicit_allow_and_deny_override (__main__.PolicyTests.test_explicit_allow_and_deny_override) ... ok
test_missing_allow_is_unknown_and_refuses_commit (__main__.PolicyTests.test_missing_allow_is_unknown_and_refuses_commit) ... ok
test_new_deny_rule_invalidates_prior_absence (__main__.PolicyTests.test_new_deny_rule_invalidates_prior_absence) ... ok
test_selective_adapter_preserves_decision_and_rejects_abstention (__main__.PolicyTests.test_selective_adapter_preserves_decision_and_rejects_abstention) ... ok
test_stale_policy_even_when_same_policy_id_or_result (__main__.PolicyTests.test_stale_policy_even_when_same_policy_id_or_result) ... ok

----------------------------------------------------------------------
Ran 23 tests in 1.016s

OK
```

### python harness/test_selective_policy.py -v

Exit code: `0`.

```text
test_budget_refuses_before_reading_hidden_future_trace (__main__.SelectiveTests.test_budget_refuses_before_reading_hidden_future_trace) ... ok
test_calibration_selects_frozen_family_with_simultaneous_bound (__main__.SelectiveTests.test_calibration_selects_frozen_family_with_simultaneous_bound) ... ok
test_disjoint_ids_enforced_all_three_ways (__main__.SelectiveTests.test_disjoint_ids_enforced_all_three_ways) ... ok
test_duplicate_evidence_rejected (__main__.SelectiveTests.test_duplicate_evidence_rejected) ... ok
test_exact_binomial_inversion_and_monotonicity (__main__.SelectiveTests.test_exact_binomial_inversion_and_monotonicity) ... ok
test_failure_charged_reserved_cost_and_overrun_rejected (__main__.SelectiveTests.test_failure_charged_reserved_cost_and_overrun_rejected) ... ok
test_family_digest_binds_contract_not_just_names (__main__.SelectiveTests.test_family_digest_binds_contract_not_just_names) ... ok
test_invalid_observations_cost_money_without_votes (__main__.SelectiveTests.test_invalid_observations_cost_money_without_votes) ... ok
test_long_refused_action_is_not_skipped_for_cheaper_future (__main__.SelectiveTests.test_long_refused_action_is_not_skipped_for_cheaper_future) ... ok
test_no_runtime_labels_and_posthoc_judgment_does_not_change_answer (__main__.SelectiveTests.test_no_runtime_labels_and_posthoc_judgment_does_not_change_answer) ... ok
test_observed_agreement_accepts_without_reading_future (__main__.SelectiveTests.test_observed_agreement_accepts_without_reading_future) ... ok
test_population_identity_not_just_count_and_family_complete (__main__.SelectiveTests.test_population_identity_not_just_count_and_family_complete) ... ok
test_predeclared_family_matches_contract (__main__.SelectiveTests.test_predeclared_family_matches_contract) ... ok
test_replay_cannot_read_poisoned_gold_fields (__main__.SelectiveTests.test_replay_cannot_read_poisoned_gold_fields) ... ok
test_same_policy_name_cannot_hide_changed_thresholds (__main__.SelectiveTests.test_same_policy_name_cannot_hide_changed_thresholds) ... ok
test_zero_budget_never_starts_actions_and_zero_coverage_is_not_zero_risk (__main__.SelectiveTests.test_zero_budget_never_starts_actions_and_zero_coverage_is_not_zero_risk) ... ok

----------------------------------------------------------------------
Ran 16 tests in 0.043s

OK
```

### python -m py_compile harness/live_incremental.py harness/test_live_incremental.py

Exit code: `0`.

```text
(no output)
```

### Execute REFERENCE.md Python example verbatim

Exit code: `0`.

```text
Example assertions passed.
```

## Scope of validation

No existing inference implementation, Lean module, resource ledger, or historical experiment artifact was changed. The repository-wide model/evaluator suite and Lean cold build were not rerun locally for this additive reference/design change. CI discovers the new test through the existing `harness/check_python.py` convention; a future CI result must be reported separately from these local passes.

The reference performs no real authorization, policy discovery, source subscription, neural/KV reuse, concurrent reservation, or external side effect. Its accepted selective decision is trusted as an existing result; current observation provenance remains a production-adapter obligation.

Machine-readable raw output: [validation-results.json](validation-results.json).
