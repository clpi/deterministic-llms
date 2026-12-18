#!/usr/bin/env bash
# Cold build of the PRLM Lean package with warnings as errors, then the
# hygiene scans: no sorry/admit, no custom axiom, no escape hatches, and
# the axioms of every theorem printed.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.elan/bin:$PATH"
rm -rf .lake/build
lake build -R -KwarningAsError=true Prlm prlm 2>&1 | tail -3
# Prlm.Viability (amendment 21) is compiled here directly, with warnings as
# errors, so the reviewed Prlm library roots in lakefile.lean stay unchanged.
lake env lean -DwarningAsError=true -o .lake/build/lib/lean/Prlm/Viability.olean -i .lake/build/lib/lean/Prlm/Viability.ilean Prlm/Viability.lean
bad=$(grep -nE '\b(sorry|admit|native_decide|implemented_by|extern|unsafe)\b|^axiom ' Prlm/*.lean Main.lean | grep -v -- '--' || true)
if [ -n "$bad" ]; then echo "HYGIENE FAIL"; echo "$bad"; exit 1; fi
prlm_axioms_file=$(mktemp "${TMPDIR:-/tmp}/prlm_axioms.XXXXXX.lean")
trap 'rm -f "$prlm_axioms_file"' EXIT
cat > "$prlm_axioms_file" <<'X'
import Prlm.Core
import Prlm.AlgoSearch
import Prlm.Skip
import Prlm.Sparse
import Prlm.Loop
import Prlm.Fix
import Prlm.Struct
import Prlm.Robust
import Prlm.Portfolio
import Prlm.Lazy
import Prlm.Certify
import Prlm.Select
import Prlm.Viability
import Prlm.Budget
import Prlm.Incremental
import Prlm.Change
import Prlm.ParetoPolicy
import Prlm.Frontier
import Prlm.Search
import Prlm.FactorPolicy
import Prlm.FactorPlan
import Prlm.ExecutableLearning
open Prlm
#print axioms best_perm
#print axioms max_unique
#print axioms certify_sound
#print axioms certify_complete
#print axioms rescore_eq
#print axioms stable_of_bound
#print axioms scores_local
#print axioms dot_set_zero
#print axioms gen_prefix
#print axioms gen_perm
#print axioms gen_local
#print axioms gen_cache
#print axioms stepRe_eq
#print axioms gen_reweight
#print axioms accept_gen
#print axioms accept_batch
#print axioms best_split
#print axioms AlgoSearch.mem_arch
#print axioms AlgoSearch.cheb_target
#print axioms Prlm.Loop.arch_cons_sub
#print axioms Prlm.Loop.arch_covers
#print axioms Prlm.Loop.admit_sound
#print axioms Prlm.Loop.reject_sound
#print axioms Prlm.Loop.scope_sound
#print axioms Prlm.Fix.closed_iff_no_proposals
#print axioms Prlm.Fix.closed_local_opt
#print axioms Prlm.Fix.fix_stable
#print axioms Prlm.Fix.point_local_opt
#print axioms Prlm.Fix.coarse_le
#print axioms Prlm.Fix.coarse_front_within
#print axioms Prlm.Struct.wins_iff
#print axioms Prlm.Struct.minshift_wins
#print axioms Prlm.Struct.minshift_minimal
#print axioms Prlm.Struct.picked_iff
#print axioms Prlm.Struct.minshiftAll_wins
#print axioms Prlm.Struct.minshiftAll_minimal
#print axioms Prlm.Struct.rescore_comm
#print axioms Prlm.Struct.replan_local
#print axioms Prlm.Struct.parse_render
#print axioms Prlm.Struct.render_set
#print axioms Prlm.Robust.pair_iff
#print axioms Prlm.Robust.vocabulary_iff
#print axioms Prlm.Robust.radius_iff
#print axioms Prlm.Robust.interval_box_iff
#print axioms Prlm.Robust.relative_iff
#print axioms Prlm.Robust.uniform_drift_preserves
#print axioms Prlm.Robust.trace_eq_of_on_reference_prefix
#print axioms Prlm.Robust.checked_or_fallback_trace
#print axioms Prlm.Robust.head_project_last
#print axioms Prlm.Portfolio.firstPass_spec
#print axioms Prlm.Portfolio.portfolio_dominates
#print axioms Prlm.Portfolio.portfolio_dominates_all
#print axioms Prlm.Portfolio.ratchet_monotone
#print axioms Prlm.Portfolio.fresh_spec
#print axioms Prlm.Portfolio.fresh_le
#print axioms Prlm.Portfolio.fresh_self
#print axioms Prlm.Lazy.lazyFirst_sel
#print axioms Prlm.Lazy.lazyFirst_cost_le
#print axioms Prlm.Lazy.lazyFirst_prefix
#print axioms Prlm.Lazy.firstPass_append_some
#print axioms Prlm.Lazy.firstPass_append_none
#print axioms Prlm.Lazy.decided
#print axioms Prlm.Lazy.decided_mode
#print axioms Prlm.Certify.cert_base_eq_base
#print axioms Prlm.Certify.no_cert_eq_base
#print axioms Prlm.Certify.override_only_if
#print axioms Prlm.Certify.gain_eq
#print axioms Prlm.Certify.decode_gain
#print axioms Prlm.Select.decode_mem
#print axioms Prlm.Select.decode_agree
#print axioms Prlm.Select.select_near_best
#print axioms Prlm.Viability.agg_snoc
#print axioms Prlm.Viability.agg_local
#print axioms Prlm.Viability.build_eq
#print axioms Prlm.Viability.dot_add
#print axioms Prlm.Viability.dot_zero
#print axioms Prlm.Viability.wl_snoc
#print axioms Prlm.Viability.wl_grow_le
#print axioms Prlm.Viability.best_none
#print axioms Prlm.Viability.best_le
#print axioms Prlm.Viability.best_get
#print axioms Prlm.Viability.best_first
#print axioms Prlm.Viability.condemns_mono
#print axioms Prlm.Budget.run_reservations_fit
#print axioms Prlm.Budget.run_spent_le
#print axioms Prlm.Budget.run_accounting
#print axioms Prlm.Budget.run_length_le
#print axioms Prlm.Budget.run_prefix
#print axioms Prlm.Budget.run_blocked_head
#print axioms Prlm.Budget.run_budget_reached
#print axioms Prlm.Budget.run_accepted_head
#print axioms Prlm.Budget.run_terminal_append
#print axioms Prlm.Budget.run_charge_le_remaining
#print axioms Prlm.Incremental.run_trace_valid
#print axioms Prlm.Incremental.trace_replay_exact
#print axioms Prlm.Incremental.result_reuse_exact
#print axioms Prlm.Incremental.checkTrace_sound
#print axioms Prlm.Incremental.checkTrace_complete
#print axioms Prlm.Incremental.repair_exact
#print axioms Prlm.Change.compose_exact
#print axioms Prlm.Change.replacement_exact
#print axioms Prlm.Change.identity_exact
#print axioms Prlm.Change.product_delta_exact
#print axioms Prlm.Change.filter_delta_exact
#print axioms Prlm.Change.reserve_vector
#print axioms Prlm.Change.settle_vector
#print axioms Prlm.ParetoPolicy.below_refl
#print axioms Prlm.ParetoPolicy.below_trans
#print axioms Prlm.ParetoPolicy.below_antisymm
#print axioms Prlm.ParetoPolicy.below_add_same
#print axioms Prlm.ParetoPolicy.subset_refl
#print axioms Prlm.ParetoPolicy.subset_trans
#print axioms Prlm.ParetoPolicy.covers_refl
#print axioms Prlm.ParetoPolicy.covers_trans
#print axioms Prlm.ParetoPolicy.mem_expand
#print axioms Prlm.ParetoPolicy.expand_subset
#print axioms Prlm.ParetoPolicy.expand_covers
#print axioms Prlm.ParetoPolicy.checkStep_iff
#print axioms Prlm.ParetoPolicy.local_frontier_exact
#print axioms Prlm.ParetoPolicy.fullFrom_subset
#print axioms Prlm.ParetoPolicy.fullFrom_covers
#print axioms Prlm.ParetoPolicy.fullFrom_append
#print axioms Prlm.ParetoPolicy.trace_subset
#print axioms Prlm.ParetoPolicy.trace_covers
#print axioms Prlm.ParetoPolicy.trace_antichain
#print axioms Prlm.ParetoPolicy.singleton_antichain
#print axioms Prlm.ParetoPolicy.checked_frontier_exact
#print axioms Prlm.ParetoPolicy.checked_prefix_safe
#print axioms Prlm.ParetoPolicy.checked_append
#print axioms Prlm.ParetoPolicy.linear_mono
#print axioms Prlm.ParetoPolicy.feasible_mono
#print axioms Prlm.ParetoPolicy.coverage_preserves_feasibility
#print axioms Prlm.ParetoPolicy.checked_constrained_minimum
#print axioms Prlm.ParetoPolicy.lex_of_below
#print axioms Prlm.ParetoPolicy.lex_trans
#print axioms Prlm.ParetoPolicy.checked_lexicographic_minimum
#print axioms Prlm.ParetoPolicy.checker_rejects_missing_tradeoff
#print axioms Prlm.ParetoPolicy.checker_rejects_foreign_candidate
#print axioms Prlm.ParetoPolicy.checker_rejects_retained_domination
#print axioms Prlm.ParetoPolicy.two_group_checked
#print axioms Prlm.ParetoPolicy.two_group_frontier_exact
#print axioms Prlm.Frontier.covers_refl
#print axioms Prlm.Frontier.covers_trans
#print axioms Prlm.Frontier.covers_translate
#print axioms Prlm.Frontier.covers_scale
#print axioms Prlm.Frontier.covers_combine
#print axioms Prlm.Frontier.covers_union
#print axioms Prlm.Frontier.score_monotone
#print axioms Prlm.Frontier.member_le_upper
#print axioms Prlm.Frontier.floor_le_upper
#print axioms Prlm.Frontier.upper_le
#print axioms Prlm.Frontier.covers_upper
#print axioms Prlm.Frontier.covers_weighted
#print axioms Prlm.Frontier.member_le_worst
#print axioms Prlm.Frontier.covers_worst
#print axioms Prlm.Frontier.covers_limits
#print axioms Prlm.Frontier.replacement_preserves_observers
#print axioms Prlm.Search.split_coverage
#print axioms Prlm.Search.split_disjoint
#print axioms Prlm.Search.checked_cut_coverage
#print axioms Prlm.Search.Interval.exact_contains
#print axioms Prlm.Search.Interval.add_contains
#print axioms Prlm.Search.Interval.sub_contains
#print axioms Prlm.Search.Interval.mul_contains
#print axioms Prlm.Search.Interval.minimum_contains
#print axioms Prlm.Search.Interval.maximum_contains
#print axioms Prlm.Search.Interval.hull_left
#print axioms Prlm.Search.Interval.hull_right
#print axioms Prlm.Search.Interval.include_first
#print axioms Prlm.Search.Interval.include_member
#print axioms Prlm.Search.Interval.values_enclosure
#print axioms Prlm.Search.expression_enclosure
#print axioms Prlm.Search.span_value_member
#print axioms Prlm.Search.factor_ranges_enclosure
#print axioms Prlm.Search.box_expression_enclosure
#print axioms Prlm.Search.strict_dominance_from_enclosure
#print axioms Prlm.Search.exclusion_from_enclosure
#print axioms Prlm.Search.feasible_dominator_from_enclosure
#print axioms Prlm.Search.strict_below_trans
#print axioms Prlm.Search.checked_leaf_cover
#print axioms Prlm.Search.checked_search_cover
#print axioms Prlm.Search.checked_frontier_exact
#print axioms Prlm.Search.cut_lower_bound
#print axioms Prlm.Search.bestValue_le_incumbent
#print axioms Prlm.Search.lower_le_bestValue
#print axioms Prlm.Search.selected_value_gap
#print axioms Prlm.Search.gap_closed_optimal
#print axioms Prlm.Search.advance_add
#print axioms Prlm.Search.signed_product_example
#print axioms Prlm.Search.checked_cut_prunes_unevaluated
#print axioms Prlm.Search.checker_rejects_boundary_split
#print axioms Prlm.Search.checker_rejects_hidden_ties
#print axioms Prlm.Search.checker_rejects_infeasible_dominator
#print axioms Prlm.FactorPolicy.covers_refl
#print axioms Prlm.FactorPolicy.covers_trans
#print axioms Prlm.FactorPolicy.checkCover_iff
#print axioms Prlm.FactorPolicy.mem_join
#print axioms Prlm.FactorPolicy.covers_join
#print axioms Prlm.FactorPolicy.covers_project
#print axioms Prlm.FactorPolicy.covers_append
#print axioms Prlm.FactorPolicy.checkpoint_resume
#print axioms Prlm.FactorPolicy.checked_join
#print axioms Prlm.FactorPolicy.preserves_monotone_observer
#print axioms Prlm.FactorPolicy.cross_separator_pruning_rejected
#print axioms Prlm.FactorPolicy.subset_join
#print axioms Prlm.FactorPolicy.refines_join
#print axioms Prlm.FactorPolicy.subset_project
#print axioms Prlm.FactorPolicy.refines_project
#print axioms Prlm.FactorPlan.observer_refl
#print axioms Prlm.FactorPlan.observer_trans
#print axioms Prlm.FactorPlan.observer_add
#print axioms Prlm.FactorPlan.observer_translate
#print axioms Prlm.FactorPlan.variables_member
#print axioms Prlm.FactorPlan.variables_append
#print axioms Prlm.FactorPlan.boundary_member
#print axioms Prlm.FactorPlan.shared_in_boundaries
#print axioms Prlm.FactorPlan.parent_boundary_left
#print axioms Prlm.FactorPlan.parent_boundary_right
#print axioms Prlm.FactorPlan.mem_join
#print axioms Prlm.FactorPlan.covers_trans
#print axioms Prlm.FactorPlan.checkReduce_iff
#print axioms Prlm.FactorPlan.covers_join
#print axioms Prlm.FactorPlan.subset_join
#print axioms Prlm.FactorPlan.checked_included
#print axioms Prlm.FactorPlan.checked_nodup
#print axioms Prlm.FactorPlan.disjoint_of_nodup
#print axioms Prlm.FactorPlan.checked_plan_refines
#print axioms Prlm.FactorPlan.checked_factor_partition
#print axioms Prlm.FactorPlan.checked_root_boundary_empty
#print axioms Prlm.FactorPlan.add_assoc
#print axioms Prlm.FactorPlan.zero_add
#print axioms Prlm.FactorPlan.add_zero
#print axioms Prlm.FactorPlan.originSum_append
#print axioms Prlm.FactorPlan.full_witness
#print axioms Prlm.FactorPlan.checked_witness
#print axioms Prlm.FactorPlan.full_reconstruct
#print axioms Prlm.FactorPlan.checked_root_source_cover
#print axioms Prlm.FactorPlan.observer_feasible
#print axioms Prlm.FactorPlan.checkChoice_iff
#print axioms Prlm.FactorPlan.checked_choice_global
#print axioms Prlm.FactorPlan.hidden_progress_cannot_erase_public_tie
#print axioms Prlm.FactorPlan.protected_change_rejected
#print axioms Prlm.FactorPlan.signed_suffix_can_restore_feasibility
#print axioms Prlm.FactorPlan.duplicate_factor_rejected
#print axioms Prlm.FactorPlan.omitted_factor_rejected
#print axioms Prlm.FactorPlan.cross_boundary_reduction_rejected
#print axioms Prlm.FactorPlan.incompatible_join_empty
#print axioms Prlm.ExecutableLearning.observation_accept_iff
#print axioms Prlm.ExecutableLearning.compatible_iff
#print axioms Prlm.ExecutableLearning.qualifies_iff
#print axioms Prlm.ExecutableLearning.mem_retain
#print axioms Prlm.ExecutableLearning.compatible_append
#print axioms Prlm.ExecutableLearning.retain_append
#print axioms Prlm.ExecutableLearning.rejected_candidate_excluded
#print axioms Prlm.ExecutableLearning.satisfying_candidate_retained
#print axioms Prlm.ExecutableLearning.select_spec
#print axioms Prlm.ExecutableLearning.selected_no_observed_regression
#print axioms Prlm.ExecutableLearning.selected_observations
#print axioms Prlm.ExecutableLearning.unknown_does_not_eliminate
#print axioms Prlm.ExecutableLearning.unknown_does_not_qualify
#print axioms Prlm.ExecutableLearning.refutation_strictly_decreases
#print axioms Prlm.ExecutableLearning.checked_mistake_bound
#print axioms Prlm.ExecutableLearning.checked_refutation_count
#print axioms Prlm.ExecutableLearning.checked_history_members
#print axioms Prlm.ExecutableLearning.checked_programs_do_not_repeat
#print axioms Prlm.ExecutableLearning.checked_exhaustion
#print axioms Prlm.ExecutableLearning.qualification_reuse_by_traces
#print axioms Prlm.ExecutableLearning.current_point_only_repair_regresses
#print axioms Prlm.ExecutableLearning.retained_cases_select_general_repair
#print axioms Prlm.ExecutableLearning.retained_cases_do_not_establish_universality
#print axioms Prlm.ExecutableLearning.repeated_refutation_rejected
#print axioms Prlm.ExecutableLearning.finite_refinement_preserves_general_candidate
X
ax=$(lake env lean "$prlm_axioms_file" 2>&1) || { echo "$ax"; echo "AXIOM CHECK FAILED"; exit 1; }
echo "$ax" | grep -q "error" && { echo "$ax"; echo "AXIOM CHECK FAILED"; exit 1; }
echo "$ax" | grep -v "^'AlgoSearch"
echo "$ax" | grep -E "sorryAx|depends on axioms: \[.*[^]]*" | grep -vE "\[(propext|Classical.choice|Quot.sound)(, (propext|Classical.choice|Quot.sound))*\]" && { echo "NONSTANDARD AXIOM"; exit 1; } || true
echo "check: pass"
