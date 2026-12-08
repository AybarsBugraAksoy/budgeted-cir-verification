"""Mocked evidence tests of structural contracts, never model-quality results."""
from dataclasses import replace
import sys
from pathlib import Path

import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from grouped_setwise_admission import (ABSTAIN, GCAConfig, GCAPlan, LABELS,
    apply_evidence, expected_context, make_plan)


def plan(config=None):
    return make_plan("mock-query", [f"c{i:02d}" for i in range(50)],
                     [.99 - .01 * i for i in range(20)], config)


def evidence(p, gid="g0", winner=None, mass=.99, greedy=True):
    g = next(g for g in p.groups if g.group_id == gid)
    winner = winner or g.challenger_ids[0]
    obs = []
    for order in p.config.orders:
        context = expected_context(p, gid, order)
        label = "U" if winner == ABSTAIN else next(k for k,v in context["candidate_label_map"].items() if v == winner)
        obs.append({**context, "label_logits": {k: (5. if k == label else 0.) for k in LABELS},
                    "label_mass": mass, "greedy_is_allowed": greedy})
    return {"query_id": p.query_id, "group_id": gid, "observations": obs}



def test_static_groups_hash_order_and_reverse_include_incumbent():
    p = plan()
    assert [g.incumbent_slot for g in p.groups] == [1,5,10]
    assert [g.challenger_ids for g in p.groups] == [p.candidate_ids[20:28],p.candidate_ids[28:36],p.candidate_ids[36:44]]
    for g in p.groups:
        assert set(g.orders["forward"]) == set(g.candidate_ids)
        assert g.orders["reverse"] == g.orders["forward"][::-1]
        assert g.orders["forward"][4] == g.orders["reverse"][4]  # known midpoint limitation
    assert GCAPlan.from_mapping(p.to_mapping()) == p

def test_unique_identity_pool_can_change_rank_one_and_exact_tail_swap():
    p = plan(); g = p.groups[0]
    result = apply_evidence(p, {"g0": evidence(p)})
    assert result["accepted_count"] == 1
    assert result["ranking"][0] == g.challenger_ids[0]
    assert result["ranking"][20] == g.incumbent_id
    assert set(result["ranking"]) == set(p.candidate_ids)
    assert result["ranking"][1:20] == list(p.baseline_ranking[1:20])
    assert (result["ranking_prompts_planned"], result["image_presentations_planned"]) == (26,100)
    assert not result["evidence_complete"]

def test_three_groups_are_disjoint_complete_and_observation_list_order_irrelevant():
    p = plan(); ev = {g.group_id:evidence(p,g.group_id) for g in p.groups}
    a = apply_evidence(p,ev)
    for item in ev.values(): item["observations"].reverse()
    b = apply_evidence(p,ev)
    assert a == b and a["accepted_count"] == 3 and a["evidence_complete"]
    assert all(a["ranking"][i] == p.baseline_ranking[i] for i in range(20) if i not in (0,4,9))

def test_incumbent_and_unclear_choice_retain(winner,reason):
    p=plan(); r=apply_evidence(p,{"g0":evidence(p,winner=winner)})
    assert r["ranking"] == list(p.baseline_ranking)
    assert r["decisions"][0]["reason"] == reason

def test_format_guard_requires_mass_and_actual_full_vocab_greedy(mass,greedy):
    p=plan();r=apply_evidence(p,{"g0":evidence(p,mass=mass,greedy=greedy)})
    assert r["decisions"][0]["reason"] == "answer_format_guard"
    assert r["ranking"] == list(p.baseline_ranking)

def test_uniform_logits_are_exact_tie_and_margin_is_heuristic():
    p=plan();ev=evidence(p)
    for obs in ev["observations"]: obs["label_logits"]={k:0. for k in LABELS}
    assert apply_evidence(p,{"g0":ev})["decisions"][0]["reason"] == "pooled_tie"
    p=plan(GCAConfig(min_score_margin=1.))
    assert apply_evidence(p,{"g0":evidence(p)})["decisions"][0]["reason"] == "low_pooled_margin"

def test_raw_order_argmax_disagreement_is_pooled_not_hard_veto():
    p=plan();ev=evidence(p);g=p.groups[0]
    # The second view gives incumbent a tiny advantage; first strong challenger
    # preference dominates pooled probabilities. No agreement guarantee claimed.
    second=ev["observations"][1]
    second["label_logits"]={k:0. for k in LABELS}
    ilabel=next(k for k,v in second["candidate_label_map"].items() if v==g.incumbent_id)
    second["label_logits"][ilabel]=.01
    assert apply_evidence(p,{"g0":ev})["accepted_count"] == 1

def test_optional_rotation_is_separate_higher_budget():
    p=plan(GCAConfig(include_third_order=True))
    assert p.groups[0].orders["rotate"] == p.groups[0].forward_order[1:]+p.groups[0].forward_order[:1]
    r=apply_evidence(p,{g.group_id:evidence(p,g.group_id) for g in p.groups})
    assert (r["ranking_prompts_planned"],r["image_presentations_planned"]) == (29,130)

def test_stale_or_malformed_observations_rejected(corruption):
    p=plan();ev=evidence(p);obs=ev["observations"][0]
    if corruption=="map": obs["candidate_label_map"]["A"]="other"
    elif corruption=="context": obs["context_id"]="stale"
    elif corruption=="incumbent": obs["incumbent_id"]="stale"
    elif corruption=="logits": obs["label_logits"].pop("U")
    else: ev["observations"][1]=dict(obs)
    with unittest.TestCase().assertRaises(ValueError): apply_evidence(p,{"g0":ev})

def test_direct_dataclass_stale_plan_rejected_by_core(corruption):
    p=plan()
    if corruption=="slot": p=replace(p,groups=(replace(p.groups[0],incumbent_slot=2),)+p.groups[1:])
    elif corruption=="baseline": p=replace(p,baseline_ranking=p.baseline_ranking[::-1])
    elif corruption=="order": p=replace(p,groups=(replace(p.groups[0],forward_order=p.groups[0].forward_order[::-1]),)+p.groups[1:])
    else: p=replace(p,config=GCAConfig(order_seed="changed"))
    with unittest.TestCase().assertRaises(ValueError): apply_evidence(p,{})

def test_only_twenty_scores_no_duplicate_ids_or_nonfinite_support():
    p=plan()
    with unittest.TestCase().assertRaises(ValueError): make_plan("q",p.candidate_ids,[.5]*44)
    with unittest.TestCase().assertRaises(ValueError): make_plan("q",["same"]*44,[.5]*20)
    ev=evidence(p);ev["observations"][0]["label_logits"]["A"]=float("nan")
    with unittest.TestCase().assertRaises(ValueError): apply_evidence(p,{"g0":ev})
    assert apply_evidence(p,{})["ranking"] == list(p.baseline_ranking)

class GCAControllerTests(unittest.TestCase):
    def test_static_groups_hash_order_and_reverse_include_incumbent(self): test_static_groups_hash_order_and_reverse_include_incumbent()
    def test_unique_identity_pool_can_change_rank_one_and_exact_tail_swap(self): test_unique_identity_pool_can_change_rank_one_and_exact_tail_swap()
    def test_three_groups_are_disjoint_complete_and_observation_list_order_irrelevant(self): test_three_groups_are_disjoint_complete_and_observation_list_order_irrelevant()
    def test_incumbent_and_unclear_choice_retain_0(self): test_incumbent_and_unclear_choice_retain(*('<abstain>', 'abstain_choice'))
    def test_incumbent_and_unclear_choice_retain_1(self): test_incumbent_and_unclear_choice_retain(*('c00', 'incumbent_choice'))
    def test_format_guard_requires_mass_and_actual_full_vocab_greedy_0(self): test_format_guard_requires_mass_and_actual_full_vocab_greedy(*(0.89, True))
    def test_format_guard_requires_mass_and_actual_full_vocab_greedy_1(self): test_format_guard_requires_mass_and_actual_full_vocab_greedy(*(0.905, False))
    def test_uniform_logits_are_exact_tie_and_margin_is_heuristic(self): test_uniform_logits_are_exact_tie_and_margin_is_heuristic()
    def test_raw_order_argmax_disagreement_is_pooled_not_hard_veto(self): test_raw_order_argmax_disagreement_is_pooled_not_hard_veto()
    def test_optional_rotation_is_separate_higher_budget(self): test_optional_rotation_is_separate_higher_budget()
    def test_stale_or_malformed_observations_rejected_0(self): test_stale_or_malformed_observations_rejected(*('map',))
    def test_stale_or_malformed_observations_rejected_1(self): test_stale_or_malformed_observations_rejected(*('context',))
    def test_stale_or_malformed_observations_rejected_2(self): test_stale_or_malformed_observations_rejected(*('incumbent',))
    def test_stale_or_malformed_observations_rejected_3(self): test_stale_or_malformed_observations_rejected(*('logits',))
    def test_stale_or_malformed_observations_rejected_4(self): test_stale_or_malformed_observations_rejected(*('duplicate_order',))
    def test_direct_dataclass_stale_plan_rejected_by_core_0(self): test_direct_dataclass_stale_plan_rejected_by_core(*('slot',))
    def test_direct_dataclass_stale_plan_rejected_by_core_1(self): test_direct_dataclass_stale_plan_rejected_by_core(*('baseline',))
    def test_direct_dataclass_stale_plan_rejected_by_core_2(self): test_direct_dataclass_stale_plan_rejected_by_core(*('order',))
    def test_direct_dataclass_stale_plan_rejected_by_core_3(self): test_direct_dataclass_stale_plan_rejected_by_core(*('config',))
    def test_only_twenty_scores_no_duplicate_ids_or_nonfinite_support(self): test_only_twenty_scores_no_duplicate_ids_or_nonfinite_support()

if __name__ == "__main__": unittest.main()
