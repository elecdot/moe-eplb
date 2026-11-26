"""Observe upstream locals without changing the decision algorithm."""

from pathlib import Path
import sys

import torch


def trace_deepinfer_replication(module, history, P, K):
    source_path = Path(module.__file__).resolve()
    lines = source_path.read_text().splitlines()
    rounds = []

    def observe(frame, event, arg):
        if (event == "line" and Path(frame.f_code.co_filename).resolve() == source_path
                and frame.f_code.co_name == "rebalance_experts_global"
                and lines[frame.f_lineno-1].strip().startswith("physical_index =")):
            loc = frame.f_locals
            terms = loc["values"].detach().clone()
            rounds.append({"round":loc["i"], "terms_per_step":terms.tolist(),
                           "sum_float32":terms.sum(0).tolist(),
                           "same_terms_sum_float64":terms.double().sum(0).tolist(),
                           "chosen_expert":loc["redundancy_indices"].tolist()})
        return observe

    previous_trace = sys.gettrace()
    try:
        sys.settrace(observe)
        outputs = module.rebalance_experts_global(history.float().unsqueeze(1), P, K)
    finally:
        sys.settrace(previous_trace)
    return {"rounds":rounds,"outputs":[v.tolist() for v in outputs],
            "method":"sys.settrace observes unmodified upstream; float64 only sums captured terms for diagnosis"}


def diagnose_permutation(module, history, permutation, P, K):
    before = trace_deepinfer_replication(module,history,P,K)
    after = trace_deepinfer_replication(module,history[permutation],P,K)
    divergence = None
    for a,b in zip(before["rounds"],after["rounds"]):
        if a["chosen_expert"] != b["chosen_expert"]:
            x,y = torch.tensor(a["terms_per_step"],dtype=torch.float64),torch.tensor(b["terms_per_step"],dtype=torch.float64)
            divergence = {"round":a["round"],
                          "same_terms_with_rows_permuted":torch.equal(x[permutation],y),
                          "float64_sums_identical":a["same_terms_sum_float64"] == b["same_terms_sum_float64"],
                          "before_sum_float32":a["sum_float32"],"after_sum_float32":b["sum_float32"],
                          "same_terms_sum_float64":a["same_terms_sum_float64"],
                          "before_choice":a["chosen_expert"],"after_choice":b["chosen_expert"]}
            break
    return {"input":history.tolist(),"permutation":permutation.tolist(),
            "first_divergent_replication_round":divergence,"before":before,"after":after}
