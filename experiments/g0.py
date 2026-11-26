"""Reproducible G0 pilot. Uses development seed 0 only; never runs formal seeds."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time
import traceback
from xml.etree import ElementTree
from zipfile import ZipFile

import torch

from .core import (ROOT, checked_plan, decide, evaluate, generate, load_policies,
                   movement, replay, verify_sources)
from .diagnostics import diagnose_permutation

STRATEGIES = ("S0", "S1", "S2", "S3")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def plan_from_slots(slots, E, G):
    phy = torch.tensor([slots], dtype=torch.int64)
    counts = torch.bincount(phy[0], minlength=E).unsqueeze(0)
    inv = torch.full((1, E, counts.max().item()), -1, dtype=torch.int64)
    for e in range(E):
        ids = (phy[0] == e).nonzero().flatten()
        inv[0, e, :len(ids)] = ids
    return checked_plan((phy, inv, counts), E, G, len(slots))


def objective(history, plan):
    return evaluate(history, plan)[0].max(1).values.sum().item()


def run(args):
    out = args.output.resolve()
    # Never silently overwrite an earlier or failed run.
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    cfg = json.loads(args.config.read_text())
    cases = json.loads((ROOT / "inputs/g0-cases.json").read_text())
    write_json(out / "config.json", cfg)
    write_json(out / "cases.json", cases)
    results = []
    log = (out / "run.log").open("w", buffering=1)

    def emit(message):
        print(message, flush=True)
        log.write(message + "\n")

    def check(name, fn):
        tick = time.perf_counter()
        try:
            detail = fn()
            row = {"name": name, "status": "pass", "detail": detail,
                   "wall_seconds": time.perf_counter() - tick}
            emit("PASS " + name)
        except Exception as exc:
            row = {"name": name, "status": "fail", "error": repr(exc),
                   "traceback": traceback.format_exc(), "wall_seconds": time.perf_counter()-tick}
            emit("FAIL " + name + ": " + repr(exc))
            log.write(row["traceback"] + "\n")
        results.append(row)
        write_json(out / "checks.json", results)

    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    modules, import_times = load_policies()
    cpu_rows = Path("/proc/cpuinfo").read_text().splitlines()
    environment = {
        "utc_started": datetime.now(timezone.utc).isoformat(),
        "user_timezone": "Asia/Shanghai", "python": sys.version,
        "platform": platform.platform(), "cpu_model": next((s.split(":", 1)[1].strip() for s in cpu_rows if s.startswith("model name")), "unknown"),
        "logical_cpu_count": os.cpu_count(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        "torch_intraop_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "torch_config": torch.__config__.show(),
        "torch_cuda_build": torch.version.cuda,
        "cuda_initialized": torch.cuda.is_initialized(),
        "distributed_initialized": torch.distributed.is_initialized(),
        "core_file_load_seconds_excluding_torch_import": import_times,
        "command": [sys.executable, "-m", "experiments.g0", *sys.argv[1:]],
        "upstream_sources": verify_sources(),
        "local_source_sha256": {},
    }
    for path in [*sorted((ROOT / "experiments").glob("*.py")), ROOT / "uv.lock", ROOT / "pyproject.toml"]:
        environment["local_source_sha256"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        snapshot = out / "source" / path.relative_to(ROOT)
        snapshot.parent.mkdir(parents=True,exist_ok=True)
        snapshot.write_bytes(path.read_bytes())
    template = ROOT / "docs/reports/学术前沿报告模板.docx"
    if template.exists():
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        with ZipFile(template) as z:
            document = ElementTree.fromstring(z.read("word/document.xml"))
        environment["course_template"] = {
            "path": str(template.relative_to(ROOT)), "sha256": hashlib.sha256(template.read_bytes()).hexdigest(),
            "paragraphs": ["".join(t.text or "" for t in p.findall(".//w:t", ns)) for p in document.findall(".//w:p", ns)]}
    write_json(out / "environment.json", environment)
    emit("G0 pilot: development seed 0; no formal seeds; CPU threads=1")

    def source_check():
        assert not torch.distributed.is_initialized() and not torch.cuda.is_initialized()
        assert not any(k == "deepinfer" or k.startswith("deepinfer.") for k in sys.modules)
        return {"verified_files": len(verify_sources()), "distributed_initialized": False,
                "cuda_initialized": False, "import_seconds": import_times}
    check("pinned_sources_and_independent_cpu_load", source_check)

    def official():
        c = cases["official_eplb"]
        outputs = modules["eplb"].rebalance_experts(torch.tensor(c["weight"]), c["P"], c["num_groups"], c["num_nodes"], c["G"])
        record = {"input": c, "outputs": [x.tolist() for x in outputs]}
        write_json(out / "official_eplb.json", record)
        assert outputs[0].tolist() == c["expected_phy2log"]
        for layer in range(len(c["weight"])):
            checked_plan(tuple(x[layer:layer+1] for x in outputs), 12, c["G"], c["P"])
        return {"exact_readme_output_match": True, "layers_checked": 2}
    check("official_eplb_example", official)

    def common():
        c = cases["common"]
        h, future = torch.tensor(c["history"]), torch.tensor(c["future"])
        record = {"input": c, "outputs": {}}
        for s in STRATEGIES:
            p = decide(modules, s, h, c["G"], c["P"])
            loads, B = evaluate(future, p)
            record["outputs"][s] = {"plan": p.as_dict(), "future_loads": loads.tolist(), "future_B": B.tolist()}
        assert record["outputs"]["S0"]["plan"] == record["outputs"]["S1"]["plan"]
        write_json(out / "common.json", record)
        return {"strategies_checked": list(STRATEGIES), "E": 4, "G": 2, "P": 6, "K": 3,
                "unit": "token-expert assignments per step", "S0_equals_S1_at_initialization": True}
    check("common_input_budget_coverage_capacity_inverse_maps", common)

    def manual():
        c = cases["manual_evaluator"]
        p = plan_from_slots(c["phy2log"], 4, c["G"])
        loads, B = evaluate(torch.tensor(c["x"]), p)
        assert loads.tolist() == c["expected_loads"]
        assert math.isclose(B[0].item(), c["expected_B_nonzero"], abs_tol=1e-12)
        assert torch.isnan(B[1])
        same = movement(p, plan_from_slots(c["same_device_reorder"], 4, c["G"]))
        cross = movement(p, plan_from_slots(c["cross_device_swap"], 4, c["G"]))
        assert same == 0 and cross == c["expected_C_cross_device_swap"]
        return {"counts": p.counts.tolist(), "multiplicity": p.multiplicity.tolist(),
                "loads": loads.tolist(), "B": [B[0].item(), None], "slot_reorder_C": same, "cross_swap_C": cross}
    check("hand_computed_evaluator_zero_load_and_movement", manual)

    def uniform():
        h = torch.full((cfg["H"], cfg["E"]), cfg["N"] * cfg["top_k"] // cfg["E"])
        record = {}
        for s in STRATEGIES:
            p = decide(modules, s, h, cfg["G"], cfg["E"])
            loads, B = evaluate(h, p)
            assert torch.equal(p.counts, torch.ones_like(p.counts))
            assert torch.equal(B, torch.ones_like(B))
            record[s] = {"plan": p.as_dict(), "B": B.tolist(), "loads": loads.tolist()}
        write_json(out / "uniform_P_equals_E.json", {"input": h.tolist(), "outputs": record})
        return {"P": cfg["E"], "all_B_exactly_one": True}
    check("uniform_load_P_equals_E", uniform)

    def edge_cases():
        h = torch.tensor(cases["common"]["history"])
        low = torch.tensor([[1,1,0,0],[0,0,1,1],[1,0,1,0],[0,1,0,1]])
        records, rejected = {}, 0
        for s in STRATEGIES:
            p = decide(modules, s, h, 2, 6)
            assert decide(modules, s, torch.zeros_like(h), 2, 6, p) is p
            low_plan = decide(modules, s, low, 2, 6)
            records[s] = low_plan.as_dict()
            for invalid, G, P in ((-h,2,6),(h.float()*float("nan"),2,6),
                                  (h.float()*float("inf"),2,6),(h,2,3),(h,4,6),
                                  (h[:0],2,6),(torch.zeros_like(h),2,6)):
                try:
                    decide(modules, s, invalid, G, P)
                except ValueError:
                    rejected += 1
                else:
                    raise AssertionError("Invalid input accepted")
        # Detect corrupt forward/inverse maps instead of silently accepting them.
        p = decide(modules, "S2", h, 2, 6)
        broken = p.log2phy.clone()
        broken[0,0,0] = 6
        try:
            checked_plan((p.phy2log,broken,p.counts),4,2,6)
        except ValueError:
            pass
        else:
            raise AssertionError("Corrupt inverse accepted")
        write_json(out / "low_counts.json", {"input": low.tolist(), "outputs": records})
        return {"invalid_input_rejections": rejected, "zero_history_preserves_previous": True,
                "zero_initialization": "explicit error; requires a prior valid plan", "corrupt_inverse_rejected": True}
    check("low_counts_zero_history_and_invalid_inputs", edge_cases)

    def marginal_mechanism():
        c = cases["matched_marginals"]
        A, B = torch.tensor(c["A"]), torch.tensor(c["B"])
        assert torch.equal(A.sort(0).values, B.sort(0).values)
        assert torch.equal(A.sum(1), B.sum(1))
        record = {"input": c, "outputs": {}}
        for name, h in (("A", A), ("B", B)):
            record["outputs"][name] = {}
            for s in STRATEGIES:
                p = decide(modules, s, h, c["G"], c["P"])
                record["outputs"][name][s] = {"plan": p.as_dict(), "J": objective(h,p), "B": evaluate(h,p)[1].tolist()}
        assert record["outputs"]["A"]["S3"]["plan"] == record["outputs"]["B"]["S3"]["plan"]
        write_json(out / "matched_marginals.json", record)
        return {"identical_expert_marginals": True, "identical_step_totals": True,
                "J": {name:{s:v["J"] for s,v in row.items()} for name,row in record["outputs"].items()},
                "interpretation": "mechanism illustration evaluated on same history; not future/random evidence"}
    check("matched_marginals_coactivation_mechanism", marginal_mechanism)

    traces, active_sets = {}, {}
    def scene_checks():
        for scene in cfg["scenarios"]:
            trace, active = generate(cfg, scene, cfg["development_seed"])
            again, _ = generate(cfg, scene, cfg["development_seed"])
            assert torch.equal(trace, again)
            traces[scene], active_sets[scene] = trace, active
        p = cfg["generator"]
        a,b = list(range(p["hot_experts"])), list(range(p["hot_experts"],2*p["hot_experts"]))
        t0 = p["burst_start"]
        assert all(not a for a in active_sets["uniform"])
        assert all(h == a for h in active_sets["fixed"])
        assert set(tuple(h) for h in active_sets["alternating"]) == {tuple(a),tuple(b)}
        assert all(h == (a if t0 <= t < t0+p["burst_duration"] else []) for t,h in enumerate(active_sets["burst"]))
        assert all(h == (a if t < p["migration_start"] else b) for t,h in enumerate(active_sets["migration"]))
        diagnostics = {}
        for scene,trace in traces.items():
            first = trace[:,a].sum(1).to(torch.float64) / (cfg["N"]*cfg["top_k"])
            second = trace[:,b].sum(1).to(torch.float64) / (cfg["N"]*cfg["top_k"])
            diagnostics[scene] = {"active_hot_sets": active_sets[scene],
                "first_group_assignment_fraction": first.tolist(), "second_group_assignment_fraction": second.tolist(),
                "mean_first_group_fraction": first.mean().item(),
                "pre_burst_first_group_fraction": first[:t0].mean().item(),
                "during_burst_first_group_fraction": first[t0:t0+p["burst_duration"]].mean().item(),
                "post_burst_first_group_fraction": first[t0+p["burst_duration"]:].mean().item(),
                "before_migration_group_fractions": [first[:p["migration_start"]].mean().item(),second[:p["migration_start"]].mean().item()],
                "after_migration_group_fractions": [first[p["migration_start"]:].mean().item(),second[p["migration_start"]:].mean().item()]}
            write_json(out / "traces" / (scene+".json"), {"scenario":scene,"seed":cfg["development_seed"],"counts":trace.tolist(),"diagnostics":diagnostics[scene]})
        # Check observed counts express the intended regimes, independent of strategy scores.
        assert diagnostics["fixed"]["mean_first_group_fraction"] > .4
        assert diagnostics["burst"]["during_burst_first_group_fraction"] > .4
        assert diagnostics["burst"]["post_burst_first_group_fraction"] < .2
        assert diagnostics["migration"]["before_migration_group_fractions"][0] > .4
        assert diagnostics["migration"]["after_migration_group_fractions"][1] > .4
        return {"scenarios":list(traces),"repeated_generation_identical":True,
                "shape":[cfg["H"]+cfg["evaluation_steps"],cfg["E"]],"assignments_per_step":cfg["N"]*cfg["top_k"],
                "distinct_top_k_per_token_checked":True,"seed":cfg["development_seed"]}
    check("five_development_workload_mechanisms_and_counts", scene_checks)

    def permutations():
        h = torch.tensor(cases["common"]["history"])
        histories = {"common":h, **{name:x[:cfg["H"]] for name,x in traces.items()}}
        records, warnings, audits = [], [], []
        for name,history in histories.items():
            for seed in (0,1,2):
                perm = torch.randperm(len(history),generator=torch.Generator().manual_seed(seed))
                for s in ("S1","S2","S3"):
                    G,P = (2,6) if name == "common" else (cfg["G"],cfg["P"])
                    before = decide(modules,s,history,G,P)
                    after = decide(modules,s,history[perm],G,P)
                    fixed_J, fixed_permuted_J = objective(history,before), objective(history[perm],before)
                    replanned_J = objective(history,after)
                    assert math.isclose(fixed_J,fixed_permuted_J,rel_tol=1e-12,abs_tol=1e-9)
                    close = math.isclose(fixed_J,replanned_J,rel_tol=1e-6,abs_tol=1e-5)
                    row = {"case":name,"permutation_seed":seed,"permutation":perm.tolist(),"strategy":s,
                           "fixed_J":fixed_J,"fixed_permuted_J":fixed_permuted_J,"replanned_J":replanned_J,
                           "replanned_J_close":close,"same_slots":torch.equal(before.phy2log,after.phy2log),
                           "same_multiplicity":torch.equal(before.multiplicity,after.multiplicity),
                           "before":before.as_dict(),"after":after.as_dict()}
                    records.append(row)
                    if not close:
                        warnings.append({k:row[k] for k in ("case","permutation_seed","strategy","fixed_J","replanned_J")})
                    if s == "S2" and not row["same_slots"]:
                        audit = diagnose_permutation(modules["deepinfer"],history,perm,P,P//G)
                        audit.update({"case":name,"permutation_seed":seed})
                        audits.append(audit)
        write_json(out / "permutations.json",records)
        write_json(out / "permutation_audit.json",audits)
        assert not warnings, "Replanned objective differs: investigate before G1"
        return {"comparisons":len(records),"fixed_plan_J_invariant":True,"same_slots_count":sum(r["same_slots"] for r in records),
                "replanned_J_outside_tolerance":warnings,
                "changed_S2_mappings_audited":len(audits),
                "interpretation":"Any replanning differences require tie/float investigation before G1; fixed-plan invariance is mathematical."}
    check("joint_history_row_permutation", permutations)

    def causality():
        base = torch.tensor(cases["common"]["history"]).repeat(5,1)
        changed = base.clone()
        changed[8:] = torch.tensor([1,2,5,8])
        records = {}
        for s in STRATEGIES:
            first = replay(modules,s,base,4,4,2,6)
            other = replay(modules,s,changed,4,4,2,6)
            for a,b in zip(first["updates"],other["updates"]):
                if a["t"] <= 8:
                    assert a["plan"] == b["plan"]
            assert [r for r in first["steps"] if r["t"] < 8] == [r for r in other["steps"] if r["t"] < 8]
            if s == "S0":
                assert all(u["plan"] == first["updates"][0]["plan"] for u in first["updates"])
                assert all(u["C"] == 0 for u in first["updates"][1:])
            records[s] = {"original":first,"mutated_future":other}
        write_json(out / "causality.json",{"original_trace":base.tolist(),"mutated_trace":changed.tolist(),"cut":8,"runs":records})
        return {"mutation_starts_at":8,"decisions_at_4_and_8_unchanged":True,"S0_frozen":True}
    check("future_perturbation_and_frozen_S0", causality)

    pilot = {}
    def pilot_replays():
        assert cfg["development_seed"] in (0,1,2) and cfg["development_seed"] not in range(100,110)
        for scene,trace in traces.items():
            pilot[scene] = {}
            for s in STRATEGIES:
                result = replay(modules,s,trace,cfg["H"],cfg["R"],cfg["G"],cfg["P"])
                assert len(result["steps"]) == cfg["evaluation_steps"]
                assert result["steps"][0]["t"] == cfg["H"]
                pilot[scene][s] = result["summary"]
                write_json(out / "replay" / (scene+"_"+s+".json"),result)
            emit("PILOT " + scene + " complete (development seed 0)")
        write_json(out / "pilot_summary.json",pilot)
        return {"strategy_runs":sum(len(s) for s in pilot.values()),"formal_seed_runs":0,
                "evaluated_steps_per_run":cfg["evaluation_steps"]}
    check("default_size_forward_replay_development_seed_only", pilot_replays)

    def timings():
        h = traces["fixed"][:cfg["H"]].float()
        raw = {}
        # Separate pure upstream call from adaptation, output validation and evaluation.
        inputs = {"S1":h.mean(0,keepdim=True),"S2":h.unsqueeze(1),
                  "S3":h.mean(0,keepdim=True).repeat(cfg["H"],1).unsqueeze(1)}
        raw["S1"] = lambda:modules["eplb"].rebalance_experts(inputs["S1"],cfg["P"],1,1,cfg["G"])
        for s in ("S2","S3"):
            raw[s] = lambda s=s:modules["deepinfer"].rebalance_experts_global(inputs[s],cfg["P"],cfg["P"]//cfg["G"])
        records = {}
        for s in ("S1","S2","S3"):
            records[s] = {}
            for kind,fn in (("upstream_only",raw[s]),("including_adapter_and_validation",lambda s=s:decide(modules,s,h,cfg["G"],cfg["P"]))):
                for _ in range(cfg["timing_warmups"]):
                    fn()
                seconds = []
                for _ in range(cfg["timing_repeats"]):
                    start = time.perf_counter()
                    fn()
                    seconds.append(time.perf_counter()-start)
                records[s][kind] = {"samples_seconds":seconds,"min_seconds":min(seconds),
                                    "median_seconds":statistics.median(seconds),
                                    "p95_seconds":torch.quantile(torch.tensor(seconds,dtype=torch.float64),.95).item()}
        windows = math.ceil(cfg["evaluation_steps"]/cfg["R"])
        planned_decisions = {"S0":5*10,"S1":5*10*windows,"S2":5*10*windows,"S3":5*10*windows}
        planning_estimate = sum(n*records["S1" if s=="S0" else s]["including_adapter_and_validation"]["median_seconds"] for s,n in planned_decisions.items())
        observed_replay_seconds = sum(v["decision_seconds_including_adapter"] for scene in pilot.values() for v in scene.values())
        record = {"history":h.tolist(),"G":cfg["G"],"P":cfg["P"],"H":cfg["H"],
                  "warmups":cfg["timing_warmups"],"repeats":cfg["timing_repeats"],"results":records,
                  "formal_matrix_planned_not_run":{"strategy_runs":200,"decisions":planned_decisions,
                      "estimated_planning_seconds_from_medians":planning_estimate,
                      "pilot_decision_seconds_times_10":observed_replay_seconds*10,
                      "scope":"CPU planning estimate; excludes generation, imports, evaluation and serialization; not a time guarantee"}}
        write_json(out / "timings.json",record)
        return record["formal_matrix_planned_not_run"]
    check("warm_cpu_timings_and_formal_cost_estimate", timings)

    summary = {"stage":"G0","passed":sum(r["status"]=="pass" for r in results),
               "failed":sum(r["status"]=="fail" for r in results),
               "wall_seconds_excluding_python_torch_startup":time.perf_counter()-started,
               "formal_seeds_run":[],"checks":results}
    write_json(out / "summary.json",summary)
    # Manifest links every archived output to a byte hash, including raw inputs and logs.
    emit(f"G0 complete: {summary['passed']} passed, {summary['failed']} failed")
    log.close()
    manifest = {str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob("*")) if p.is_file()}
    write_json(out / "manifest.json",manifest)
    return 1 if summary["failed"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/g0.json")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
