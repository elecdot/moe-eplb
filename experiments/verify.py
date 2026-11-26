"""Verify archived bytes and compare deterministic outputs, excluding timings."""

import argparse
import hashlib
import json
from pathlib import Path


def verify(run):
    manifest = json.loads((run / "manifest.json").read_text())
    files = {str(p.relative_to(run)) for p in run.rglob("*") if p.is_file() and p.name != "manifest.json"}
    if files != set(manifest):
        raise AssertionError(f"Manifest file list differs: {run}")
    for name, expected in manifest.items():
        if hashlib.sha256((run/name).read_bytes()).hexdigest() != expected:
            raise AssertionError(f"Artifact hash mismatch: {run/name}")
    summary = json.loads((run/"summary.json").read_text())
    if summary["failed"] or summary["formal_seeds_run"]:
        raise AssertionError("G0 checks failed or formal seeds were run")
    return {"run":str(run),"manifest_files_verified":len(manifest),"checks_passed":summary["passed"]}


def without_times(value):
    if isinstance(value,dict):
        return {k:without_times(v) for k,v in value.items() if k != "decision_seconds_including_adapter"}
    if isinstance(value,list):
        return [without_times(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--compare",type=Path)
    parser.add_argument("--write",type=Path)
    args = parser.parse_args()
    result = {"primary":verify(args.run)}
    if args.compare:
        result["comparison"] = verify(args.compare)
        names = ["official_eplb.json","common.json","uniform_P_equals_E.json", "low_counts.json",
                 "matched_marginals.json","permutations.json","causality.json","pilot_summary.json"]
        names += [str(p.relative_to(args.run)) for folder in ("traces","replay") for p in sorted((args.run/folder).glob("*.json"))]
        for name in names:
            a,b = [without_times(json.loads((root/name).read_text())) for root in (args.run,args.compare)]
            if a != b:
                raise AssertionError(f"Deterministic output differs: {name}")
        a,b = [json.loads((root/"config.json").read_text()) for root in (args.run,args.compare)]
        result["configurations_identical"] = a == b
        result["deterministic_files_identical_excluding_times"] = len(names)
        result["interpretation"] = "Repeated development seed; reproducibility check, not independent statistical evidence"
    if args.write:
        args.write.parent.mkdir(parents=True,exist_ok=True)
        args.write.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
