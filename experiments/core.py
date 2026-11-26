"""Thin adapters and a shared evaluator; upstream algorithms remain unchanged."""

from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]


def verify_sources():
    records = json.loads((ROOT / "third_party/sources.json").read_text())
    for item in records:
        data = (ROOT / item["local_path"]).read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if blob != item["git_blob_sha1"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"Upstream source changed: {item['local_path']}")
    return records


def load_policies():
    verify_sources()
    modules, times = {}, {}
    for name, path in (("eplb", "third_party/eplb/eplb.py"),
                       ("deepinfer", "third_party/deepinfer/policy.py")):
        start = perf_counter()
        spec = importlib.util.spec_from_file_location("g0_" + name, ROOT / path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules[name] = module
        times[name] = perf_counter() - start
    # Loading torch may expose its distributed API; initialization is the relevant check.
    if torch.distributed.is_initialized() or torch.cuda.is_initialized():
        raise RuntimeError("Unexpected distributed/CUDA initialization")
    if any(key == "deepinfer" or key.startswith("deepinfer.") for key in sys.modules):
        raise RuntimeError("Full DeepInfer package was imported")
    return modules, times


def valid_history(history):
    if history.device.type != "cpu" or history.ndim != 2 or min(history.shape) < 1:
        raise ValueError("Expected nonempty CPU history H x E")
    if not torch.isfinite(history).all() or (history < 0).any():
        raise ValueError("Loads must be finite and nonnegative")


@dataclass
class Plan:
    phy2log: torch.Tensor
    log2phy: torch.Tensor
    counts: torch.Tensor
    multiplicity: torch.Tensor

    def as_dict(self):
        return {key: value.tolist() for key, value in vars(self).items()}


def checked_plan(outputs, E, G, P):
    phy, inv, counts = [value.detach().cpu().to(torch.int64) for value in outputs]
    if phy.shape != (1, P) or counts.shape != (1, E) or inv.shape[:2] != (1, E):
        raise ValueError("Incorrect output shape")
    if P < E or G < 1 or P % G or (phy < 0).any() or (phy >= E).any():
        raise ValueError("Invalid resource budget or expert id")
    actual = torch.bincount(phy[0], minlength=E)
    if not torch.equal(actual, counts[0]) or (actual < 1).any():
        raise ValueError("Missing expert or incorrect replica counts")
    seen = []
    for expert in range(E):
        slots = inv[0, expert]
        if (slots < -1).any():
            raise ValueError("Invalid padding sentinel")
        slots = slots[slots >= 0]
        if slots.numel() != actual[expert] or (slots >= P).any():
            raise ValueError("Incorrect inverse map length/range")
        if not torch.equal(phy[0, slots], torch.full_like(slots, expert)):
            raise ValueError("Inverse map does not match forward map")
        seen.extend(slots.tolist())
    if sorted(seen) != list(range(P)):
        raise ValueError("Inverse map does not cover physical slots exactly once")
    m = torch.stack([torch.bincount(row, minlength=E) for row in phy[0].reshape(G, P // G)])
    if not torch.equal(m.sum(0), actual) or not (m.sum(1) == P // G).all():
        raise ValueError("Capacity/count mismatch")
    return Plan(phy, inv, counts, m)


def decide(modules, strategy, history, G, P, previous=None):
    valid_history(history)
    E = history.shape[1]
    if G < 1 or P < E or P % G:
        raise ValueError("P >= E and P divisible by positive G required")
    if strategy not in ("S0", "S1", "S2", "S3"):
        raise ValueError("Unknown strategy")
    if strategy == "S0" and previous is not None:
        return previous
    if not history.any():
        if previous is None:
            raise ValueError("All-zero initialization requires a previous valid plan")
        return previous
    h = history.to(torch.float32)
    if strategy in ("S0", "S1"):
        out = modules["eplb"].rebalance_experts(h.mean(0, keepdim=True), P, 1, 1, G)
    else:
        if strategy == "S3":
            h = h.mean(0, keepdim=True).repeat(h.shape[0], 1)
        out = modules["deepinfer"].rebalance_experts_global(h.unsqueeze(1), P, P // G)
    return checked_plan(out, E, G, P)


def evaluate(history, plan):
    valid_history(history)
    x = history.to(torch.float64)
    m = plan.multiplicity.to(torch.float64)
    loads = (x / plan.counts[0]) @ m.T
    totals = x.sum(1)
    if not torch.allclose(loads.sum(1), totals, atol=1e-9, rtol=1e-12):
        raise AssertionError("Load conservation failed")
    B = torch.full_like(totals, torch.nan)
    active = totals > 0
    B[active] = m.shape[0] * loads[active].max(1).values / totals[active]
    if (B[active] < 1 - 1e-12).any() or (B[active] > m.shape[0] + 1e-12).any():
        raise AssertionError("B outside [1,G]")
    return loads, B


def movement(before, after):
    return (after.multiplicity - before.multiplicity).abs().sum().item() / 2


def generate(config, scenario, seed):
    E, N, k = config["E"], config["N"], config["top_k"]
    if not 1 <= k <= E:
        raise ValueError("top_k must be in [1,E]")
    nsteps = config["H"] + config["evaluation_steps"]
    params = config["generator"]
    width = params["hot_experts"]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    trajectory, active_sets = [], []
    for t in range(nsteps):
        if scenario == "uniform":
            hot = []
        elif scenario == "fixed":
            hot = list(range(width))
        elif scenario == "alternating":
            phase = (params["alternation_phase"] + params["alternation_phase_stride"] * seed) % (2 * params["alternation_period"])
            group = ((t + phase) // params["alternation_period"]) % 2
            hot = list(range(group * width, (group + 1) * width))
        elif scenario == "burst":
            hot = list(range(width)) if params["burst_start"] <= t < params["burst_start"] + params["burst_duration"] else []
        elif scenario == "migration":
            group = int(t >= params["migration_start"])
            hot = list(range(group * width, (group + 1) * width))
        else:
            raise ValueError(scenario)
        weights = torch.full((E,), params["base_weight"], dtype=torch.float64)
        weights[hot] = params["hot_weight"]
        # Sample k DISTINCT experts for each token; counts remain raw assignments.
        routes = torch.multinomial(weights.expand(N, -1), k, replacement=False, generator=gen)
        if k > 1 and (routes.sort(1).values.diff(dim=1) == 0).any():
            raise AssertionError("Repeated expert within a token")
        counts = torch.bincount(routes.flatten(), minlength=E)
        if counts.sum().item() != N * k or counts.max().item() > N:
            raise AssertionError("Invalid token-expert counts")
        trajectory.append(counts)
        active_sets.append(hot)
    return torch.stack(trajectory), active_sets


def replay(modules, strategy, trace, H, R, G, P):
    """Only [t-H,t) is supplied to decide; each plan is held through [t,t+R)."""
    valid_history(trace)
    if H < 1 or R < 1 or len(trace) <= H:
        raise ValueError("Invalid replay windows")
    plan = None
    records, updates = [], []
    for t in range(H, len(trace), R):
        before = plan
        start = perf_counter()
        plan = decide(modules, strategy, trace[t-H:t], G, P, plan)
        elapsed = perf_counter() - start
        changed = None if before is None else movement(before, plan)
        updates.append({"t": t, "history_start": t-H, "history_end_exclusive": t,
                        "apply_end_exclusive": min(t+R, len(trace)),
                        "initialization": before is None, "decision_seconds_including_adapter": elapsed,
                        "C": changed, "C_over_P": None if changed is None else changed/P,
                        "plan": plan.as_dict()})
        loads, B = evaluate(trace[t:t+R], plan)
        for offset in range(len(B)):
            records.append({"t": t+offset, "loads": loads[offset].tolist(),
                            "B": B[offset].item() if torch.isfinite(B[offset]) else None})
    vals = torch.tensor([row["B"] for row in records if row["B"] is not None], dtype=torch.float64)
    summary = {"mean_B": vals.mean().item() if len(vals) else None,
               "p95_B": torch.quantile(vals, .95).item() if len(vals) else None,
               "zero_load_steps": sum(row["B"] is None for row in records),
               "C_total_excluding_initialization": sum(row["C"] or 0 for row in updates),
               "decision_seconds_including_adapter": sum(row["decision_seconds_including_adapter"] for row in updates)}
    return {"strategy": strategy, "summary": summary, "updates": updates, "steps": records}
