"""
Unified Experiment Runner (scripts/run_experiments.py)
======================================================
Clean, resumable entry point reproducing all 6 quantified experiments in the
Technical Note:

  1. static_laws       : Protocol A static reweighting table & capacity scaling
                         (Table 1, Fig. 1a, Fig. 2b; 800K & 3M, 8 worlds)
  2. comp_sweep        : Protocol A compositional share inverted-U sweep
                         (Fig. 2a, Fig. 2b; 10/24/40/70%, 800K & 3M, 8 worlds)
  3. long_horizon      : Protocol A 4x-horizon (8,000-step) persistence check
                         (Section 2; 3M, 4 worlds)
  4. online_main       : Protocol B main comparison + step-1800 decay annealing
                         (Table 2, Fig. 1b, Fig. 3a; 3M, 8 worlds)
  5. start_convergence : Protocol B initialization invariance (0.35 / 0.50 / 0.65)
                         (Fig. 3b; 3M, 8 worlds)
  6. true_vs_random    : Protocol B adversarial test: 4 true rules vs 4 random
                         lookup tables with bit-identical histograms
                         (Fig. 4; 3M, 8 worlds)

Examples:
  python scripts/run_experiments.py --exp static_laws --smoke
  python scripts/run_experiments.py --exp online_main --worlds 0 --resume
  python scripts/run_experiments.py --exp all --resume
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from adaptive_sampler import (
    AdaptiveConfig,
    AdaptiveSampler,
    audit_buckets_against_pool,
    build_anonymous_buckets_and_probes,
    make_update_steps,
    verify_bit_identical_histograms,
)
from env import (
    BenchmarkWorld,
    EVAL_WORLD_SEED_OFFSET,
    NUM_RULES,
    build_adversarial_world_and_pool,
    compute_exact_seq_counts,
    make_eval_world_config,
    make_smoke_world_config,
    verify_adversarial_latin_balance,
)
from models import CausalTransformer, TransformerConfig
from samplers import (
    PairedPoolCache,
    STANDARD_EVAL_STEPS,
    WSDProtocol,
    build_paired_channel_schedule,
    build_shared_bookends,
    build_weighted_schedule,
    compute_schedule_hashes,
    sha256_array,
    verify_paired_schedule_invariants,
    weights_softdedup,
)
from train import (
    AdversarialEvaluator,
    BenchmarkEvaluator,
    GPUPoolStore,
    TrainConfig,
    seed_everything,
    train_model,
    train_online_with_decay_forks,
)


TIER_INDEX: Dict[str, int] = {"800K": 2, "3M": 3}
SOFTDEDUP_TEMP = 0.35
ADAPTIVE_LAM = 0.20
ADAPTIVE_TAU_GAMMA = 200.0
N_PROBE = 64

ALL_EXPERIMENTS = (
    "static_laws",
    "comp_sweep",
    "long_horizon",
    "online_main",
    "start_convergence",
    "true_vs_random",
)


# =============================================================================
# Helpers
# =============================================================================

def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not JSON serializable: {type(obj).__name__}")


def atomic_write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def load_or_init(path: Path, resume: bool, default_payload: Dict) -> Dict:
    if resume and path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default_payload


def cleanup_gpu(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def paired_seed_bundle(world_id: int, tier: str, group_offset: int, base_offset: int = 960_000) -> Dict[str, int]:
    base = base_offset + world_id * 1000 + TIER_INDEX[tier] * 100 + group_offset
    return {
        "slot_seed": base + 0,
        "fact_seed": base + 1,
        "rule_id_seed": base + 2,
        "rule_rec_seed": base + 3,
        "comp_rule_seed": base + 4,
        "comp_ent_seed": base + 5,
    }


def make_protocol(smoke: bool, continuation: bool = False, long_horizon: bool = False) -> Tuple[WSDProtocol, Tuple[int, ...]]:
    if long_horizon:
        if smoke:
            p = WSDProtocol(total_steps=60, batch_size=256, warmup_steps=6, body_end_step=50, decay_start_step=54, eval_steps=(6, 20, 50, 54, 60))
            return p, (6, 20, 50, 54, 60)
        p = WSDProtocol(total_steps=8000, batch_size=256, warmup_steps=240, body_end_step=6800, decay_start_step=7200, eval_steps=(6800, 7200, 8000))
        return p, (240, 500, 1000, 2000, 3500, 5000, 6800, 7200, 8000)
    if smoke:
        p = WSDProtocol(total_steps=40, batch_size=256, warmup_steps=6, body_end_step=30, decay_start_step=34, eval_steps=(20, 30, 34, 40))
        evals = (20, 30, 34, 40)
    else:
        p = WSDProtocol()
        evals = STANDARD_EVAL_STEPS
    if continuation:
        p = replace(p, body_end_step=p.total_steps)
    return p, evals


def check_finite(eval_history: Dict[int, Dict], loss_log: List[Tuple[int, float]], label: str) -> None:
    for step, lv in loss_log:
        assert math.isfinite(lv), f"[{label}] Non-finite loss at step {step}"
    for step, ev in eval_history.items():
        for key in ("comp_transfer_em", "ood_overconfidence"):
            assert math.isfinite(ev[key]), f"[{label}] Non-finite {key} at step {step}"


def run_static_arm(
    schedule: np.ndarray,
    pool_store: GPUPoolStore,
    evaluator: BenchmarkEvaluator,
    tier: str,
    protocol: WSDProtocol,
    eval_steps: Tuple[int, ...],
    model_seed: int,
    device: torch.device,
) -> Dict:
    seed_everything(model_seed)
    model = CausalTransformer(TransformerConfig.from_tier(tier))
    tcfg = TrainConfig.for_tier(
        tier,
        total_steps=protocol.total_steps,
        batch_size=protocol.batch_size,
        warmup_frac=float(protocol.warmup_steps) / float(protocol.total_steps),
        decay_start_frac=float(protocol.decay_start_step) / float(protocol.total_steps),
        eval_steps=eval_steps,
        seed=model_seed,
    )
    out = train_model(
        model=model,
        batch_fn=lambda step: pool_store.gather(schedule[step]),
        cfg=tcfg,
        device=device,
        eval_fn=lambda m, _s: evaluator.evaluate(m),
    )
    del model
    cleanup_gpu(device)
    return out


# =============================================================================
# Experiment 1: Protocol A Static Reweighting Laws (Table 1, Fig. 1a, Fig. 2b)
# =============================================================================

STATIC_LAWS_SPECS = [
    {"arm": "natural",         "kind": "paired", "group_offset": 10, "rule_mass": 0.45, "fact_mass": 0.45, "comp_mass": 0.10, "rule_mode": "raw",  "fact_beta": 0.00, "comp_mode": "raw"},
    {"arm": "rule_dedup_bal",  "kind": "paired", "group_offset": 10, "rule_mass": 0.45, "fact_mass": 0.45, "comp_mass": 0.10, "rule_mode": "both", "fact_beta": 0.00, "comp_mode": "raw"},
    {"arm": "fact_flat_075",   "kind": "paired", "group_offset": 10, "rule_mass": 0.45, "fact_mass": 0.45, "comp_mass": 0.10, "rule_mode": "both", "fact_beta": 0.25, "comp_mode": "raw"},
    {"arm": "freq_soft_dedup", "kind": "softdedup", "seed_offset": 21},
]


def run_static_laws(out_dir: Path, worlds: List[int], tiers: List[str], device: torch.device, resume: bool, smoke: bool) -> None:
    out_path = out_dir / "static_laws.json"
    protocol, eval_steps = make_protocol(smoke=smoke, continuation=False)
    pool_size = 100_000 if smoke else 1_000_000

    payload = load_or_init(out_path, resume, {
        "meta": {"experiment": "static_laws", "protocol": "A_shared_natural_tail", "smoke": smoke, "worlds": worlds, "tiers": tiers},
        "runs": {},
    })

    for w in worlds:
        pending = [(t, s) for t in tiers for s in STATIC_LAWS_SPECS if f"w{w}_{t}_{s['arm']}" not in payload["runs"]]
        if not pending:
            print(f"[static_laws] SKIP w{w} (all done)", flush=True)
            continue

        wcfg = make_smoke_world_config(0, pool_size=pool_size) if smoke else make_eval_world_config(w, pool_size=pool_size)
        world = BenchmarkWorld(wcfg)
        pool = world.build_pool()
        cache = PairedPoolCache(pool, world)
        bookend_seed = 950_000 + w * 100
        warm, tail = build_shared_bookends(len(pool["tokens"]), protocol, seed=bookend_seed)
        w_sd = weights_softdedup(compute_exact_seq_counts(pool).astype(np.float64), temperature=SOFTDEDUP_TEMP)

        store = GPUPoolStore(pool["tokens"], pool["loss_mask"], device=device)
        evaluator = BenchmarkEvaluator(world, device=device)

        for tier in tiers:
            model_seed = 900_000 + w * 100 + TIER_INDEX[tier] * 10
            scheds: Dict[str, np.ndarray] = {}
            for spec in STATIC_LAWS_SPECS:
                if spec["kind"] == "paired":
                    sb = paired_seed_bundle(w, tier, spec["group_offset"])
                    scheds[spec["arm"]] = build_paired_channel_schedule(
                        pool, world, warm, tail, protocol,
                        spec["rule_mass"], spec["fact_mass"], spec["comp_mass"],
                        spec["rule_mode"], spec["fact_beta"], spec["comp_mode"],
                        cache=cache, **sb,
                    )
                else:
                    s_seed = 960_000 + w * 1000 + TIER_INDEX[tier] * 100 + spec["seed_offset"]
                    scheds[spec["arm"]] = build_weighted_schedule(w_sd, warm, tail, protocol, seed=s_seed)

            verify_paired_schedule_invariants(scheds["natural"], scheds["rule_dedup_bal"], pool, protocol, lock_fact=True, lock_comp=True, label="nat vs rule_dedup_bal")
            verify_paired_schedule_invariants(scheds["rule_dedup_bal"], scheds["fact_flat_075"], pool, protocol, lock_rule=True, lock_comp=True, label="rule_dedup_bal vs fact_flat_075")

            for spec in STATIC_LAWS_SPECS:
                arm = spec["arm"]
                rk = f"w{w}_{tier}_{arm}"
                if rk in payload["runs"]:
                    continue
                out = run_static_arm(scheds[arm], store, evaluator, tier, protocol, eval_steps, model_seed, device)
                check_finite(out["eval_history"], out["loss_log"], rk)
                ev_end = out["eval_history"][protocol.total_steps]
                print(
                    f"[static_laws] {rk:<24s} | Acc={ev_end['comp_transfer_em']*100:5.2f}% "
                    f"Overconf={ev_end['ood_overconfidence']:.3f} ({out['wall_total_sec']:.1f}s)",
                    flush=True,
                )
                payload["runs"][rk] = {
                    "world_id": w, "tier": tier, "arm": arm,
                    "model_seed": model_seed, "bookend_seed": bookend_seed,
                    "schedule_hashes": compute_schedule_hashes(scheds[arm], pool, protocol),
                    "eval_history": {str(k): v for k, v in out["eval_history"].items()},
                    "wall_sec": round(out["wall_total_sec"], 2),
                }
                atomic_write_json(out_path, payload)

        del store, evaluator, pool, world, cache
        cleanup_gpu(device)


# =============================================================================
# Experiment 2: Protocol A Compositional Share Inverted-U Sweep (Fig. 2a, 2b)
# =============================================================================

COMP_SWEEP_SPECS = [
    {"arm": "rule_bal_10", "group_offset": 10, "rule_mass": 0.45, "fact_mass": 0.45, "comp_mass": 0.10},
    {"arm": "rule_bal_24", "group_offset": 30, "rule_mass": 0.44, "fact_mass": 0.32, "comp_mass": 0.24},
    {"arm": "rule_bal_40", "group_offset": 40, "rule_mass": 0.34, "fact_mass": 0.26, "comp_mass": 0.40},
    {"arm": "rule_bal_70", "group_offset": 45, "rule_mass": 0.17, "fact_mass": 0.13, "comp_mass": 0.70},
]


def run_comp_sweep(out_dir: Path, worlds: List[int], tiers: List[str], device: torch.device, resume: bool, smoke: bool) -> None:
    out_path = out_dir / "comp_sweep.json"
    protocol, eval_steps = make_protocol(smoke=smoke, continuation=False)
    pool_size = 100_000 if smoke else 1_000_000

    payload = load_or_init(out_path, resume, {
        "meta": {"experiment": "comp_sweep", "protocol": "A_shared_natural_tail", "smoke": smoke, "worlds": worlds, "tiers": tiers},
        "runs": {},
    })

    for w in worlds:
        pending = [(t, s) for t in tiers for s in COMP_SWEEP_SPECS if f"w{w}_{t}_{s['arm']}" not in payload["runs"]]
        if not pending:
            print(f"[comp_sweep] SKIP w{w} (all done)", flush=True)
            continue

        wcfg = make_smoke_world_config(0, pool_size=pool_size) if smoke else make_eval_world_config(w, pool_size=pool_size)
        world = BenchmarkWorld(wcfg)
        pool = world.build_pool()
        cache = PairedPoolCache(pool, world)
        bookend_seed = 950_000 + w * 100
        warm, tail = build_shared_bookends(len(pool["tokens"]), protocol, seed=bookend_seed)

        store = GPUPoolStore(pool["tokens"], pool["loss_mask"], device=device)
        evaluator = BenchmarkEvaluator(world, device=device)

        for tier in tiers:
            model_seed = 900_000 + w * 100 + TIER_INDEX[tier] * 10
            for spec in COMP_SWEEP_SPECS:
                arm = spec["arm"]
                rk = f"w{w}_{tier}_{arm}"
                if rk in payload["runs"]:
                    continue
                sb = paired_seed_bundle(w, tier, spec["group_offset"])
                sched = build_paired_channel_schedule(
                    pool, world, warm, tail, protocol,
                    spec["rule_mass"], spec["fact_mass"], spec["comp_mass"],
                    rule_mode="both", fact_beta=0.0, comp_mode="rule_bal",
                    cache=cache, **sb,
                )
                out = run_static_arm(sched, store, evaluator, tier, protocol, eval_steps, model_seed, device)
                check_finite(out["eval_history"], out["loss_log"], rk)
                ev_end = out["eval_history"][protocol.total_steps]
                print(
                    f"[comp_sweep] {rk:<22s} | Acc={ev_end['comp_transfer_em']*100:5.2f}% "
                    f"MacroEnt={ev_end['comp_transfer_macro_ent_em']*100:5.2f}% "
                    f"Overconf={ev_end['ood_overconfidence']:.3f} ({out['wall_total_sec']:.1f}s)",
                    flush=True,
                )
                payload["runs"][rk] = {
                    "world_id": w, "tier": tier, "arm": arm,
                    "model_seed": model_seed, "bookend_seed": bookend_seed,
                    "schedule_hashes": compute_schedule_hashes(sched, pool, protocol),
                    "eval_history": {str(k): v for k, v in out["eval_history"].items()},
                    "wall_sec": round(out["wall_total_sec"], 2),
                }
                atomic_write_json(out_path, payload)

        del store, evaluator, pool, world, cache
        cleanup_gpu(device)


# =============================================================================
# Experiment 3: Protocol A 8,000-Step Long-Horizon Persistence (Section 2)
# =============================================================================

def run_long_horizon(out_dir: Path, worlds: List[int], device: torch.device, resume: bool, smoke: bool) -> None:
    out_path = out_dir / "long_horizon.json"
    protocol, eval_steps = make_protocol(smoke=smoke, long_horizon=True)
    pool_size = 100_000 if smoke else 1_000_000
    tier = "3M"
    arms = ("natural", "freq_soft_dedup", "rule_bal_24", "adaptive")
    update_steps = make_update_steps(protocol, delta_t=4 if smoke else 100, first_update_step=10 if smoke else 340)

    payload = load_or_init(out_path, resume, {
        "meta": {"experiment": "long_horizon", "protocol": "A_long_horizon", "total_steps": protocol.total_steps, "smoke": smoke, "worlds": worlds},
        "runs": {},
    })

    for w in worlds:
        if all(f"w{w}_{tier}_{a}" in payload["runs"] for a in arms):
            print(f"[long_horizon] SKIP w{w} (all done)", flush=True)
            continue

        wcfg = make_smoke_world_config(0, pool_size=pool_size) if smoke else make_eval_world_config(w, pool_size=pool_size)
        world = BenchmarkWorld(wcfg)
        pool = world.build_pool()
        cache = PairedPoolCache(pool, world)
        bookend_seed = 950_000 + w * 100
        model_seed = 900_000 + w * 100 + TIER_INDEX[tier] * 10
        probe_seed = 972_000 + w * 100

        warm, tail = build_shared_bookends(len(pool["tokens"]), protocol, seed=bookend_seed)
        w_sd = weights_softdedup(compute_exact_seq_counts(pool).astype(np.float64), temperature=SOFTDEDUP_TEMP)
        part = build_anonymous_buckets_and_probes(
            pool["tokens"], pool["loss_mask"], pool["seq_len"],
            n_probe=N_PROBE, seed=probe_seed, exclude_warmup_indices=warm,
        )
        audit = audit_buckets_against_pool(part, pool)
        assert audit["all_pure"] and audit["K"] == 17

        store = GPUPoolStore(pool["tokens"], pool["loss_mask"], device=device)
        evaluator = BenchmarkEvaluator(world, device=device)

        static_scheds = {
            "natural": build_paired_channel_schedule(
                pool, world, warm, tail, protocol, 0.45, 0.45, 0.10, "raw", 0.0, "raw",
                cache=cache, **paired_seed_bundle(w, tier, 10, base_offset=992_000),
            ),
            "freq_soft_dedup": build_weighted_schedule(
                w_sd, warm, tail, protocol, seed=992_000 + w * 1000 + TIER_INDEX[tier] * 100 + 21,
            ),
            "rule_bal_24": build_paired_channel_schedule(
                pool, world, warm, tail, protocol, 0.44, 0.32, 0.24, "both", 0.0, "rule_bal",
                cache=cache, **paired_seed_bundle(w, tier, 30, base_offset=992_000),
            ),
        }

        for arm in arms:
            rk = f"w{w}_{tier}_{arm}"
            if rk in payload["runs"]:
                continue
            if arm == "adaptive":
                s_seed = 992_000 + w * 1000 + TIER_INDEX[tier] * 100 + 50
                acfg = AdaptiveConfig(t_base=protocol.warmup_steps, update_steps=update_steps, lam=ADAPTIVE_LAM, tau_gamma=ADAPTIVE_TAU_GAMMA)
                seed_everything(model_seed)
                model = CausalTransformer(TransformerConfig.from_tier(tier))
                tcfg = TrainConfig.for_tier(
                    tier, total_steps=protocol.total_steps, batch_size=protocol.batch_size,
                    warmup_frac=float(protocol.warmup_steps) / float(protocol.total_steps),
                    decay_start_frac=float(protocol.decay_start_step) / float(protocol.total_steps),
                    eval_steps=eval_steps, seed=model_seed,
                )
                sampler = AdaptiveSampler(part, store, protocol, warm, tail, acfg, s_seed, device, tcfg.use_bf16)
                out = train_model(model, sampler.batch_fn, tcfg, device, eval_fn=lambda m, _s: evaluator.evaluate(m), step_callback=sampler.step_callback)
                assert len(sampler.trajectory) == 1 + len(update_steps)
                traj = sampler.trajectory
                del model, sampler
                cleanup_gpu(device)
            else:
                out = run_static_arm(static_scheds[arm], store, evaluator, tier, protocol, eval_steps, model_seed, device)
                traj = []

            check_finite(out["eval_history"], out["loss_log"], rk)
            ev_end = out["eval_history"][protocol.total_steps]
            print(
                f"[long_horizon] {rk:<24s} | Acc={ev_end['comp_transfer_em']*100:5.2f}% "
                f"Overconf={ev_end['ood_overconfidence']:.3f} ({out['wall_total_sec']:.1f}s)",
                flush=True,
            )
            payload["runs"][rk] = {
                "world_id": w, "tier": tier, "arm": arm,
                "eval_history": {str(k): v for k, v in out["eval_history"].items()},
                "trajectory": traj,
                "wall_sec": round(out["wall_total_sec"], 2),
            }
            atomic_write_json(out_path, payload)

        del store, evaluator, pool, world, cache, part
        cleanup_gpu(device)


# =============================================================================
# Experiment 4: Protocol B Online Main + Decay Annealing (Table 2, Fig. 1b, 3a)
# =============================================================================

ONLINE_STATIC_SPECS = [
    {"arm": "natural",         "kind": "paired", "group_offset": 10, "rule_mass": 0.45, "fact_mass": 0.45, "comp_mass": 0.10, "rule_mode": "raw",  "fact_beta": 0.0, "comp_mode": "raw"},
    {"arm": "freq_soft_dedup", "kind": "softdedup", "seed_offset": 21},
    {"arm": "rule_bal_24",     "kind": "paired", "group_offset": 30, "rule_mass": 0.44, "fact_mass": 0.32, "comp_mass": 0.24, "rule_mode": "both", "fact_beta": 0.0, "comp_mode": "rule_bal"},
    {"arm": "rule_bal_40",     "kind": "paired", "group_offset": 40, "rule_mass": 0.34, "fact_mass": 0.26, "comp_mass": 0.40, "rule_mode": "both", "fact_beta": 0.0, "comp_mode": "rule_bal"},
    {"arm": "rule_dedup_24",   "kind": "paired", "group_offset": 30, "rule_mass": 0.44, "fact_mass": 0.32, "comp_mass": 0.24, "rule_mode": "both", "fact_beta": 0.0, "comp_mode": "rule_dedup"},
]


def run_online_main(out_dir: Path, worlds: List[int], device: torch.device, resume: bool, smoke: bool) -> None:
    out_path = out_dir / "online_main.json"
    protocol, eval_steps = make_protocol(smoke=smoke, continuation=True)
    pool_size = 100_000 if smoke else 1_000_000
    tier = "3M"
    dt = 2 if smoke else 25
    first_upd = 10 if smoke else 100
    update_steps = make_update_steps(protocol, delta_t=dt, first_update_step=first_upd)
    all_arms = [s["arm"] for s in ONLINE_STATIC_SPECS] + ["fixed_0.50", "adaptive", "adaptive_switch", "adaptive_lr_ramp"]

    payload = load_or_init(out_path, resume, {
        "meta": {"experiment": "online_main", "protocol": "B_continuation", "delta_t": dt, "smoke": smoke, "worlds": worlds, "bucket_audits": {}},
        "runs": {},
    })

    for w in worlds:
        if all(f"w{w}_{tier}_{a}" in payload["runs"] for a in all_arms):
            print(f"[online_main] SKIP w{w} (all done)", flush=True)
            continue

        wcfg = make_smoke_world_config(0, pool_size=pool_size) if smoke else make_eval_world_config(w, pool_size=pool_size)
        world = BenchmarkWorld(wcfg)
        pool = world.build_pool()
        cache = PairedPoolCache(pool, world)

        model_seed = 900_030 + w * 100
        bookend_seed = 950_000 + w * 100
        probe_seed = 970_000 + w * 100
        online_seed = 960_350 + w * 1000

        warm, tail = build_shared_bookends(len(pool["tokens"]), protocol, seed=bookend_seed)
        assert len(tail) == 0
        w_sd = weights_softdedup(compute_exact_seq_counts(pool).astype(np.float64), temperature=SOFTDEDUP_TEMP)
        part = build_anonymous_buckets_and_probes(
            pool["tokens"], pool["loss_mask"], pool["seq_len"],
            n_probe=N_PROBE, seed=probe_seed, exclude_warmup_indices=warm,
        )
        audit = audit_buckets_against_pool(part, pool)
        assert audit["all_pure"] and audit["K"] == 17
        payload["meta"]["bucket_audits"][f"w{w}"] = audit

        store = GPUPoolStore(pool["tokens"], pool["loss_mask"], device=device)
        evaluator = BenchmarkEvaluator(world, device=device)

        # 1. Static baselines under Protocol B
        for spec in ONLINE_STATIC_SPECS:
            arm = spec["arm"]
            rk = f"w{w}_{tier}_{arm}"
            if rk in payload["runs"]:
                continue
            if spec["kind"] == "paired":
                sb = paired_seed_bundle(w, tier, spec["group_offset"])
                sched = build_paired_channel_schedule(
                    pool, world, warm, tail, protocol,
                    spec["rule_mass"], spec["fact_mass"], spec["comp_mass"],
                    spec["rule_mode"], spec["fact_beta"], spec["comp_mode"],
                    cache=cache, **sb,
                )
            else:
                sched = build_weighted_schedule(w_sd, warm, tail, protocol, seed=960_300 + w * 1000 + spec["seed_offset"])

            out = run_static_arm(sched, store, evaluator, tier, protocol, eval_steps, model_seed, device)
            check_finite(out["eval_history"], out["loss_log"], rk)
            ev_end = out["eval_history"][protocol.total_steps]
            print(
                f"[online_main] {rk:<24s} | Acc={ev_end['comp_transfer_em']*100:5.2f}% "
                f"Overconf={ev_end['ood_overconfidence']:.3f} ({out['wall_total_sec']:.1f}s)",
                flush=True,
            )
            payload["runs"][rk] = {
                "world_id": w, "tier": tier, "arm": arm,
                "eval_history": {str(k): v for k, v in out["eval_history"].items()},
                "wall_sec": round(out["wall_total_sec"], 2),
            }
            atomic_write_json(out_path, payload)

        # 2. Fixed exponent gamma = 0.50
        rk_fix = f"w{w}_{tier}_fixed_0.50"
        if rk_fix not in payload["runs"]:
            acfg_fix = AdaptiveConfig(t_base=protocol.warmup_steps, update_steps=(), lam=ADAPTIVE_LAM, tau_gamma=ADAPTIVE_TAU_GAMMA)
            seed_everything(model_seed)
            model = CausalTransformer(TransformerConfig.from_tier(tier))
            tcfg = TrainConfig.for_tier(
                tier, total_steps=protocol.total_steps, batch_size=protocol.batch_size,
                warmup_frac=float(protocol.warmup_steps) / float(protocol.total_steps),
                decay_start_frac=float(protocol.decay_start_step) / float(protocol.total_steps),
                eval_steps=eval_steps, seed=model_seed,
            )
            sampler = AdaptiveSampler(part, store, protocol, warm, tail, acfg_fix, online_seed, device, tcfg.use_bf16)
            out = train_model(model, sampler.batch_fn, tcfg, device, eval_fn=lambda m, _s: evaluator.evaluate(m), step_callback=sampler.step_callback)
            sampler.assert_zero_probe_exposure(protocol.total_steps)
            check_finite(out["eval_history"], out["loss_log"], rk_fix)
            ev_end = out["eval_history"][protocol.total_steps]
            print(
                f"[online_main] {rk_fix:<24s} | Acc={ev_end['comp_transfer_em']*100:5.2f}% "
                f"Overconf={ev_end['ood_overconfidence']:.3f} ({out['wall_total_sec']:.1f}s)",
                flush=True,
            )
            payload["runs"][rk_fix] = {
                "world_id": w, "tier": tier, "arm": "fixed_0.50",
                "first_sha256": sha256_array(sampler.sampled_schedule[:first_upd]),
                "eval_history": {str(k): v for k, v in out["eval_history"].items()},
                "trajectory": sampler.trajectory,
                "wall_sec": round(out["wall_total_sec"], 2),
            }
            atomic_write_json(out_path, payload)
            del model, sampler
            cleanup_gpu(device)

        # 3. Adaptive (dt=25) + paired step-1800 decay forks (switch & lr_ramp)
        fork_arms = (("none", "adaptive"), ("switch", "adaptive_switch"), ("lr_ramp", "adaptive_lr_ramp"))
        if any(f"w{w}_{tier}_{arm}" not in payload["runs"] for _, arm in fork_arms):
            acfg = AdaptiveConfig(t_base=protocol.warmup_steps, update_steps=update_steps, lam=ADAPTIVE_LAM, tau_gamma=ADAPTIVE_TAU_GAMMA)
            seed_everything(model_seed)
            model = CausalTransformer(TransformerConfig.from_tier(tier))
            tcfg = TrainConfig.for_tier(
                tier, total_steps=protocol.total_steps, batch_size=protocol.batch_size,
                warmup_frac=float(protocol.warmup_steps) / float(protocol.total_steps),
                decay_start_frac=float(protocol.decay_start_step) / float(protocol.total_steps),
                eval_steps=eval_steps, seed=model_seed,
            )
            sampler = AdaptiveSampler(part, store, protocol, warm, tail, acfg, online_seed, device, tcfg.use_bf16)
            forks = train_online_with_decay_forks(
                model, sampler, tcfg, device,
                eval_fn=lambda m, _s: evaluator.evaluate(m),
                decay_modes=("none", "switch", "lr_ramp"),
            )
            for mode, arm in fork_arms:
                rk = f"w{w}_{tier}_{arm}"
                res = forks[mode]
                res["sampler"].assert_zero_probe_exposure(protocol.total_steps)
                check_finite(res["eval_history"], res["loss_log"], rk)
                ev_end = res["eval_history"][protocol.total_steps]
                print(
                    f"[online_main] {rk:<24s} | Acc={ev_end['comp_transfer_em']*100:5.2f}% "
                    f"Overconf={ev_end['ood_overconfidence']:.3f}",
                    flush=True,
                )
                payload["runs"][rk] = {
                    "world_id": w, "tier": tier, "arm": arm,
                    "first_sha256": sha256_array(res["sampled_schedule"][:first_upd]),
                    "eval_history": {str(k): v for k, v in res["eval_history"].items()},
                    "trajectory": res["trajectory"],
                }
            atomic_write_json(out_path, payload)
            del model, sampler, forks
            cleanup_gpu(device)

        del store, evaluator, pool, world, cache, part
        cleanup_gpu(device)


# =============================================================================
# Experiment 5: Protocol B Initialization Invariance (Fig. 3b)
# =============================================================================

def run_start_convergence(out_dir: Path, worlds: List[int], device: torch.device, resume: bool, smoke: bool) -> None:
    out_path = out_dir / "start_convergence.json"
    protocol, eval_steps = make_protocol(smoke=smoke, continuation=True)
    pool_size = 100_000 if smoke else 1_000_000
    tier = "3M"
    dt = 2 if smoke else 25
    first_upd = 10 if smoke else 100
    update_steps = make_update_steps(protocol, delta_t=dt, first_update_step=first_upd)
    starts = (0.35, 0.50, 0.65)
    kinds = ("fixed", "adaptive")

    payload = load_or_init(out_path, resume, {
        "meta": {"experiment": "start_convergence", "protocol": "B_continuation", "delta_t": dt, "starts": list(starts), "smoke": smoke, "worlds": worlds, "bucket_audits": {}},
        "runs": {},
    })

    for w in worlds:
        if all(f"w{w}_{tier}_{k}_{g:.2f}" in payload["runs"] for k in kinds for g in starts):
            print(f"[start_convergence] SKIP w{w} (all done)", flush=True)
            continue

        wcfg = make_smoke_world_config(0, pool_size=pool_size) if smoke else make_eval_world_config(w, pool_size=pool_size)
        world = BenchmarkWorld(wcfg)
        pool = world.build_pool()

        model_seed = 900_030 + w * 100
        bookend_seed = 950_000 + w * 100
        probe_seed = 970_000 + w * 100
        online_seed = 960_350 + w * 1000

        warm, tail = build_shared_bookends(len(pool["tokens"]), protocol, seed=bookend_seed)
        part = build_anonymous_buckets_and_probes(
            pool["tokens"], pool["loss_mask"], pool["seq_len"],
            n_probe=N_PROBE, seed=probe_seed, exclude_warmup_indices=warm,
        )
        audit = audit_buckets_against_pool(part, pool)
        assert audit["all_pure"] and audit["K"] == 17
        payload["meta"]["bucket_audits"][f"w{w}"] = audit

        store = GPUPoolStore(pool["tokens"], pool["loss_mask"], device=device)
        evaluator = BenchmarkEvaluator(world, device=device)

        for kind in kinds:
            u_steps = () if kind == "fixed" else update_steps
            for g0 in starts:
                arm = f"{kind}_{g0:.2f}"
                rk = f"w{w}_{tier}_{arm}"
                if rk in payload["runs"]:
                    continue
                acfg = AdaptiveConfig(
                    t_base=protocol.warmup_steps, update_steps=u_steps,
                    lam=ADAPTIVE_LAM, tau_gamma=ADAPTIVE_TAU_GAMMA, gamma_prior=0.50,
                )
                init_vec = [g0] * part.K
                seed_everything(model_seed)
                model = CausalTransformer(TransformerConfig.from_tier(tier))
                tcfg = TrainConfig.for_tier(
                    tier, total_steps=protocol.total_steps, batch_size=protocol.batch_size,
                    warmup_frac=float(protocol.warmup_steps) / float(protocol.total_steps),
                    decay_start_frac=float(protocol.decay_start_step) / float(protocol.total_steps),
                    eval_steps=eval_steps, seed=model_seed,
                )
                sampler = AdaptiveSampler(
                    part, store, protocol, warm, tail, acfg, online_seed, device, tcfg.use_bf16,
                    init_gamma_per_bucket=init_vec,
                )
                out = train_model(model, sampler.batch_fn, tcfg, device, eval_fn=lambda m, _s: evaluator.evaluate(m), step_callback=sampler.step_callback)
                sampler.assert_zero_probe_exposure(protocol.total_steps)
                check_finite(out["eval_history"], out["loss_log"], rk)
                ev_end = out["eval_history"][protocol.total_steps]
                print(
                    f"[start_convergence] {rk:<24s} | Acc={ev_end['comp_transfer_em']*100:5.2f}% "
                    f"Overconf={ev_end['ood_overconfidence']:.3f} ({out['wall_total_sec']:.1f}s)",
                    flush=True,
                )
                payload["runs"][rk] = {
                    "world_id": w, "tier": tier, "arm": arm, "gamma_start": g0,
                    "first_sha256": sha256_array(sampler.sampled_schedule[:first_upd]),
                    "eval_history": {str(k): v for k, v in out["eval_history"].items()},
                    "trajectory": sampler.trajectory,
                    "wall_sec": round(out["wall_total_sec"], 2),
                }
                atomic_write_json(out_path, payload)
                del model, sampler
                cleanup_gpu(device)

        del store, evaluator, pool, world, part
        cleanup_gpu(device)


# =============================================================================
# Experiment 6: Protocol B Adversarial True vs Random Lookup Rules (Fig. 4)
# =============================================================================

def run_true_vs_random(out_dir: Path, worlds: List[int], device: torch.device, resume: bool, smoke: bool) -> None:
    verify_adversarial_latin_balance()
    out_path = out_dir / "true_vs_random.json"
    protocol, eval_steps = make_protocol(smoke=smoke, continuation=True)
    pool_size = 100_000 if smoke else 1_000_000
    tier = "3M"
    dt = 2 if smoke else 25
    first_upd = 10 if smoke else 100
    update_steps = make_update_steps(protocol, delta_t=dt, first_update_step=first_upd)
    arms_all = ("fixed_0.50", "uniform_rule_dedup", "adaptive", "adaptive_switch")

    payload = load_or_init(out_path, resume, {
        "meta": {"experiment": "true_vs_random", "protocol": "B_continuation", "delta_t": dt, "smoke": smoke, "worlds": worlds, "world_info": {}},
        "runs": {},
    })

    for w in worlds:
        if all(f"w{w}_{tier}_{a}" in payload["runs"] for a in arms_all):
            print(f"[true_vs_random] SKIP w{w} (all done)", flush=True)
            continue

        world, pool_clean, pool_adv, true_rules, random_rules, perms = build_adversarial_world_and_pool(
            world_id=w, pool_size=pool_size, smoke=smoke,
        )
        model_seed = 900_030 + w * 100
        bookend_seed = 950_000 + w * 100
        probe_seed = 978_000 + w * 100
        online_seed = 988_050 + w * 1000

        warm, tail = build_shared_bookends(len(pool_adv["tokens"]), protocol, seed=bookend_seed)
        part_clean = build_anonymous_buckets_and_probes(
            pool_clean["tokens"], pool_clean["loss_mask"], pool_clean["seq_len"],
            n_probe=N_PROBE, seed=probe_seed, exclude_warmup_indices=warm,
        )
        part_adv = build_anonymous_buckets_and_probes(
            pool_adv["tokens"], pool_adv["loss_mask"], pool_adv["seq_len"],
            n_probe=N_PROBE, seed=probe_seed, exclude_warmup_indices=warm,
        )
        assert verify_bit_identical_histograms(part_clean, part_adv)
        del part_clean, pool_clean

        audit = audit_buckets_against_pool(part_adv, pool_adv)
        assert audit["all_pure"] and audit["K"] == 17
        for pb in audit["per_bucket"]:
            pb["is_random_rule"] = bool(pb["rule_id"] in random_rules)

        # Rule-shape uniform deduplication baseline (1.0 facts, 0.0 rule-shaped, 0.5 comp)
        uniform_dedup_gammas = [
            1.0 if b.shape == (10, 4) else (0.0 if b.shape == (13, 4) else 0.5)
            for b in part_adv.buckets
        ]
        assert sum(1 for g in uniform_dedup_gammas if g == 0.0) == NUM_RULES

        payload["meta"]["world_info"][f"w{w}"] = {
            "world_id": w,
            "true_rules": true_rules,
            "random_rules": random_rules,
            "bit_identical_histograms": True,
            "bucket_audit": audit,
        }

        store = GPUPoolStore(pool_adv["tokens"], pool_adv["loss_mask"], device=device)
        evaluator = AdversarialEvaluator(world, pool_adv, true_rules, random_rules, perms, device=device)

        tcfg = TrainConfig.for_tier(
            tier, total_steps=protocol.total_steps, batch_size=protocol.batch_size,
            warmup_frac=float(protocol.warmup_steps) / float(protocol.total_steps),
            decay_start_frac=float(protocol.decay_start_step) / float(protocol.total_steps),
            eval_steps=eval_steps, seed=model_seed,
        )

        # 1. Fixed exponent 0.50 & Uniform rule deduplication
        for arm, init_g, s_seed in (
            ("fixed_0.50", None, online_seed),
            ("uniform_rule_dedup", uniform_dedup_gammas, online_seed + 1),
        ):
            rk = f"w{w}_{tier}_{arm}"
            if rk in payload["runs"]:
                continue
            acfg = AdaptiveConfig(t_base=protocol.warmup_steps, update_steps=(), lam=ADAPTIVE_LAM, tau_gamma=ADAPTIVE_TAU_GAMMA)
            seed_everything(model_seed)
            model = CausalTransformer(TransformerConfig.from_tier(tier))
            sampler = AdaptiveSampler(part_adv, store, protocol, warm, tail, acfg, s_seed, device, tcfg.use_bf16, init_gamma_per_bucket=init_g)
            out = train_model(model, sampler.batch_fn, tcfg, device, eval_fn=lambda m, _s: evaluator.evaluate(m), step_callback=sampler.step_callback)
            sampler.assert_zero_probe_exposure(protocol.total_steps)
            check_finite(out["eval_history"], out["loss_log"], rk)
            ev_end = out["eval_history"][protocol.total_steps]
            print(
                f"[true_vs_random] {rk:<28s} | TrueComp={ev_end['true_comp_transfer_p_em']*100:5.2f}% "
                f"RandHot={ev_end['pseudo_rule_hot192_p_em']*100:5.2f}% FactOverconf={ev_end['ood_overconfidence']:.3f}",
                flush=True,
            )
            payload["runs"][rk] = {
                "world_id": w, "tier": tier, "arm": arm,
                "first_sha256": sha256_array(sampler.sampled_schedule[:first_upd]),
                "eval_history": {str(k): v for k, v in out["eval_history"].items()},
                "trajectory": sampler.trajectory,
            }
            atomic_write_json(out_path, payload)
            del model, sampler
            cleanup_gpu(device)

        # 2. Adaptive (dt=25) + step-1800 decay-switch diagnostic fork
        if f"w{w}_{tier}_adaptive" not in payload["runs"] or f"w{w}_{tier}_adaptive_switch" not in payload["runs"]:
            acfg = AdaptiveConfig(t_base=protocol.warmup_steps, update_steps=update_steps, lam=ADAPTIVE_LAM, tau_gamma=ADAPTIVE_TAU_GAMMA)
            seed_everything(model_seed)
            model = CausalTransformer(TransformerConfig.from_tier(tier))
            sampler = AdaptiveSampler(part_adv, store, protocol, warm, tail, acfg, online_seed, device, tcfg.use_bf16)
            forks = train_online_with_decay_forks(
                model, sampler, tcfg, device,
                eval_fn=lambda m, _s: evaluator.evaluate(m),
                decay_modes=("none", "switch"),
            )
            for mode, arm in (("none", "adaptive"), ("switch", "adaptive_switch")):
                rk = f"w{w}_{tier}_{arm}"
                res = forks[mode]
                res["sampler"].assert_zero_probe_exposure(protocol.total_steps)
                check_finite(res["eval_history"], res["loss_log"], rk)
                ev_end = res["eval_history"][protocol.total_steps]
                print(
                    f"[true_vs_random] {rk:<28s} | TrueComp={ev_end['true_comp_transfer_p_em']*100:5.2f}% "
                    f"RandHot={ev_end['pseudo_rule_hot192_p_em']*100:5.2f}% FactOverconf={ev_end['ood_overconfidence']:.3f}",
                    flush=True,
                )
                payload["runs"][rk] = {
                    "world_id": w, "tier": tier, "arm": arm,
                    "first_sha256": sha256_array(res["sampled_schedule"][:first_upd]),
                    "eval_history": {str(k): v for k, v in res["eval_history"].items()},
                    "trajectory": res["trajectory"],
                }
            atomic_write_json(out_path, payload)
            del model, sampler, forks
            cleanup_gpu(device)

        del store, evaluator, pool_adv, world, part_adv
        cleanup_gpu(device)


# =============================================================================
# CLI
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled repetition & adaptive reweighting experiments.")
    parser.add_argument("--exp", required=True, choices=[*ALL_EXPERIMENTS, "all"], help="Experiment suite to run.")
    parser.add_argument("--worlds", type=int, nargs="+", default=None, help="World IDs (default: 0..7, or 0..3 for long_horizon).")
    parser.add_argument("--tiers", nargs="+", default=["800K", "3M"], choices=["800K", "3M"], help="Model tiers for Protocol A suites.")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "results" / "runs"), help="Output directory for raw run JSONs.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing JSON outputs.")
    parser.add_argument("--smoke", action="store_true", help="Fast end-to-end smoke check (100K pool, 40–60 steps).")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    if args.smoke:
        out_dir = out_dir / "_smoke"
    exps = list(ALL_EXPERIMENTS) if args.exp == "all" else [args.exp]

    t0 = time.perf_counter()
    print(f"Device: {device} | Experiments: {exps} | Smoke: {args.smoke} | Out: {out_dir}", flush=True)

    for exp in exps:
        if args.smoke:
            worlds = [0]
        elif args.worlds is not None:
            worlds = list(args.worlds)
        else:
            worlds = list(range(4)) if exp == "long_horizon" else list(range(8))

        if exp == "static_laws":
            run_static_laws(out_dir, worlds, list(args.tiers), device, args.resume, args.smoke)
        elif exp == "comp_sweep":
            run_comp_sweep(out_dir, worlds, list(args.tiers), device, args.resume, args.smoke)
        elif exp == "long_horizon":
            run_long_horizon(out_dir, worlds, device, args.resume, args.smoke)
        elif exp == "online_main":
            run_online_main(out_dir, worlds, device, args.resume, args.smoke)
        elif exp == "start_convergence":
            run_start_convergence(out_dir, worlds, device, args.resume, args.smoke)
        elif exp == "true_vs_random":
            run_true_vs_random(out_dir, worlds, device, args.resume, args.smoke)

    print(f"Finished {exps} in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
