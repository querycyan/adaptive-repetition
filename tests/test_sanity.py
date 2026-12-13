"""
Fast Self-Contained Sanity & Contract Tests (tests/test_sanity.py)
==================================================================
Runs in <10 seconds on CPU or GPU without writing any permanent files.
Verifies:
  1. All 8 benchmark rules are strict bijections on {0..15}^4.
  2. Disjoint value/entity splits and zero leakage in the candidate pool.
  3. Paired channel-slot schedule invariants (shared bookends & locked channels).
  4. Label-free template clustering recovers 17 pure buckets + zero probe leakage.
  5. Adversarial pool replaces 4 rules with random lookup tables while keeping
     all 17 bucket histograms bit-identical.
  6. Forward/backward pass, adaptive update step, and decay-fork continuity.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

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
    build_adversarial_world_and_pool,
    make_smoke_world_config,
    verify_adversarial_latin_balance,
)
from models import CausalTransformer, TransformerConfig
from samplers import (
    PairedPoolCache,
    WSDProtocol,
    build_paired_channel_schedule,
    build_shared_bookends,
    verify_paired_schedule_invariants,
)
from train import (
    BenchmarkEvaluator,
    GPUPoolStore,
    TrainConfig,
    seed_everything,
    train_online_with_decay_forks,
)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[sanity] Running on device={device}")

    # 1. Bijections, world invariants, and pool zero-leakage
    world = BenchmarkWorld(make_smoke_world_config(0, pool_size=100_000))
    world.verify_all_rules_bijective()
    pool = world.build_pool()
    print("[sanity] PASS 1/6: 8 bijective rules & zero-leakage pool")

    # 2. Paired channel-slot schedule invariants
    proto_a = WSDProtocol(total_steps=20, batch_size=64, warmup_steps=4, body_end_step=16, decay_start_step=18, eval_steps=(20,))
    warm, tail = build_shared_bookends(len(pool["tokens"]), proto_a, seed=123)
    cache = PairedPoolCache(pool, world)
    s_nat = build_paired_channel_schedule(pool, world, warm, tail, proto_a, 0.45, 0.45, 0.10, "raw", 0.0, "raw", cache=cache)
    s_rdb = build_paired_channel_schedule(pool, world, warm, tail, proto_a, 0.45, 0.45, 0.10, "both", 0.0, "raw", cache=cache)
    s_ff = build_paired_channel_schedule(pool, world, warm, tail, proto_a, 0.45, 0.45, 0.10, "both", 0.25, "raw", cache=cache)
    verify_paired_schedule_invariants(s_nat, s_rdb, pool, proto_a, lock_fact=True, lock_comp=True, label="nat vs rdb")
    verify_paired_schedule_invariants(s_rdb, s_ff, pool, proto_a, lock_rule=True, lock_comp=True, label="rdb vs ff")
    print("[sanity] PASS 2/6: paired static channel schedules")

    # 3. Label-free template clustering & zero-exposure probes
    proto_b = replace(proto_a, body_end_step=proto_a.total_steps)
    warm_b, tail_b = build_shared_bookends(len(pool["tokens"]), proto_b, seed=123)
    part = build_anonymous_buckets_and_probes(
        pool["tokens"], pool["loss_mask"], pool["seq_len"],
        n_probe=16, seed=456, exclude_warmup_indices=warm_b,
    )
    audit = audit_buckets_against_pool(part, pool)
    assert audit["all_pure"] and audit["K"] == 17 and audit["n_distinct_true_groups"] == 17
    print("[sanity] PASS 3/6: unlabeled clustering recovered 17/17 pure buckets")

    # 4. Adversarial world Latin balance & bit-identical 17-bucket histograms
    verify_adversarial_latin_balance()
    _, pool_c, pool_a, true_r, rand_r, _ = build_adversarial_world_and_pool(0, pool_size=100_000, smoke=True)
    part_c = build_anonymous_buckets_and_probes(pool_c["tokens"], pool_c["loss_mask"], pool_c["seq_len"], n_probe=16, seed=789, exclude_warmup_indices=warm_b)
    part_a = build_anonymous_buckets_and_probes(pool_a["tokens"], pool_a["loss_mask"], pool_a["seq_len"], n_probe=16, seed=789, exclude_warmup_indices=warm_b)
    assert verify_bit_identical_histograms(part_c, part_a)
    assert len(true_r) == 4 and len(rand_r) == 4
    print("[sanity] PASS 4/6: adversarial bit-identical histograms verified")

    # 5. Model parameter counts
    m800 = CausalTransformer(TransformerConfig.from_tier("800K")).count_parameters()
    m3m = CausalTransformer(TransformerConfig.from_tier("3M")).count_parameters()
    assert 790_000 <= m800 <= 830_000 and 3_100_000 <= m3m <= 3_300_000
    print(f"[sanity] PASS 5/6: model sizes 800K={m800:,}, 3M={m3m:,}")

    # 6. End-to-end adaptive training + decay forks + exact evaluation
    store = GPUPoolStore(pool["tokens"], pool["loss_mask"], device=device)
    evaluator = BenchmarkEvaluator(world, device=device, eval_batch_size=1024)
    seed_everything(42)
    model = CausalTransformer(TransformerConfig.from_tier("800K"))
    tcfg = TrainConfig.for_tier(
        "800K", total_steps=proto_b.total_steps, batch_size=proto_b.batch_size,
        warmup_frac=proto_b.warmup_steps / proto_b.total_steps,
        decay_start_frac=proto_b.decay_start_step / proto_b.total_steps,
        eval_steps=(proto_b.decay_start_step, proto_b.total_steps), seed=42,
    )
    acfg = AdaptiveConfig(t_base=proto_b.warmup_steps, update_steps=make_update_steps(proto_b, delta_t=4, first_update_step=8))
    sampler = AdaptiveSampler(part, store, proto_b, warm_b, tail_b, acfg, sampler_seed=99, device=device, use_bf16=tcfg.use_bf16)
    forks = train_online_with_decay_forks(model, sampler, tcfg, device, eval_fn=lambda m, _s: evaluator.evaluate(m))
    for mode, res in forks.items():
        res["sampler"].assert_zero_probe_exposure(proto_b.total_steps)
        ev = res["eval_history"][proto_b.total_steps]
        assert np.isfinite(ev["comp_transfer_em"]) and np.isfinite(ev["ood_overconfidence"])
    assert np.array_equal(
        forks["none"]["sampled_schedule"][: proto_b.decay_start_step],
        forks["switch"]["sampled_schedule"][: proto_b.decay_start_step],
    )
    print("[sanity] PASS 6/6: adaptive training, decay forks, and zero-exposure probe checks")
    print("[sanity] ALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
