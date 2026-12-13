"""
Static Sampling Schedules & Training Protocols (samplers.py)
============================================================
Implements pool-strict static sampling schedules under two WSD protocols:
  - Protocol A (shared natural tail): shared natural warmup (steps 0..59),
    policy-specific active body (steps 60..1699), shared natural tail (1700..1999).
  - Protocol B (continuation): shared natural warmup (steps 0..59),
    policy-specific sampling continued through decay (steps 60..1999).

Static policies sharing stream totals use paired per-channel random streams so
unchanged channels draw identical pool indices across compared policies.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Dict, Optional, Tuple

import numpy as np

from env import (
    BenchmarkWorld,
    NUM_RULES,
    STREAM_COMP,
    STREAM_FACT,
    STREAM_RULE,
    compute_softdedup_weights,
)


STANDARD_EVAL_STEPS: Tuple[int, ...] = (200, 500, 900, 1300, 1700, 1800, 2000)


@dataclass(frozen=True)
class WSDProtocol:
    total_steps: int = 2000
    batch_size: int = 256
    warmup_steps: int = 60          # 3% shared natural warmup
    body_end_step: int = 1700       # 1700 for Protocol A; 2000 for Protocol B
    decay_start_step: int = 1800    # 90% LR plateau -> linear decay to 0.1x
    eval_steps: Tuple[int, ...] = STANDARD_EVAL_STEPS

    @property
    def body_steps(self) -> int:
        return self.body_end_step - self.warmup_steps

    @property
    def tail_steps(self) -> int:
        return self.total_steps - self.body_end_step


def sha256_array(arr: np.ndarray) -> str:
    """Short 16-hex SHA-256 digest of a contiguous numpy array for schedule audits."""
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def sample_indices_from_weights(
    weights: np.ndarray,
    n_steps: int,
    batch_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized CDF sampling returning int32 [n_steps, batch_size] pool indices."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    u = rng.random(n_steps * batch_size)
    idx = np.clip(np.searchsorted(cdf, u, side="right"), 0, len(w) - 1).astype(np.int32)
    return idx.reshape(n_steps, batch_size)


def build_shared_bookends(
    pool_size: int,
    protocol: WSDProtocol,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate shared natural-pool warmup [warmup_steps, B] and tail [tail_steps, B]."""
    rng = np.random.default_rng(seed)
    warmup_idx = rng.integers(0, pool_size, size=(protocol.warmup_steps, protocol.batch_size), dtype=np.int32)
    tail_idx = rng.integers(0, pool_size, size=(protocol.tail_steps, protocol.batch_size), dtype=np.int32)
    return warmup_idx, tail_idx


def weights_softdedup(
    commonness: np.ndarray,
    temperature: float = 0.35,
    num_buckets: int = 20,
) -> np.ndarray:
    """Full-pool exact-frequency soft deduplication weights."""
    return compute_softdedup_weights(commonness, temperature=temperature, num_buckets=num_buckets)


def build_weighted_schedule(
    body_weights: np.ndarray,
    warmup_idx: np.ndarray,
    tail_idx: np.ndarray,
    protocol: WSDProtocol,
    seed: int,
) -> np.ndarray:
    """Assemble [warmup | weighted body | tail] schedule of shape [total_steps, batch_size]."""
    rng = np.random.default_rng(seed)
    body_idx = sample_indices_from_weights(body_weights, protocol.body_steps, protocol.batch_size, rng)
    full = np.concatenate([warmup_idx, body_idx, tail_idx], axis=0)
    assert full.shape == (protocol.total_steps, protocol.batch_size)
    return full


class PairedPoolCache:
    """Precomputed per-stream/per-rule pool indices and deduplication CDFs."""

    def __init__(self, pool: Dict[str, np.ndarray], world: BenchmarkWorld):
        st, rids, xints, eids = (
            pool["stream_type"], pool["rule_id"], pool["x_int"], pool["entity_id"]
        )

        self.fact_idx = np.where(st == STREAM_FACT)[0].astype(np.int32)
        _, self._fact_inv_e, self._fact_cnt_e = np.unique(
            eids[self.fact_idx], return_inverse=True, return_counts=True
        )
        self._fact_beta_cdfs: Dict[float, np.ndarray] = {}

        self.rule_idx: list[np.ndarray] = []
        self.rule_dedup_cdf: list[np.ndarray] = []
        self.comp_idx: list[np.ndarray] = []
        self.comp_dedup_cdf: list[np.ndarray] = []

        rule_counts = np.zeros(NUM_RULES, dtype=np.float64)
        comp_counts = np.zeros(NUM_RULES, dtype=np.float64)

        for r in range(NUM_RULES):
            idx_r = np.where((st == STREAM_RULE) & (rids == r))[0].astype(np.int32)
            assert len(idx_r) > 0, f"No RULE records in pool for rule {r}"
            self.rule_idx.append(idx_r)
            rule_counts[r] = float(len(idx_r))
            _, inv_x, cnt_x = np.unique(xints[idx_r], return_inverse=True, return_counts=True)
            w_x = 1.0 / cnt_x[inv_x].astype(np.float64)
            w_x /= w_x.sum()
            cdf_x = np.cumsum(w_x)
            cdf_x[-1] = 1.0
            self.rule_dedup_cdf.append(cdf_x)

            idx_cr = np.where((st == STREAM_COMP) & (rids == r))[0].astype(np.int32)
            assert len(idx_cr) > 0, f"No COMP records in pool for rule {r}"
            self.comp_idx.append(idx_cr)
            comp_counts[r] = float(len(idx_cr))
            _, inv_e, cnt_e = np.unique(eids[idx_cr], return_inverse=True, return_counts=True)
            w_e = 1.0 / cnt_e[inv_e].astype(np.float64)
            w_e /= w_e.sum()
            cdf_e = np.cumsum(w_e)
            cdf_e[-1] = 1.0
            self.comp_dedup_cdf.append(cdf_e)

        self.rule_emp_probs = rule_counts / rule_counts.sum()
        self.rule_world_probs = world.p_rule.astype(np.float64) / float(world.p_rule.sum())
        self.comp_emp_probs = comp_counts / comp_counts.sum()

    def get_fact_beta_cdf(self, fact_beta: float) -> np.ndarray:
        """Per-record weight proportional to c_e^(-fact_beta), so entity mass ~ c_e^(1 - fact_beta)."""
        key = round(float(fact_beta), 8)
        if key not in self._fact_beta_cdfs:
            raw_f = np.power(self._fact_cnt_e[self._fact_inv_e].astype(np.float64), -float(fact_beta))
            raw_f /= raw_f.sum()
            cdf_f = np.cumsum(raw_f)
            cdf_f[-1] = 1.0
            self._fact_beta_cdfs[key] = cdf_f
        return self._fact_beta_cdfs[key]


def build_paired_channel_schedule(
    pool: Dict[str, np.ndarray],
    world: BenchmarkWorld,
    warmup_idx: np.ndarray,
    tail_idx: np.ndarray,
    protocol: WSDProtocol,
    rule_mass: float,
    fact_mass: float,
    comp_mass: float,
    rule_mode: str = "both",
    fact_beta: float = 0.0,
    comp_mode: str = "raw",
    slot_seed: int = 0,
    fact_seed: int = 1,
    rule_id_seed: int = 2,
    rule_rec_seed: int = 3,
    comp_rule_seed: int = 4,
    comp_ent_seed: int = 5,
    cache: Optional[PairedPoolCache] = None,
) -> np.ndarray:
    """
    Build a paired per-channel static schedule:
      - rule_mode in {"raw", "balance", "dedup", "both"}
      - fact_beta in [0.0, 1.0] (gamma_fact = 1 - fact_beta)
      - comp_mode in {"raw", "rule_bal", "rule_dedup"}
    Policies sharing (rule_mass, fact_mass, comp_mass) and seeds share identical
    stream slots and identical draws on every unchanged channel.
    """
    assert abs((rule_mass + fact_mass + comp_mass) - 1.0) < 1e-6
    assert rule_mode in ("raw", "balance", "dedup", "both")
    assert comp_mode in ("raw", "rule_bal", "rule_dedup")
    assert 0.0 <= float(fact_beta) <= 1.0 + 1e-9

    if cache is None:
        cache = PairedPoolCache(pool, world)

    L_body, B = protocol.body_steps, protocol.batch_size
    body_idx = np.empty((L_body, B), dtype=np.int32)

    # 1. Shared stream slots
    rng_slot = np.random.default_rng(slot_seed)
    u_ch = rng_slot.random((L_body, B))
    ch = np.where(
        u_ch < fact_mass,
        STREAM_FACT,
        np.where(u_ch < fact_mass + rule_mass, STREAM_RULE, STREAM_COMP),
    ).astype(np.int8)

    # 2. Fact channel
    f_mask = ch == STREAM_FACT
    n_f = int(f_mask.sum())
    if n_f > 0:
        rng_f = np.random.default_rng(fact_seed)
        u_f = rng_f.random(n_f)
        if abs(float(fact_beta)) < 1e-12:
            loc_f = np.minimum((u_f * len(cache.fact_idx)).astype(np.int64), len(cache.fact_idx) - 1)
        else:
            cdf_f = cache.get_fact_beta_cdf(fact_beta)
            loc_f = np.clip(np.searchsorted(cdf_f, u_f, side="right"), 0, len(cache.fact_idx) - 1)
        body_idx[f_mask] = cache.fact_idx[loc_f]

    # 3. Rule channel
    r_mask = ch == STREAM_RULE
    n_r = int(r_mask.sum())
    if n_r > 0:
        rng_rid = np.random.default_rng(rule_id_seed)
        u_rid = rng_rid.random(n_r)
        if rule_mode == "raw":
            p_r = cache.rule_emp_probs
        elif rule_mode == "dedup":
            p_r = cache.rule_world_probs
        else:
            p_r = np.full(NUM_RULES, 1.0 / float(NUM_RULES), dtype=np.float64)
        r_cdf = np.cumsum(p_r)
        r_cdf[-1] = 1.0
        r_draws = np.clip(np.searchsorted(r_cdf, u_rid, side="right"), 0, NUM_RULES - 1)

        child_ss = np.random.SeedSequence(rule_rec_seed).spawn(NUM_RULES)
        r_out = np.empty(n_r, dtype=np.int32)
        for r in range(NUM_RULES):
            slots_r = np.where(r_draws == r)[0]
            if len(slots_r) == 0:
                continue
            rng_rr = np.random.default_rng(child_ss[r])
            u_rec = rng_rr.random(len(slots_r))
            idx_r = cache.rule_idx[r]
            if rule_mode in ("raw", "balance"):
                loc_r = np.minimum((u_rec * len(idx_r)).astype(np.int64), len(idx_r) - 1)
            else:
                loc_r = np.clip(np.searchsorted(cache.rule_dedup_cdf[r], u_rec, side="right"), 0, len(idx_r) - 1)
            r_out[slots_r] = idx_r[loc_r]
        body_idx[r_mask] = r_out

    # 4. Compositional channel
    c_mask = ch == STREAM_COMP
    n_c = int(c_mask.sum())
    if n_c > 0:
        rng_cid = np.random.default_rng(comp_rule_seed)
        u_cid = rng_cid.random(n_c)
        p_c = cache.comp_emp_probs if comp_mode == "raw" else np.full(NUM_RULES, 1.0 / float(NUM_RULES), dtype=np.float64)
        c_cdf = np.cumsum(p_c)
        c_cdf[-1] = 1.0
        c_r_draws = np.clip(np.searchsorted(c_cdf, u_cid, side="right"), 0, NUM_RULES - 1)

        child_ss_c = np.random.SeedSequence(comp_ent_seed).spawn(NUM_RULES)
        c_out = np.empty(n_c, dtype=np.int32)
        for r in range(NUM_RULES):
            slots_r = np.where(c_r_draws == r)[0]
            if len(slots_r) == 0:
                continue
            rng_ce = np.random.default_rng(child_ss_c[r])
            u_ent = rng_ce.random(len(slots_r))
            idx_cr = cache.comp_idx[r]
            if comp_mode in ("raw", "rule_bal"):
                loc_c = np.minimum((u_ent * len(idx_cr)).astype(np.int64), len(idx_cr) - 1)
            else:
                loc_c = np.clip(np.searchsorted(cache.comp_dedup_cdf[r], u_ent, side="right"), 0, len(idx_cr) - 1)
            c_out[slots_r] = idx_cr[loc_c]
        body_idx[c_mask] = c_out

    full = np.concatenate([warmup_idx, body_idx, tail_idx], axis=0)
    assert full.shape == (protocol.total_steps, protocol.batch_size)
    return full


def verify_paired_schedule_invariants(
    sched_a: np.ndarray,
    sched_b: np.ndarray,
    pool: Dict[str, np.ndarray],
    protocol: WSDProtocol,
    lock_fact: bool = False,
    lock_rule: bool = False,
    lock_comp: bool = False,
    lock_comp_rule_ids: bool = False,
    label: str = "",
) -> None:
    """Assert shared bookends and locked per-channel draws between paired schedules."""
    w_end, b_end = protocol.warmup_steps, protocol.body_end_step
    assert np.array_equal(sched_a[:w_end], sched_b[:w_end]), f"[{label}] Warmup mismatch"
    assert np.array_equal(sched_a[b_end:], sched_b[b_end:]), f"[{label}] Tail mismatch"

    ba, bb = sched_a[w_end:b_end], sched_b[w_end:b_end]
    st, rids = pool["stream_type"], pool["rule_id"]
    sta, stb = st[ba], st[bb]
    assert np.array_equal(sta, stb), f"[{label}] Stream slot mismatch"
    if lock_fact:
        mf = sta == STREAM_FACT
        assert np.array_equal(ba[mf], bb[mf]), f"[{label}] FACT draws diverged"
    if lock_rule:
        mr = sta == STREAM_RULE
        assert np.array_equal(ba[mr], bb[mr]), f"[{label}] RULE draws diverged"
    if lock_comp:
        mc = sta == STREAM_COMP
        assert np.array_equal(ba[mc], bb[mc]), f"[{label}] COMP draws diverged"
    if lock_comp_rule_ids:
        mc = sta == STREAM_COMP
        assert np.array_equal(rids[ba[mc]], rids[bb[mc]]), f"[{label}] COMP rule IDs diverged"


def compute_schedule_hashes(
    schedule_idx: np.ndarray,
    pool: Dict[str, np.ndarray],
    protocol: WSDProtocol,
) -> Dict[str, str]:
    """Compute SHA-256 digests of warmup, tail, and per-channel body slices."""
    w_end, b_end = protocol.warmup_steps, protocol.body_end_step
    body = schedule_idx[w_end:b_end]
    st_b = pool["stream_type"][body]
    rids = pool["rule_id"]
    return {
        "warmup_sha256": sha256_array(schedule_idx[:w_end]),
        "tail_sha256": sha256_array(schedule_idx[b_end:]),
        "body_channel_slots_sha256": sha256_array(st_b),
        "body_fact_idx_sha256": sha256_array(body[st_b == STREAM_FACT]),
        "body_rule_idx_sha256": sha256_array(body[st_b == STREAM_RULE]),
        "body_rule_rids_sha256": sha256_array(rids[body[st_b == STREAM_RULE]]),
        "body_comp_idx_sha256": sha256_array(body[st_b == STREAM_COMP]),
        "body_comp_rids_sha256": sha256_array(rids[body[st_b == STREAM_COMP]]),
    }
