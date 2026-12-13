"""
Controlled Multi-Capability Benchmark Environment (env.py)
==========================================================
Constructs deterministic synthetic worlds coupling three data streams inside a
fixed candidate pool (1,000,000 records by default, vocabulary size 168,
sequence lengths 10–15):
  - Facts:       Zipfian entity -> 4-hex value records (4 templates).
  - Rules:       8 bijective rules across 4 families, rotated across head/mid/tail
                 tiers via a 4x4 Latin square (4 templates).
  - Composition: 2-step chains retrieving an anchor entity's value and applying a rule.

Also provides:
  - Exact full-sequence frequency counting and quantile-bucket soft deduplication.
  - Adversarial world builder replacing 4 of the 8 rules (tier-balanced) with fixed
    random bijective lookup tables while preserving bit-identical 17-bucket histograms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# =============================================================================
# 1. Vocabulary & Benchmark Constants (168 tokens)
# =============================================================================

PAD_ID = 0
BOS_ID = 1
SEP_ID = 2
MID_ID = 3

FACT_ID = 4
RULE_ID = 5
COMP_ID = 6
DEF_ID = 7

TPL_OFFSET = 8       # 8..15   (template tokens)
RULE_OFFSET = 16     # 16..23  (8 rule tokens)
VAL_OFFSET = 24      # 24..39  (16 hex value tokens)
EA_OFFSET = 40       # 40..103 (64 entity slot-A tokens)
EB_OFFSET = 104      # 104..167 (64 entity slot-B tokens)

VOCAB_SIZE = 168
NUM_RULES = 8
MAX_SEQ_LEN = 15

STREAM_FACT = 0
STREAM_RULE = 1
STREAM_COMP = 2

# Fixed 4-bit PRESENT S-box (bijection on 0..15)
PRESENT_SBOX = np.array(
    [12, 5, 6, 11, 9, 0, 10, 13, 3, 14, 15, 8, 4, 7, 1, 2], dtype=np.int64
)

# 4x4 Latin square mapping [Head(2), Mid1(2), Mid2(2), Tail(2)] to 4 rule families
WORLD_LATIN_GROUPS = [
    [(0, 1), (2, 3), (4, 5), (6, 7)],
    [(2, 3), (4, 5), (6, 7), (0, 1)],
    [(4, 5), (6, 7), (0, 1), (2, 3)],
    [(6, 7), (0, 1), (2, 3), (4, 5)],
]

# Orthogonal tier assignment of 4 random-lookup rules per world (1 per tier pair)
RANDOM_RULE_TIER_POS_BY_WORLD: Dict[int, Tuple[int, ...]] = {
    0: (0, 3, 4, 7),
    1: (0, 3, 4, 7),
    2: (1, 2, 5, 6),
    3: (1, 2, 5, 6),
}

# Disjoint world seed namespaces separating smoke calibration from formal eval worlds
SMOKE_WORLD_SEED_OFFSET = 0
EVAL_WORLD_SEED_OFFSET = 200_000


# =============================================================================
# 2. Vectorized 4-Hex Encoding & 8 Bijective Rules
# =============================================================================

def int_to_hex4(vals: np.ndarray) -> np.ndarray:
    """Convert integer array in [0, 65535] to shape (..., 4) array in {0..15}."""
    vals = np.asarray(vals, dtype=np.int64)
    return np.stack(
        [(vals >> 12) & 0xF, (vals >> 8) & 0xF, (vals >> 4) & 0xF, vals & 0xF],
        axis=-1,
    )


def hex4_to_int(x: np.ndarray) -> np.ndarray:
    """Convert shape (..., 4) array in {0..15} back to integer in [0, 65535]."""
    x = np.asarray(x, dtype=np.int64)
    return (x[..., 0] << 12) | (x[..., 1] << 8) | (x[..., 2] << 4) | x[..., 3]


def apply_rule(rule_id: int, x: np.ndarray, r4_pos_offset: bool = True) -> np.ndarray:
    """Apply bijective rule_id in {0..7} to hex4 array x of shape (..., 4)."""
    x = np.asarray(x, dtype=np.int64)
    x0, x1, x2, x3 = x[..., 0], x[..., 1], x[..., 2], x[..., 3]

    if rule_id == 0:
        # Cyclic left shift + per-position additive offset
        y0, y1, y2, y3 = (x1 + 1) & 0xF, (x2 + 2) & 0xF, (x3 + 3) & 0xF, (x0 + 4) & 0xF
    elif rule_id == 1:
        # Reverse + per-position XOR mask
        y0, y1, y2, y3 = x3 ^ 5, x2 ^ 10, x1 ^ 3, x0 ^ 12
    elif rule_id == 2:
        # Elementwise affine: (3 * x_i + 7) mod 16
        y0 = (3 * x0 + 7) & 0xF
        y1 = (3 * x1 + 7) & 0xF
        y2 = (3 * x2 + 7) & 0xF
        y3 = (3 * x3 + 7) & 0xF
    elif rule_id == 3:
        # Fixed 4-bit PRESENT S-box (with optional position offset)
        if r4_pos_offset:
            y0 = PRESENT_SBOX[x0]
            y1 = PRESENT_SBOX[(x1 + 1) & 0xF]
            y2 = PRESENT_SBOX[(x2 + 2) & 0xF]
            y3 = PRESENT_SBOX[(x3 + 3) & 0xF]
        else:
            y0, y1, y2, y3 = PRESENT_SBOX[x0], PRESENT_SBOX[x1], PRESENT_SBOX[x2], PRESENT_SBOX[x3]
    elif rule_id == 4:
        # Prefix mix: y0 = x0 + 5, y_i = x_i + x_{i-1} mod 16
        y0 = (x0 + 5) & 0xF
        y1 = (x1 + x0) & 0xF
        y2 = (x2 + x1) & 0xF
        y3 = (x3 + x2) & 0xF
    elif rule_id == 5:
        # Feistel mix: (x2, x3, x0 + x2, x1 + x3) mod 16
        y0, y1 = x2, x3
        y2 = (x0 + x2) & 0xF
        y3 = (x1 + x3) & 0xF
    elif rule_id == 6:
        # Conditional branch on x0 parity
        y0 = (x0 + 2) & 0xF
        even = (x0 & 1) == 0
        y1 = np.where(even, x2, x3)
        y2 = np.where(even, x3, x1)
        y3 = np.where(even, x1, x2)
    elif rule_id == 7:
        # Conditional branch on x0 < 8
        y0 = x0 ^ 4
        low = x0 < 8
        y1 = np.where(low, (x1 + x0) & 0xF, (x1 - x0) & 0xF)
        y2 = np.where(low, (x2 + x0) & 0xF, (x2 - x0) & 0xF)
        y3 = np.where(low, (x3 + x0) & 0xF, (x3 - x0) & 0xF)
    else:
        raise ValueError(f"Unknown rule_id={rule_id}")

    return np.stack([y0, y1, y2, y3], axis=-1)


# =============================================================================
# 3. Sequence Encoders
# =============================================================================

def encode_fact_batch(
    e_a: np.ndarray,
    e_b: np.ndarray,
    v_hex: np.ndarray,
    tpl_ids: np.ndarray,
    max_len: int = MAX_SEQ_LEN,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode FACT sequences (length 10; target value tokens at positions 6..9)."""
    n = len(e_a)
    tokens = np.full((n, max_len), PAD_ID, dtype=np.int64)
    mask = np.zeros((n, max_len), dtype=np.float32)

    ea_tok = EA_OFFSET + e_a
    eb_tok = EB_OFFSET + e_b
    tpl_tok = TPL_OFFSET + tpl_ids

    tokens[:, 0] = BOS_ID
    tokens[:, 5] = SEP_ID
    tokens[:, 6:10] = VAL_OFFSET + v_hex
    mask[:, 6:10] = 1.0

    for m in range(4):
        idx = np.where(tpl_ids == m)[0]
        if len(idx) == 0:
            continue
        if m == 0:
            tokens[idx, 1], tokens[idx, 2], tokens[idx, 3], tokens[idx, 4] = (
                FACT_ID, tpl_tok[idx], ea_tok[idx], eb_tok[idx]
            )
        elif m == 1:
            tokens[idx, 1], tokens[idx, 2], tokens[idx, 3], tokens[idx, 4] = (
                tpl_tok[idx], FACT_ID, eb_tok[idx], ea_tok[idx]
            )
        elif m == 2:
            tokens[idx, 1], tokens[idx, 2], tokens[idx, 3], tokens[idx, 4] = (
                ea_tok[idx], eb_tok[idx], FACT_ID, tpl_tok[idx]
            )
        elif m == 3:
            tokens[idx, 1], tokens[idx, 2], tokens[idx, 3], tokens[idx, 4] = (
                eb_tok[idx], ea_tok[idx], tpl_tok[idx], FACT_ID
            )
    return tokens, mask


def encode_rule_batch(
    rule_ids: np.ndarray,
    x_hex: np.ndarray,
    y_hex: np.ndarray,
    tpl_ids: np.ndarray,
    max_len: int = MAX_SEQ_LEN,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode RULE sequences (length 13; target output tokens at positions 9..12)."""
    n = len(rule_ids)
    tokens = np.full((n, max_len), PAD_ID, dtype=np.int64)
    mask = np.zeros((n, max_len), dtype=np.float32)

    r_tok = RULE_OFFSET + rule_ids
    tpl_tok = TPL_OFFSET + tpl_ids
    x_tok = VAL_OFFSET + x_hex
    y_tok = VAL_OFFSET + y_hex

    tokens[:, 0] = BOS_ID
    tokens[:, 8] = SEP_ID
    tokens[:, 9:13] = y_tok
    mask[:, 9:13] = 1.0

    for m in range(4):
        idx = np.where(tpl_ids == m)[0]
        if len(idx) == 0:
            continue
        if m == 0:
            tokens[idx, 1], tokens[idx, 2], tokens[idx, 3] = RULE_ID, tpl_tok[idx], r_tok[idx]
            tokens[idx, 4:8] = x_tok[idx]
        elif m == 1:
            tokens[idx, 1], tokens[idx, 2] = tpl_tok[idx], RULE_ID
            tokens[idx, 3:7] = x_tok[idx]
            tokens[idx, 7] = r_tok[idx]
        elif m == 2:
            tokens[idx, 1] = r_tok[idx]
            tokens[idx, 2:6] = x_tok[idx]
            tokens[idx, 6], tokens[idx, 7] = RULE_ID, tpl_tok[idx]
        elif m == 3:
            tokens[idx, 1:5] = x_tok[idx]
            tokens[idx, 5], tokens[idx, 6], tokens[idx, 7] = r_tok[idx], tpl_tok[idx], RULE_ID
    return tokens, mask


def encode_comp_batch(
    rule_ids: np.ndarray,
    e_a: np.ndarray,
    e_b: np.ndarray,
    v_hex: np.ndarray,
    y_hex: np.ndarray,
    two_step: bool = True,
    max_len: int = MAX_SEQ_LEN,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode 2-step compositional chains: [BOS, COMP, R, EA, EB, SEP, v0..3, MID, y0..3]."""
    n = len(rule_ids)
    tokens = np.full((n, max_len), PAD_ID, dtype=np.int64)
    mask = np.zeros((n, max_len), dtype=np.float32)

    tokens[:, 0] = BOS_ID
    tokens[:, 1] = COMP_ID
    tokens[:, 2] = RULE_OFFSET + rule_ids
    tokens[:, 3] = EA_OFFSET + e_a
    tokens[:, 4] = EB_OFFSET + e_b
    tokens[:, 5] = SEP_ID

    if two_step:
        tokens[:, 6:10] = VAL_OFFSET + v_hex
        tokens[:, 10] = MID_ID
        tokens[:, 11:15] = VAL_OFFSET + y_hex
        mask[:, 6:15] = 1.0
    else:
        tokens[:, 6:10] = VAL_OFFSET + y_hex
        mask[:, 6:10] = 1.0
    return tokens, mask


# =============================================================================
# 4. World Configuration & Deterministic Data World
# =============================================================================

@dataclass
class WorldConfig:
    world_id: int = 0
    world_seed_offset: int = EVAL_WORLD_SEED_OFFSET
    entity_grid_size: int = 64        # 64 x 64 = 4,096 entities
    num_rule_test: int = 1024
    num_templates: int = 4
    r4_pos_offset: bool = True
    comp_two_step: bool = True

    # Entity Zipf distribution: P(rank) ~ (rank + q)^(-alpha)
    fact_alpha: float = 1.20
    fact_zipf_q: float = 3.0

    # Natural rule-tier shares: Head 58%, Mid 35%, Tail 7%
    rule_tier_probs: Tuple[float, ...] = (
        0.35, 0.23,
        0.13, 0.10,
        0.07, 0.05,
        0.04, 0.03,
    )

    # Natural candidate pool composition (45% Facts / 45% Rules / 10% Composition)
    pool_size: int = 1_000_000
    pool_frac_fact: float = 0.45
    pool_frac_rule: float = 0.45
    pool_frac_comp: float = 0.10

    # Within-rule concentration on 192 hot inputs per tier
    rule_hot_frac_by_tier: Tuple[float, ...] = (
        0.94, 0.92,
        0.70, 0.65,
        0.40, 0.35,
        0.10, 0.05,
    )
    rule_hot_alpha_by_tier: Tuple[float, ...] = (
        1.35, 1.35,
        1.15, 1.15,
        1.05, 1.05,
        1.00, 1.00,
    )
    rule_hot_zipf_q: float = 2.0
    rule_hot_support: int = 192


def make_eval_world_config(world_id: int, **overrides) -> WorldConfig:
    """Create a formal evaluation WorldConfig (worlds 0..7 = 2 complete Latin squares)."""
    return WorldConfig(world_id=world_id, world_seed_offset=EVAL_WORLD_SEED_OFFSET, **overrides)


def make_smoke_world_config(world_id: int = 0, **overrides) -> WorldConfig:
    """Create a lightweight smoke-test WorldConfig in a separate seed namespace."""
    return WorldConfig(world_id=world_id, world_seed_offset=SMOKE_WORLD_SEED_OFFSET, **overrides)


class BenchmarkWorld:
    """Deterministic multi-capability world with disjoint value/entity splits and fixed pool."""

    def __init__(self, cfg: WorldConfig):
        self.cfg = cfg
        self.world_id = cfg.world_id
        self.K = cfg.entity_grid_size * cfg.entity_grid_size
        self.grid_size = cfg.entity_grid_size

        rng = np.random.default_rng(10000 + cfg.world_seed_offset + cfg.world_id * 997)

        # 1. Disjoint partition of {0..15}^4 into Fact (4,096), Rule-Test (1,024), Rule-Train (60,416)
        all_states = rng.permutation(65536).astype(np.int64)
        self.fact_value_ints = all_states[: self.K].copy()
        self.rule_test_ints = all_states[self.K : self.K + cfg.num_rule_test].copy()
        self.rule_train_ints = all_states[self.K + cfg.num_rule_test :].copy()

        self.fact_values_hex = int_to_hex4(self.fact_value_ints)
        self.rule_test_hex = int_to_hex4(self.rule_test_ints)
        self.rule_train_hex = int_to_hex4(self.rule_train_ints)

        # 2. Random entity rank permutation & Zipf weights
        rank_to_eid = rng.permutation(self.K).astype(np.int64)
        self.rank_to_eid = rank_to_eid
        self.eid_to_rank = np.empty(self.K, dtype=np.int64)
        self.eid_to_rank[rank_to_eid] = np.arange(self.K, dtype=np.int64)

        self.entity_ea = np.arange(self.K, dtype=np.int64) // self.grid_size
        self.entity_eb = np.arange(self.K, dtype=np.int64) % self.grid_size

        ranks_1based = (self.eid_to_rank + 1).astype(np.float64)
        raw_w = (ranks_1based + cfg.fact_zipf_q) ** (-cfg.fact_alpha)
        self.p_ent_all = raw_w / raw_w.sum()

        # 3. Stratified 3-way entity split per 8-rank block: 1 Unseen, 2 Transfer, 5 Anchor
        assert self.K % 8 == 0
        unseen_list, transfer_list, anchor_list = [], [], []
        for b in range(0, self.K, 8):
            block_eids = rank_to_eid[b : b + 8].copy()
            rng.shuffle(block_eids)
            unseen_list.append(block_eids[0])
            transfer_list.extend(block_eids[1:3])
            anchor_list.extend(block_eids[3:8])

        self.unseen_eids = np.array(unseen_list, dtype=np.int64)
        self.transfer_eids = np.array(transfer_list, dtype=np.int64)
        self.anchor_eids = np.array(anchor_list, dtype=np.int64)
        self.trainable_eids = np.concatenate([self.transfer_eids, self.anchor_eids])

        self.unseen_eids = self.unseen_eids[np.argsort(self.eid_to_rank[self.unseen_eids])]
        self.transfer_eids = self.transfer_eids[np.argsort(self.eid_to_rank[self.transfer_eids])]
        self.anchor_eids = self.anchor_eids[np.argsort(self.eid_to_rank[self.anchor_eids])]
        self.trainable_eids = self.trainable_eids[np.argsort(self.eid_to_rank[self.trainable_eids])]

        self.p_ent_trainable = self.p_ent_all[self.trainable_eids]
        self.p_ent_trainable /= self.p_ent_trainable.sum()

        self.p_ent_transfer = self.p_ent_all[self.transfer_eids]
        self.p_ent_transfer /= self.p_ent_transfer.sum()

        self.p_ent_anchor = self.p_ent_all[self.anchor_eids]
        self.p_ent_anchor /= self.p_ent_anchor.sum()

        # 4. Anchor compositional rule mask: 6 train rules and 2 held-out rules per anchor
        n_anchor = len(self.anchor_eids)
        pairs = [(i, j) for i in range(NUM_RULES) for j in range(i + 1, NUM_RULES)]
        heldout_mask = np.zeros((n_anchor, NUM_RULES), dtype=bool)
        order = np.arange(n_anchor)
        rng.shuffle(order)
        for idx_pos, a_idx in enumerate(order):
            r_a, r_b = pairs[idx_pos % len(pairs)]
            heldout_mask[a_idx, r_a] = True
            heldout_mask[a_idx, r_b] = True

        self.anchor_train_rule_mask = ~heldout_mask
        self.anchor_heldout_rule_mask = heldout_mask

        # 5. Latin-square rule-tier assignment
        groups = WORLD_LATIN_GROUPS[cfg.world_id % 4]
        self.tier_rule_order = np.array([r for grp in groups for r in grp], dtype=np.int64)
        self.rule_to_tier_pos = np.empty(NUM_RULES, dtype=np.int64)
        self.rule_to_tier_pos[self.tier_rule_order] = np.arange(NUM_RULES)

        tier_probs = np.array(cfg.rule_tier_probs, dtype=np.float64)
        tier_probs /= tier_probs.sum()
        self.p_rule = np.empty(NUM_RULES, dtype=np.float64)
        self.p_rule[self.tier_rule_order] = tier_probs

        self.head_rules = self.tier_rule_order[:2].copy()
        self.mid_rules = self.tier_rule_order[2:6].copy()
        self.tail_rules = self.tier_rule_order[6:8].copy()

        # Per-rule deterministic permutation of Rule-Train inputs (independent hot keys)
        self.rule_train_order_per_rule = np.empty(
            (NUM_RULES, len(self.rule_train_ints)), dtype=np.int64
        )
        for r in range(NUM_RULES):
            self.rule_train_order_per_rule[r] = rng.permutation(len(self.rule_train_ints))

        # Ground-truth lookup tables
        self.comp_targets_hex = np.empty((NUM_RULES, self.K, 4), dtype=np.int64)
        self.rule_test_targets_hex = np.empty((NUM_RULES, cfg.num_rule_test, 4), dtype=np.int64)
        for r in range(NUM_RULES):
            self.comp_targets_hex[r] = apply_rule(r, self.fact_values_hex, r4_pos_offset=cfg.r4_pos_offset)
            self.rule_test_targets_hex[r] = apply_rule(r, self.rule_test_hex, r4_pos_offset=cfg.r4_pos_offset)

        self.verify_invariants()

    def verify_invariants(self) -> None:
        """Verify disjoint value and entity partitions."""
        s_fact = set(self.fact_value_ints.tolist())
        s_rtest = set(self.rule_test_ints.tolist())
        s_rtrain = set(self.rule_train_ints.tolist())
        assert len(s_fact) == self.K and len(s_rtest) == self.cfg.num_rule_test
        assert len(s_rtrain) == 65536 - self.K - self.cfg.num_rule_test
        assert s_fact.isdisjoint(s_rtest) and s_fact.isdisjoint(s_rtrain) and s_rtest.isdisjoint(s_rtrain)

        s_u = set(self.unseen_eids.tolist())
        s_t = set(self.transfer_eids.tolist())
        s_a = set(self.anchor_eids.tolist())
        assert len(s_u) + len(s_t) + len(s_a) == self.K
        assert s_u.isdisjoint(s_t) and s_u.isdisjoint(s_a) and s_t.isdisjoint(s_a)
        assert np.all(self.anchor_train_rule_mask.sum(axis=1) == 6)

    def verify_all_rules_bijective(self) -> None:
        """Exhaustively verify all 8 rules are strict bijections on {0..15}^4."""
        all_x = int_to_hex4(np.arange(65536, dtype=np.int64))
        for r in range(NUM_RULES):
            y_ints = hex4_to_int(apply_rule(r, all_x, r4_pos_offset=self.cfg.r4_pos_offset))
            assert len(np.unique(y_ints)) == 65536, f"Rule {r} is not bijective"

    def build_pool(self, seed_offset: int = 0) -> Dict[str, np.ndarray]:
        """Materialize the fixed candidate corpus of size cfg.pool_size."""
        cfg = self.cfg
        rng = np.random.default_rng(50000 + cfg.world_seed_offset + cfg.world_id * 1009 + seed_offset)

        n_total = cfg.pool_size
        n_fact = int(round(n_total * cfg.pool_frac_fact))
        n_rule = int(round(n_total * cfg.pool_frac_rule))
        n_comp = n_total - n_fact - n_rule
        M = cfg.num_templates

        # 1. Facts (strictly trainable entities; unseen entities absent)
        fact_eids = rng.choice(self.trainable_eids, size=n_fact, replace=True, p=self.p_ent_trainable)
        fact_tpls = rng.integers(0, M, size=n_fact, dtype=np.int64)
        fact_toks, fact_mask = encode_fact_batch(
            self.entity_ea[fact_eids], self.entity_eb[fact_eids],
            self.fact_values_hex[fact_eids], fact_tpls,
        )

        # 2. Rules (strictly Rule-Train inputs, with hot/cold split per tier)
        rule_counts = rng.multinomial(n_rule, self.p_rule)
        n_rtrain = len(self.rule_train_ints)
        hot_k = min(cfg.rule_hot_support, n_rtrain)

        hot_counts = np.zeros(NUM_RULES, dtype=np.int64)
        cold_counts = np.zeros(NUM_RULES, dtype=np.int64)
        for r in range(NUM_RULES):
            tier_pos = int(self.rule_to_tier_pos[r])
            hc = int(round(rule_counts[r] * cfg.rule_hot_frac_by_tier[tier_pos]))
            hot_counts[r] = hc
            cold_counts[r] = rule_counts[r] - hc

        perm_all_rtrain = rng.permutation(n_rtrain)
        total_cold = int(cold_counts.sum())
        if total_cold >= n_rtrain:
            exact_shares = n_rtrain * (cold_counts / total_cold)
            shares = np.minimum(np.floor(exact_shares).astype(np.int64), cold_counts)
            rem_to_assign = n_rtrain - int(shares.sum())
            if rem_to_assign > 0:
                fracs = exact_shares - shares
                for r_idx in np.argsort(-fracs):
                    if rem_to_assign == 0:
                        break
                    cap = int(cold_counts[r_idx] - shares[r_idx])
                    if cap > 0:
                        add = min(cap, rem_to_assign)
                        shares[r_idx] += add
                        rem_to_assign -= add
            assert int(shares.sum()) == n_rtrain
        else:
            shares = cold_counts.copy()

        cold_alloc_start = 0
        rule_ids_list, rule_xints_list, rule_xhex_list, rule_yhex_list = [], [], [], []
        for r in range(NUM_RULES):
            tier_pos = int(self.rule_to_tier_pos[r])
            hc, cc = int(hot_counts[r]), int(cold_counts[r])
            order_r = self.rule_train_order_per_rule[r]

            ranks = np.arange(1, hot_k + 1, dtype=np.float64)
            w = (ranks + cfg.rule_hot_zipf_q) ** (-cfg.rule_hot_alpha_by_tier[tier_pos])
            w /= w.sum()
            hot_rtrain_idx = order_r[rng.choice(hot_k, size=hc, replace=True, p=w)]

            if cc > 0:
                if total_cold >= n_rtrain:
                    share = int(shares[r])
                    guaranteed = perm_all_rtrain[cold_alloc_start : cold_alloc_start + share]
                    cold_alloc_start += share
                    rem = cc - len(guaranteed)
                    if rem > 0:
                        extra = order_r[rng.integers(hot_k, n_rtrain, size=rem)]
                        cold_rtrain_idx = np.concatenate([guaranteed, extra])
                    else:
                        cold_rtrain_idx = guaranteed
                else:
                    cold_rtrain_idx = order_r[
                        rng.choice(np.arange(hot_k, n_rtrain), size=cc, replace=(cc > n_rtrain - hot_k))
                    ]
                r_rtrain_idx = np.concatenate([hot_rtrain_idx, cold_rtrain_idx])
            else:
                r_rtrain_idx = hot_rtrain_idx

            x_ints = self.rule_train_ints[r_rtrain_idx]
            x_hex = self.rule_train_hex[r_rtrain_idx]
            y_hex = apply_rule(r, x_hex, r4_pos_offset=cfg.r4_pos_offset)
            rule_ids_list.append(np.full(len(x_ints), r, dtype=np.int64))
            rule_xints_list.append(x_ints)
            rule_xhex_list.append(x_hex)
            rule_yhex_list.append(y_hex)

        rule_rids = np.concatenate(rule_ids_list)
        rule_xints = np.concatenate(rule_xints_list)
        rule_xhex = np.concatenate(rule_xhex_list, axis=0)
        rule_yhex = np.concatenate(rule_yhex_list, axis=0)
        rule_tpls = rng.integers(0, M, size=len(rule_rids), dtype=np.int64)
        rule_toks, rule_mask = encode_rule_batch(rule_rids, rule_xhex, rule_yhex, rule_tpls)

        # 3. Composition (strictly anchor entities x their 6 train rules)
        anchor_local_idx = rng.choice(len(self.anchor_eids), size=n_comp, replace=True, p=self.p_ent_anchor)
        comp_eids = self.anchor_eids[anchor_local_idx]
        allowed_w = self.anchor_train_rule_mask[anchor_local_idx].astype(np.float64) * self.p_rule[None, :]
        allowed_cdf = np.cumsum(allowed_w, axis=1)
        allowed_cdf /= allowed_cdf[:, -1:]
        u = rng.random(n_comp)[:, None]
        comp_rids = np.clip((u > allowed_cdf).sum(axis=1).astype(np.int64), 0, NUM_RULES - 1)

        comp_toks, comp_mask = encode_comp_batch(
            comp_rids,
            self.entity_ea[comp_eids],
            self.entity_eb[comp_eids],
            self.fact_values_hex[comp_eids],
            self.comp_targets_hex[comp_rids, comp_eids],
            two_step=cfg.comp_two_step,
        )

        # 4. Concatenate and shuffle
        all_tokens = np.concatenate([fact_toks, rule_toks, comp_toks], axis=0)
        all_mask = np.concatenate([fact_mask, rule_mask, comp_mask], axis=0)
        comp_len = 15 if cfg.comp_two_step else 10
        all_seqlen = np.concatenate([
            np.full(n_fact, 10, dtype=np.int16),
            np.full(len(rule_rids), 13, dtype=np.int16),
            np.full(n_comp, comp_len, dtype=np.int16),
        ])
        all_stream = np.concatenate([
            np.full(n_fact, STREAM_FACT, dtype=np.int8),
            np.full(len(rule_rids), STREAM_RULE, dtype=np.int8),
            np.full(n_comp, STREAM_COMP, dtype=np.int8),
        ])
        all_eid = np.concatenate([
            fact_eids.astype(np.int32),
            np.full(len(rule_rids), -1, dtype=np.int32),
            comp_eids.astype(np.int32),
        ])
        all_rid = np.concatenate([
            np.full(n_fact, -1, dtype=np.int8),
            rule_rids.astype(np.int8),
            comp_rids.astype(np.int8),
        ])
        all_xint = np.concatenate([
            np.full(n_fact, -1, dtype=np.int32),
            rule_xints.astype(np.int32),
            np.full(n_comp, -1, dtype=np.int32),
        ])
        all_tpl = np.concatenate([
            fact_tpls.astype(np.int8),
            rule_tpls.astype(np.int8),
            np.full(n_comp, -1, dtype=np.int8),
        ])

        perm = rng.permutation(len(all_tokens))
        pool = {
            "tokens": all_tokens[perm],
            "loss_mask": all_mask[perm],
            "seq_len": all_seqlen[perm],
            "stream_type": all_stream[perm],
            "entity_id": all_eid[perm],
            "rule_id": all_rid[perm],
            "x_int": all_xint[perm],
            "tpl_id": all_tpl[perm],
        }
        self.verify_pool_zero_leakage(pool)
        return pool

    def verify_pool_zero_leakage(self, pool: Dict[str, np.ndarray]) -> None:
        """Verify zero evaluation leakage in the constructed candidate pool."""
        st, eids, rids, xints = pool["stream_type"], pool["entity_id"], pool["rule_id"], pool["x_int"]
        unseen_set = set(self.unseen_eids.tolist())
        transfer_set = set(self.transfer_eids.tolist())
        fact_val_set = set(self.fact_value_ints.tolist())
        rtest_set = set(self.rule_test_ints.tolist())

        fact_eids_u = set(eids[st == STREAM_FACT].tolist())
        comp_eids_u = set(eids[st == STREAM_COMP].tolist())
        assert fact_eids_u.isdisjoint(unseen_set), "Unseen entity leaked into FACT pool"
        assert comp_eids_u.isdisjoint(unseen_set), "Unseen entity leaked into COMP pool"
        assert comp_eids_u.isdisjoint(transfer_set), "Transfer entity leaked into COMP pool"

        comp_idx = np.where(st == STREAM_COMP)[0]
        anchor_lookup = np.full(self.K, -1, dtype=np.int64)
        anchor_lookup[self.anchor_eids] = np.arange(len(self.anchor_eids))
        a_pos = anchor_lookup[eids[comp_idx]]
        assert np.all(a_pos >= 0) and np.all(self.anchor_train_rule_mask[a_pos, rids[comp_idx]])

        rule_x_u = set(xints[st == STREAM_RULE].tolist())
        assert rule_x_u.isdisjoint(fact_val_set) and rule_x_u.isdisjoint(rtest_set)

    def build_eval_sets(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Build deterministic zero-variance evaluation tensors."""
        M = self.cfg.num_templates
        two_step = self.cfg.comp_two_step

        # 1. Rule OOD (8 rules x 1,024 held-out inputs)
        n_rt = self.cfg.num_rule_test
        r_ids = np.repeat(np.arange(NUM_RULES, dtype=np.int64), n_rt)
        x_hex = np.tile(self.rule_test_hex, (NUM_RULES, 1))
        y_hex = self.rule_test_targets_hex.reshape(-1, 4)
        tpls = np.tile(np.arange(n_rt, dtype=np.int64) % M, NUM_RULES)
        rt_tok, rt_mask = encode_rule_batch(r_ids, x_hex, y_hex, tpls)

        # 2. Trainable facts (3,584 entities x M templates)
        ft_eids = np.repeat(self.trainable_eids, M)
        ft_tpls = np.tile(np.arange(M, dtype=np.int64), len(self.trainable_eids))
        ft_tok, ft_mask = encode_fact_batch(
            self.entity_ea[ft_eids], self.entity_eb[ft_eids],
            self.fact_values_hex[ft_eids], ft_tpls,
        )

        # 3. Unseen facts (512 entities x M templates)
        fu_eids = np.repeat(self.unseen_eids, M)
        fu_tpls = np.tile(np.arange(M, dtype=np.int64), len(self.unseen_eids))
        fu_tok, fu_mask = encode_fact_batch(
            self.entity_ea[fu_eids], self.entity_eb[fu_eids],
            self.fact_values_hex[fu_eids], fu_tpls,
        )

        # 4. Compositional transfer (1,024 transfer entities x 8 rules)
        n_tf = len(self.transfer_eids)
        ct_rids = np.repeat(np.arange(NUM_RULES, dtype=np.int64), n_tf)
        ct_eids = np.tile(self.transfer_eids, NUM_RULES)
        ct_tok, ct_mask = encode_comp_batch(
            ct_rids,
            self.entity_ea[ct_eids], self.entity_eb[ct_eids],
            self.fact_values_hex[ct_eids], self.comp_targets_hex[ct_rids, ct_eids],
            two_step=two_step,
        )

        return {
            "rule_ood": {
                "tokens": rt_tok, "loss_mask": rt_mask, "rule_ids": r_ids,
                "target_hex": y_hex, "prefix_len": 9,
            },
            "fact_trainable": {
                "tokens": ft_tok, "loss_mask": ft_mask, "entity_ids": ft_eids,
                "target_hex": self.fact_values_hex[ft_eids], "prefix_len": 6, "num_templates": M,
            },
            "fact_unseen": {
                "tokens": fu_tok, "loss_mask": fu_mask, "entity_ids": fu_eids,
                "target_hex": self.fact_values_hex[fu_eids], "prefix_len": 6, "num_templates": M,
            },
            "comp_transfer": {
                "tokens": ct_tok, "loss_mask": ct_mask, "rule_ids": ct_rids, "entity_ids": ct_eids,
                "target_v_hex": self.fact_values_hex[ct_eids],
                "target_y_hex": self.comp_targets_hex[ct_rids, ct_eids],
                "prefix_len": 6, "two_step": two_step,
            },
        }


# =============================================================================
# 5. Exact-Frequency Soft Deduplication & Adversarial Random-Lookup Pool Builder
# =============================================================================

def compute_exact_seq_counts(pool: Dict[str, np.ndarray]) -> np.ndarray:
    """Fast exact full-sequence occurrence counts in the candidate pool."""
    tok_u8 = pool["tokens"].astype(np.uint8)
    row_view = np.ascontiguousarray(tok_u8).view(np.dtype((np.void, tok_u8.shape[1]))).ravel()
    _, inv_seq, seq_counts_u = np.unique(row_view, return_inverse=True, return_counts=True)
    return seq_counts_u[inv_seq].astype(np.int32)


def compute_softdedup_weights(
    commonness: np.ndarray,
    temperature: float = 0.35,
    num_buckets: int = 20,
) -> np.ndarray:
    """Quantile-bucket soft deduplication weights proportional to (1 / mean_count)^temperature."""
    n = len(commonness)
    order = np.argsort(commonness, kind="mergesort")
    weights = np.empty(n, dtype=np.float64)
    edges = np.linspace(0, n, num_buckets + 1, dtype=np.int64)
    for b in range(num_buckets):
        lo, hi = edges[b], edges[b + 1]
        if hi <= lo:
            continue
        idx = order[lo:hi]
        p_b = float(np.mean(commonness[idx]))
        weights[idx] = (1.0 / max(p_b, 1e-12)) ** temperature
    weights /= weights.sum()
    return weights


def verify_adversarial_latin_balance() -> None:
    """Verify orthogonal tier & rule-family balance of true vs random rules across worlds 0..3."""
    phys_cnt = [0] * NUM_RULES
    pos_cnt = [0] * NUM_RULES
    for w in range(4):
        world = BenchmarkWorld(make_eval_world_config(w, pool_size=10_000))
        r_pos = RANDOM_RULE_TIER_POS_BY_WORLD[w]
        assert len(r_pos) == 4
        for pair_i in range(4):
            assert sum(1 for p in r_pos if p // 2 == pair_i) == 1
        for p in r_pos:
            pos_cnt[p] += 1
            phys_cnt[int(world.tier_rule_order[p])] += 1
    assert pos_cnt == [2] * NUM_RULES and phys_cnt == [2] * NUM_RULES


def build_adversarial_world_and_pool(
    world_id: int,
    pool_size: int = 1_000_000,
    smoke: bool = False,
) -> Tuple[
    BenchmarkWorld,
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
    List[int],
    List[int],
    Dict[int, np.ndarray],
]:
    """
    Build the clean pool and construct an adversarial pool replacing ONLY target y tokens
    of 4 tier-balanced rules with fixed random bijections on {0..65535}. All prefixes,
    lengths, stream counts, and 17-bucket frequency histograms remain bit-identical.
    """
    wcfg = (
        make_smoke_world_config(0, pool_size=pool_size)
        if smoke
        else make_eval_world_config(world_id, pool_size=pool_size)
    )
    world = BenchmarkWorld(wcfg)
    pool_clean = world.build_pool()

    r_pos = RANDOM_RULE_TIER_POS_BY_WORLD[world_id % 4]
    random_rules = sorted(int(world.tier_rule_order[p]) for p in r_pos)
    true_rules = sorted(r for r in range(NUM_RULES) if r not in random_rules)
    assert len(random_rules) == 4 and len(true_rules) == 4

    pool_adv = {k: v.copy() for k, v in pool_clean.items()}
    perms: Dict[int, np.ndarray] = {}
    st, rids, xints, eids, toks = (
        pool_adv["stream_type"], pool_adv["rule_id"], pool_adv["x_int"],
        pool_adv["entity_id"], pool_adv["tokens"],
    )

    for r in random_rules:
        rng_p = np.random.default_rng(985_000 + world_id * 100 + r)
        perm = rng_p.permutation(65536).astype(np.int64)
        perms[r] = perm

        world.rule_test_targets_hex[r] = int_to_hex4(perm[world.rule_test_ints])
        world.comp_targets_hex[r] = int_to_hex4(perm[world.fact_value_ints])

        idx_r = np.where((st == STREAM_RULE) & (rids == r))[0]
        toks[idx_r, 9:13] = VAL_OFFSET + int_to_hex4(perm[xints[idx_r]])

        idx_c = np.where((st == STREAM_COMP) & (rids == r))[0]
        y_c = world.comp_targets_hex[r, eids[idx_c]]
        if world.cfg.comp_two_step:
            toks[idx_c, 11:15] = VAL_OFFSET + y_c
        else:
            toks[idx_c, 6:10] = VAL_OFFSET + y_c

    for k in ("loss_mask", "seq_len", "stream_type", "entity_id", "rule_id", "x_int", "tpl_id"):
        assert np.array_equal(pool_clean[k], pool_adv[k]), f"Metadata mismatch on {k}"
    pref_mask = pool_clean["loss_mask"] < 0.5
    assert np.array_equal(pool_clean["tokens"][pref_mask], pool_adv["tokens"][pref_mask])
    return world, pool_clean, pool_adv, true_rules, random_rules, perms
