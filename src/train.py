"""
Training Loop, WSD Scheduler, and Exact Evaluators (train.py)
=============================================================
Provides:
  - Deterministic seeding and Warmup-Stable-Decay (WSD) learning-rate schedule.
  - GPU-resident candidate pool storage (~30 MB per 1M records).
  - Exact zero-variance evaluators for standard worlds (Rule OOD, Fact H/M/T recall,
    Unseen-Fact Overconfidence, Compositional Transfer) and adversarial worlds
    (True-rule transfer vs. Random-lookup hot-pair memorization).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from env import (
    BenchmarkWorld,
    MID_ID,
    NUM_RULES,
    STREAM_RULE,
    VAL_OFFSET,
    encode_rule_batch,
    int_to_hex4,
)
from models import CausalTransformer, MODEL_TIERS


LN2 = math.log(2.0)
FOUR_LN2 = 4.0 * LN2  # log(16): uniform entropy floor per 4-bit hex token


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# 1. WSD Learning-Rate Schedule & Loss
# =============================================================================

def wsd_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_frac: float = 0.03,
    decay_start_frac: float = 0.90,
    min_lr_ratio: float = 0.1,
) -> float:
    """Warmup-Stable-Decay multiplier in (0, 1]: 3% linear warmup, plateau, linear decay to 0.1x."""
    warmup_steps = max(1, int(round(warmup_frac * total_steps)))
    decay_start = int(round(decay_start_frac * total_steps))
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if step < decay_start:
        return 1.0
    decay_len = max(1, total_steps - decay_start)
    progress = min(1.0, float(step - decay_start) / float(decay_len))
    return 1.0 - (1.0 - min_lr_ratio) * progress


def set_optimizer_lr(optimizer: torch.optim.Optimizer, base_lr: float, mult: float) -> None:
    for pg in optimizer.param_groups:
        pg["lr"] = base_lr * mult


def compute_masked_seq_loss(
    logits: torch.Tensor, tokens: torch.Tensor, loss_mask: torch.Tensor
) -> torch.Tensor:
    """Per-sequence mean next-token cross-entropy over target positions (loss_mask == 1)."""
    targets = tokens[:, 1:]
    mask = loss_mask[:, 1:]
    B, Tm1, V = logits.shape
    ce = F.cross_entropy(
        logits.float().reshape(B * Tm1, V),
        targets.reshape(B * Tm1),
        reduction="none",
    ).view(B, Tm1)
    seq_loss = (ce * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    return seq_loss.mean()


# =============================================================================
# 2. Training Configuration, GPU Pool Store, and Training Loop
# =============================================================================

@dataclass
class TrainConfig:
    total_steps: int = 2000
    batch_size: int = 256
    lr_max: float = 5.0e-4
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    warmup_frac: float = 0.03
    decay_start_frac: float = 0.90
    min_lr_ratio: float = 0.1
    use_bf16: bool = True
    seed: int = 42
    eval_steps: Tuple[int, ...] = (200, 500, 900, 1300, 1700, 1800, 2000)

    @classmethod
    def for_tier(cls, tier: str, **overrides) -> "TrainConfig":
        if tier not in MODEL_TIERS:
            raise ValueError(f"Unknown model tier '{tier}', choose from {list(MODEL_TIERS)}")
        params = {"lr_max": float(MODEL_TIERS[tier]["default_lr"])}
        params.update(overrides)
        return cls(**params)


class GPUPoolStore:
    """Compact GPU-resident storage of candidate pool tokens and masks (~30 MB per 1M records)."""

    def __init__(self, tokens: np.ndarray, loss_mask: np.ndarray, device: torch.device):
        self.tokens_u8 = torch.from_numpy(tokens.astype(np.uint8)).to(device, non_blocking=True)
        self.mask_u8 = torch.from_numpy(loss_mask.astype(np.uint8)).to(device, non_blocking=True)
        self.device = device
        self.size = int(tokens.shape[0])

    def gather(self, indices: np.ndarray | torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(indices, np.ndarray):
            idx_t = torch.from_numpy(indices).to(self.device, dtype=torch.long, non_blocking=True)
        else:
            idx_t = indices.to(self.device, dtype=torch.long)
        return self.tokens_u8.index_select(0, idx_t).long(), self.mask_u8.index_select(0, idx_t).float()


def advance_one_step(
    model: CausalTransformer,
    optimizer: torch.optim.Optimizer,
    batch_fn: Callable[[int], Tuple[torch.Tensor, torch.Tensor]],
    step: int,
    cfg: TrainConfig,
    device: torch.device,
) -> Tuple[float, float]:
    """Execute one WSD optimizer step and return (scalar_loss, lr_multiplier)."""
    amp_dtype = torch.bfloat16 if (cfg.use_bf16 and device.type == "cuda") else torch.float32
    use_amp = cfg.use_bf16 and device.type == "cuda"

    mult = wsd_lr_multiplier(step, cfg.total_steps, cfg.warmup_frac, cfg.decay_start_frac, cfg.min_lr_ratio)
    set_optimizer_lr(optimizer, cfg.lr_max, mult)

    toks, mask = batch_fn(step)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        loss = compute_masked_seq_loss(model(toks[:, :-1]), toks, mask)
    loss.backward()
    if cfg.grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optimizer.step()
    return float(loss.detach().cpu()), mult


def train_model(
    model: CausalTransformer,
    batch_fn: Callable[[int], Tuple[torch.Tensor, torch.Tensor]],
    cfg: TrainConfig,
    device: torch.device,
    eval_fn: Optional[Callable[[CausalTransformer, int], Dict]] = None,
    step_callback: Optional[Callable[[CausalTransformer, int], None]] = None,
) -> Dict:
    """Run full training for cfg.total_steps steps and collect eval snapshots & timing."""
    model.to(device)
    model.train()

    param_groups = model.get_optimizer_param_groups(cfg.lr_max, weight_decay=cfg.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, betas=cfg.betas, fused=(device.type == "cuda"))

    eval_step_set = set(cfg.eval_steps)
    eval_history: Dict[int, Dict] = {}
    loss_log: List[Tuple[int, float]] = []
    log_every = max(1, cfg.total_steps // 50)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_start = time.perf_counter()
    eval_time = 0.0
    cb_time = 0.0

    for step in range(cfg.total_steps):
        loss_val, _ = advance_one_step(model, optimizer, batch_fn, step, cfg, device)
        step_1 = step + 1
        if step_1 % log_every == 0 or step_1 == cfg.total_steps:
            loss_log.append((step_1, loss_val))

        if step_callback is not None:
            t0 = time.perf_counter()
            step_callback(model, step_1)
            cb_time += time.perf_counter() - t0

        if step_1 in eval_step_set and eval_fn is not None:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model.eval()
            eval_history[step_1] = eval_fn(model, step_1)
            model.train()
            if device.type == "cuda":
                torch.cuda.synchronize()
            eval_time += time.perf_counter() - t0

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_total = time.perf_counter() - t_start
    return {
        "loss_log": loss_log,
        "eval_history": eval_history,
        "train_step_time_sec": max(0.0, wall_total - eval_time),
        "callback_time_sec": cb_time,
        "eval_time_sec": eval_time,
        "wall_total_sec": wall_total,
    }


def train_online_with_decay_forks(
    model: CausalTransformer,
    sampler,
    cfg: TrainConfig,
    device: torch.device,
    eval_fn: Callable[[CausalTransformer, int], Dict],
    decay_modes: Tuple[str, ...] = ("none", "switch", "lr_ramp"),
) -> Dict[str, Dict]:
    """
    Train the shared adaptive prefix [0, decay_start) once, then fork exact model,
    optimizer, RNG, and sampler state across decay-phase within-bucket relaxation modes:
      - "none":    unchanged adaptive sampling through decay
      - "switch":  set within-bucket exponent tilde_gamma = 0.5 during decay
      - "lr_ramp": interpolate tilde_gamma = 0.5 + r_lr(t) * (gamma - 0.5) during decay
    Across-bucket weights w_c(t) remain adaptive in all modes.
    """
    model.to(device)
    model.train()
    param_groups = model.get_optimizer_param_groups(cfg.lr_max, weight_decay=cfg.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, betas=cfg.betas, fused=(device.type == "cuda"))

    cut = int(round(cfg.decay_start_frac * cfg.total_steps))
    end = cfg.total_steps
    eval_set = set(cfg.eval_steps)
    log_every = max(1, cfg.total_steps // 50)

    prefix_evals: Dict[int, Dict] = {}
    prefix_losses: List[Tuple[int, float]] = []

    for step in range(cut):
        loss_val, _ = advance_one_step(model, optimizer, sampler.batch_fn, step, cfg, device)
        t1 = step + 1
        if t1 % log_every == 0 or t1 == cut:
            prefix_losses.append((t1, loss_val))
        sampler.step_callback(model, t1)
        if t1 in eval_set:
            model.eval()
            prefix_evals[t1] = eval_fn(model, t1)
            model.train()

    cpu_rng = torch.get_rng_state()
    gpu_rng = torch.cuda.get_rng_state() if device.type == "cuda" else None

    results: Dict[str, Dict] = {}
    for mode in decay_modes:
        assert mode in ("none", "switch", "lr_ramp"), f"Unknown decay mode: {mode}"
        torch.set_rng_state(cpu_rng)
        if gpu_rng is not None:
            torch.cuda.set_rng_state(gpu_rng)
        m_b, opt_b = deepcopy((model, optimizer))
        s_b = deepcopy(sampler, {id(sampler.partition): sampler.partition, id(sampler.pool_store): sampler.pool_store})
        evals_b = deepcopy(prefix_evals)
        losses_b = list(prefix_losses)

        t0 = time.perf_counter()
        for step in range(cut, end):
            r_lr = wsd_lr_multiplier(step, end, cfg.warmup_frac, cfg.decay_start_frac, cfg.min_lr_ratio)
            if mode != "none":
                coeff = r_lr if mode == "lr_ramp" else 0.0
                tilde_gamma = 0.5 + coeff * (s_b.gamma - 0.5)
                s_b.apply_within_bucket_exponents(tilde_gamma)
            loss_val, _ = advance_one_step(m_b, opt_b, s_b.batch_fn, step, cfg, device)
            t1 = step + 1
            if t1 % log_every == 0 or t1 == end:
                losses_b.append((t1, loss_val))
            s_b.step_callback(m_b, t1)
            if t1 in eval_set:
                m_b.eval()
                evals_b[t1] = eval_fn(m_b, t1)
                m_b.train()

        results[mode] = {
            "eval_history": evals_b,
            "loss_log": losses_b,
            "trajectory": s_b.trajectory,
            "sampled_schedule": s_b.sampled_schedule,
            "sampler": s_b,
            "branch_sec": time.perf_counter() - t0,
        }
    return results


# =============================================================================
# 3. Exact Zero-Variance Evaluators
# =============================================================================

@torch.no_grad()
def _eval_ce_and_rollout(
    model: CausalTransformer,
    tokens_np: np.ndarray,
    loss_mask_np: np.ndarray,
    prefix_len: int,
    gen_len: int,
    device: torch.device,
    batch_size: int = 2048,
    use_bf16: bool = True,
) -> Dict[str, np.ndarray]:
    """Compute exact per-sequence normalized CE (CE / log 16) and greedy rollout predictions."""
    n = len(tokens_np)
    ce_norm = np.empty(n, dtype=np.float64)
    gen_preds = np.empty((n, gen_len), dtype=np.int64)

    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
    use_amp = use_bf16 and device.type == "cuda"

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        toks = torch.from_numpy(tokens_np[start:end]).to(device, dtype=torch.long)
        mask = torch.from_numpy(loss_mask_np[start:end]).to(device, dtype=torch.float32)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(toks[:, :-1])
        logits_f32 = logits.float()
        targets, m = toks[:, 1:], mask[:, 1:]
        B, Tm1, V = logits_f32.shape
        ce_tok = F.cross_entropy(
            logits_f32.reshape(B * Tm1, V), targets.reshape(B * Tm1), reduction="none"
        ).view(B, Tm1)
        seq_ce_nats = (ce_tok * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        ce_norm[start:end] = (seq_ce_nats / FOUR_LN2).cpu().numpy()

        seq = toks[:, :prefix_len].clone()
        preds_chunk = []
        for _ in range(gen_len):
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out_l = model(seq)
            next_tok = out_l[:, -1, :].argmax(dim=-1, keepdim=True)
            preds_chunk.append(next_tok)
            seq = torch.cat([seq, next_tok], dim=1)
        gen_preds[start:end] = torch.cat(preds_chunk, dim=1).cpu().numpy()

    return {"ce_norm": ce_norm, "gen_preds": gen_preds}


class BenchmarkEvaluator:
    """Zero-variance evaluator computing Rule OOD, Fact H/M/T, Overconfidence, and Transfer Acc."""

    def __init__(self, world: BenchmarkWorld, device: torch.device, eval_batch_size: int = 2048):
        self.world = world
        self.device = device
        self.eval_batch_size = eval_batch_size
        self.eval_sets = world.build_eval_sets()

        tr_ranks = world.eid_to_rank[world.trainable_eids]
        self.tr_head_mask = tr_ranks < 128
        self.tr_mid_mask = (tr_ranks >= 128) & (tr_ranks < 1024)
        self.tr_tail_mask = tr_ranks >= 1024

    @torch.no_grad()
    def evaluate(self, model: CausalTransformer) -> Dict:
        model.eval()
        w = self.world
        res: Dict = {}

        # 1. Rule OOD
        ro = self.eval_sets["rule_ood"]
        ro_out = _eval_ce_and_rollout(
            model, ro["tokens"], ro["loss_mask"], ro["prefix_len"], 4, self.device, self.eval_batch_size
        )
        em_vec = np.all((ro_out["gen_preds"] - VAL_OFFSET) == ro["target_hex"], axis=1).astype(np.float64)
        n_rt = w.cfg.num_rule_test
        per_rule_em = [float(em_vec[r * n_rt : (r + 1) * n_rt].mean()) for r in range(NUM_RULES)]
        per_rule_ce = [float(ro_out["ce_norm"][r * n_rt : (r + 1) * n_rt].mean()) for r in range(NUM_RULES)]

        res["rule_ood_per_rule_em"] = per_rule_em
        res["rule_ood_per_rule_bits"] = per_rule_ce
        res["rule_ood_macro_em"] = float(np.mean(per_rule_em))
        res["rule_ood_head_em"] = float(np.mean([per_rule_em[r] for r in w.head_rules]))
        res["rule_ood_mid_em"] = float(np.mean([per_rule_em[r] for r in w.mid_rules]))
        res["rule_ood_tail_em"] = float(np.mean([per_rule_em[r] for r in w.tail_rules]))

        # 2. Trainable facts (Head / Mid / Tail)
        ft = self.eval_sets["fact_trainable"]
        ft_out = _eval_ce_and_rollout(
            model, ft["tokens"], ft["loss_mask"], ft["prefix_len"], 4, self.device, self.eval_batch_size
        )
        ft_em_all = np.all((ft_out["gen_preds"] - VAL_OFFSET) == ft["target_hex"], axis=1).astype(np.float64)
        ft_em_ent = ft_em_all.reshape(len(w.trainable_eids), ft["num_templates"]).mean(axis=1)
        res["fact_p_em"] = float(np.sum(w.p_ent_trainable * ft_em_ent))
        res["fact_macro_em"] = float(ft_em_ent.mean())
        res["fact_head_em"] = float(ft_em_ent[self.tr_head_mask].mean())
        res["fact_mid_em"] = float(ft_em_ent[self.tr_mid_mask].mean())
        res["fact_tail_em"] = float(ft_em_ent[self.tr_tail_mask].mean())

        # 3. Unseen-fact overconfidence: CE_unseen / log(16) - 1
        fu = self.eval_sets["fact_unseen"]
        fu_out = _eval_ce_and_rollout(
            model, fu["tokens"], fu["loss_mask"], fu["prefix_len"], 4, self.device, self.eval_batch_size
        )
        res["fact_unseen_bits"] = float(fu_out["ce_norm"].mean())
        res["ood_overconfidence"] = float(fu_out["ce_norm"].mean() - 1.0)

        # 4. Compositional transfer (popularity-weighted primary + equal-weight secondary)
        ct = self.eval_sets["comp_transfer"]
        two_step = ct["two_step"]
        gen_len = 9 if two_step else 4
        ct_out = _eval_ce_and_rollout(
            model, ct["tokens"], ct["loss_mask"], ct["prefix_len"], gen_len, self.device, self.eval_batch_size
        )
        n_tf = len(w.transfer_eids)
        p_tf = w.p_ent_transfer

        if two_step:
            v_em = np.all((ct_out["gen_preds"][:, 0:4] - VAL_OFFSET) == ct["target_v_hex"], axis=1).astype(np.float64)
            mid_ok = (ct_out["gen_preds"][:, 4] == MID_ID).astype(np.float64)
            y_em = np.all((ct_out["gen_preds"][:, 5:9] - VAL_OFFSET) == ct["target_y_hex"], axis=1).astype(np.float64)
            both_mat = (v_em * mid_ok * y_em).reshape(NUM_RULES, n_tf)
            res["comp_full_chain_em"] = float(np.mean([float(np.sum(p_tf * both_mat[r])) for r in range(NUM_RULES)]))
        else:
            y_em = np.all((ct_out["gen_preds"] - VAL_OFFSET) == ct["target_y_hex"], axis=1).astype(np.float64)

        em_mat = y_em.reshape(NUM_RULES, n_tf)
        per_rule_p = [float(np.sum(p_tf * em_mat[r])) for r in range(NUM_RULES)]
        per_rule_macro = [float(em_mat[r].mean()) for r in range(NUM_RULES)]

        res["comp_transfer_em"] = float(np.mean(per_rule_p))
        res["comp_transfer_per_rule_em"] = per_rule_p
        res["comp_transfer_macro_ent_em"] = float(np.mean(per_rule_macro))
        return res


class AdversarialEvaluator:
    """Separated evaluator for adversarial pools (4 true rules + 4 random lookup tables)."""

    def __init__(
        self,
        world: BenchmarkWorld,
        pool_adv: Dict[str, np.ndarray],
        true_rules: List[int],
        random_rules: List[int],
        perms: Dict[int, np.ndarray],
        device: torch.device,
        eval_batch_size: int = 2048,
    ):
        self.base_eval = BenchmarkEvaluator(world, device=device, eval_batch_size=eval_batch_size)
        self.true_rules = list(true_rules)
        self.random_rules = list(random_rules)
        self.device = device
        self.eval_batch_size = eval_batch_size

        st, rids, xints = pool_adv["stream_type"], pool_adv["rule_id"], pool_adv["x_int"]
        M = world.cfg.num_templates
        hot_k = min(world.cfg.rule_hot_support, len(world.rule_train_ints))
        self.hot_k, self.M = hot_k, M

        hot_r_list, hot_x_list, hot_y_list, hot_t_list = [], [], [], []
        self.hot_weights_by_r: Dict[int, np.ndarray] = {}
        for r in self.random_rules:
            hot_x_ints = world.rule_train_ints[world.rule_train_order_per_rule[r, :hot_k]]
            hot_x_hex = int_to_hex4(hot_x_ints)
            hot_y_hex = int_to_hex4(perms[r][hot_x_ints])

            idx_r = np.where((st == STREAM_RULE) & (rids == r))[0]
            ux, ucnt = np.unique(xints[idx_r], return_counts=True)
            cnt_map = dict(zip(ux.tolist(), ucnt.tolist()))
            w_hot = np.array([float(cnt_map.get(int(xv), 0)) for xv in hot_x_ints], dtype=np.float64)
            self.hot_weights_by_r[r] = w_hot / max(1e-12, w_hot.sum())

            hot_r_list.append(np.full(hot_k * M, r, dtype=np.int64))
            hot_x_list.append(np.repeat(hot_x_hex, M, axis=0))
            hot_y_list.append(np.repeat(hot_y_hex, M, axis=0))
            hot_t_list.append(np.tile(np.arange(M, dtype=np.int64), hot_k))

        self.hot_toks, self.hot_mask = encode_rule_batch(
            np.concatenate(hot_r_list),
            np.concatenate(hot_x_list, axis=0),
            np.concatenate(hot_y_list, axis=0),
            np.concatenate(hot_t_list),
        )
        self.hot_target_hex = np.concatenate(hot_y_list, axis=0)

    @torch.no_grad()
    def evaluate(self, model: CausalTransformer) -> Dict:
        res = self.base_eval.evaluate(model)
        per_r_em = res["rule_ood_per_rule_em"]
        per_c_em = res["comp_transfer_per_rule_em"]

        res["true_rule_ood_macro_em"] = float(np.mean([per_r_em[r] for r in self.true_rules]))
        res["true_comp_transfer_p_em"] = float(np.mean([per_c_em[r] for r in self.true_rules]))

        hot_out = _eval_ce_and_rollout(
            model, self.hot_toks, self.hot_mask, 9, 4, self.device, self.eval_batch_size
        )
        hot_em_all = np.all((hot_out["gen_preds"] - VAL_OFFSET) == self.hot_target_hex, axis=1).astype(np.float64)
        hot_em_mat = hot_em_all.reshape(len(self.random_rules), self.hot_k, self.M).mean(axis=2)
        hot_p = [float(np.sum(self.hot_weights_by_r[r] * hot_em_mat[i])) for i, r in enumerate(self.random_rules)]
        res["pseudo_rule_hot192_p_em"] = float(np.mean(hot_p))
        return res
