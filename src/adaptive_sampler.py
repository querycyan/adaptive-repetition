"""
Label-Free Online Adaptive Reweighting (adaptive_sampler.py)
============================================================
Implements the coupled transfer-ratio controller from Section 3 of the paper:
  1. Unlabeled template clustering: clusters raw (tokens, loss_mask, seq_len)
     into K anonymous buckets and merges functionally equivalent templates
     without reading any stream/rule/entity metadata.
  2. Zero-exposure probes: reserves 64 seen-item probes (S_self) and 64 strictly
     unexposed held-out probes (S_xfer) per bucket (excluding warmup keys).
  3. Online update every delta_t steps:
       rho_hat_c(t) = (Delta_xfer_c + lam * (1 - gamma_bar)) / (max(Delta_self_c, Delta_xfer_c) + lam)
       gamma_c(t)   = (1 - eta) * gamma_c(t - dt) + eta * (1 - rho_hat_c(t))
       q_c(u | t)  propto freq_c(u)^gamma_c(t)
       w_c(t)       = (K * p_c)^gamma_c(t) / sum_j (K * p_j)^gamma_j(t)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from samplers import WSDProtocol
from train import GPUPoolStore


LN2 = math.log(2.0)


# =============================================================================
# 1. Anonymous Structural Clustering & Zero-Exposure Probe Construction
# =============================================================================

@dataclass
class AnonymousBucket:
    bucket_id: int
    p_nat: float
    n_records_total: int
    n_unique_total: int
    shape: Tuple[int, int]             # (seq_len, target_len)
    n_merged_raw: int
    train_inst_freqs: np.ndarray       # float64 [U_train]
    train_rec_offsets: np.ndarray      # int64 [U_train + 1]
    train_rec_indices: np.ndarray      # int32 [N_train_recs]
    self_probe_indices: np.ndarray     # int32 [n_probe_c]
    xfer_probe_indices: np.ndarray     # int32 [n_probe_c]
    all_rec_indices: np.ndarray        # int32 [n_records_total]
    unique_counts: np.ndarray          # int64 [n_unique_total]


@dataclass
class AnonymousPoolPartition:
    buckets: List[AnonymousBucket]
    n_raw_buckets: int
    all_self_probe_indices: np.ndarray
    all_xfer_probe_indices: np.ndarray
    probe_offsets: np.ndarray
    pool_bucket_id: np.ndarray
    pool_anon_inst_id: np.ndarray
    total_unique_instances: int
    warmup_exclusion_enabled: bool

    @property
    def K(self) -> int:
        return len(self.buckets)

    @property
    def p_nat_vec(self) -> np.ndarray:
        return np.array([b.p_nat for b in self.buckets], dtype=np.float64)


def build_anonymous_buckets_and_probes(
    tokens: np.ndarray,
    loss_mask: np.ndarray,
    seq_len: np.ndarray,
    n_probe: int = 64,
    seed: int = 0,
    df_min: float = 0.02,
    df_univ: float = 0.999,
    min_shared_merge: int = 2,
    match_rate_merge: float = 0.95,
    exclude_warmup_indices: Optional[np.ndarray] = None,
) -> AnonymousPoolPartition:
    """
    Cluster raw sequences into anonymous template buckets and build per-bucket
    seen (S_self) and zero-exposure held-out (S_xfer) probes using ONLY
    (tokens, loss_mask, seq_len).
    """
    toks = np.asarray(tokens, dtype=np.int64)
    mask = np.asarray(loss_mask, dtype=np.float32)
    slen = np.asarray(seq_len, dtype=np.int64)
    N, L = toks.shape
    vocab_max = int(toks.max()) + 1
    assert vocab_max <= 255

    # 1. Exact-sequence deduplication for unbiased document frequencies
    tok_u8 = toks.astype(np.uint8)
    row_view = np.ascontiguousarray(tok_u8).view(np.dtype((np.void, L))).ravel()
    _, first_idx = np.unique(row_view, return_index=True)
    utoks, umask, Nu = toks[first_idx], mask[first_idx], len(first_idx)

    # 2. Identify target vocabulary, universal punctuation, and structural template tokens
    is_target_tok = np.zeros(vocab_max, dtype=bool)
    is_target_tok[np.unique(utoks[umask > 0.5])] = True

    first_tgt_u = np.argmax(umask > 0.5, axis=1)
    pos = np.arange(L)[None, :]
    upref = pos < first_tgt_u[:, None]

    df_u = np.zeros(vocab_max, dtype=np.float64)
    for v in range(vocab_max):
        df_u[v] = float(((utoks == v) & upref).any(axis=1).sum()) / float(Nu)

    univ_tokens = np.where(df_u >= df_univ)[0]
    skel_tokens = np.where((~is_target_tok) & (df_u > df_min) & (df_u < df_univ))[0]
    is_skel = np.zeros(vocab_max, dtype=bool)
    is_skel[skel_tokens] = True
    is_univ = np.zeros(vocab_max, dtype=bool)
    is_univ[univ_tokens] = True

    # 3. Extract raw template keys, canonical content signatures, and target signatures
    first_tgt_all = np.argmax(mask > 0.5, axis=1)
    tgt_len_all = (mask > 0.5).sum(axis=1)
    pref_all = pos < first_tgt_all[:, None]
    tgt_mask_all = mask > 0.5

    skel_mask = pref_all & is_skel[toks]
    cont_mask = pref_all & (~is_skel[toks]) & (~is_univ[toks])

    max_skel = max(1, int(skel_mask.sum(axis=1).max()))
    skel_arr = np.where(skel_mask, toks, 255).astype(np.uint8)
    skel_arr.sort(axis=1)
    skel_key_arr = np.column_stack(
        [slen.astype(np.uint8), tgt_len_all.astype(np.uint8), skel_arr[:, :max_skel]]
    )
    skel_view = np.ascontiguousarray(skel_key_arr).view(np.dtype((np.void, skel_key_arr.shape[1]))).ravel()
    uniq_skel, inv_skel = np.unique(skel_view, return_inverse=True)
    n_raw = len(uniq_skel)

    max_cont = max(1, int(cont_mask.sum(axis=1).max()))
    has_tgt_cont = (cont_mask & is_target_tok[toks]).any(axis=1)
    order_c = np.argsort(~cont_mask, axis=1, kind="mergesort")
    cont_packed = np.take_along_axis(
        np.where(cont_mask, toks, 255).astype(np.uint8), order_c, axis=1
    )[:, :max_cont]
    non_tgt_rows = ~has_tgt_cont
    if np.any(non_tgt_rows):
        cont_packed[non_tgt_rows] = np.sort(cont_packed[non_tgt_rows], axis=1)
    cont_view = np.ascontiguousarray(cont_packed).view(np.dtype((np.void, max_cont))).ravel()

    max_tgt = max(1, int(tgt_mask_all.sum(axis=1).max()))
    order_t = np.argsort(~tgt_mask_all, axis=1, kind="mergesort")
    tgt_packed = np.take_along_axis(
        np.where(tgt_mask_all, toks, 255).astype(np.uint8), order_t, axis=1
    )[:, :max_tgt]
    tgt_view = np.ascontiguousarray(tgt_packed).view(np.dtype((np.void, max_tgt))).ravel()

    # 4. Merge functionally equivalent templates (differing by 1 template token, matching x -> y)
    raw_maps: List[Dict[bytes, bytes]] = []
    raw_shapes: List[Tuple[int, int]] = []
    raw_skel_sets: List[frozenset] = []
    raw_indices: List[np.ndarray] = []

    for b in range(n_raw):
        idx_b = np.where(inv_skel == b)[0]
        raw_indices.append(idx_b)
        row0 = skel_key_arr[idx_b[0]]
        raw_shapes.append((int(row0[0]), int(row0[1])))
        raw_skel_sets.append(frozenset(int(x) for x in row0[2:] if x != 255))
        uc, first_u = np.unique(cont_view[idx_b], return_index=True)
        raw_maps.append(dict(zip(uc.tolist(), tgt_view[idx_b[first_u]].tolist())))

    parent = list(range(n_raw))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n_raw):
        for j in range(i + 1, n_raw):
            if raw_shapes[i] != raw_shapes[j] or len(raw_skel_sets[i] ^ raw_skel_sets[j]) != 2:
                continue
            shared = raw_maps[i].keys() & raw_maps[j].keys()
            if len(shared) < min_shared_merge:
                continue
            matches = sum(1 for k in shared if raw_maps[i][k] == raw_maps[j][k])
            if (matches / float(len(shared))) >= match_rate_merge:
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[rj] = ri

    merged_raw_groups: Dict[int, List[int]] = {}
    for b in range(n_raw):
        merged_raw_groups.setdefault(_find(b), []).append(b)

    group_list = []
    for root, members in merged_raw_groups.items():
        idx_all = np.concatenate([raw_indices[m] for m in members])
        idx_all.sort()
        group_list.append((len(idx_all), raw_shapes[root], min(members), members, idx_all))
    group_list.sort(key=lambda x: (-x[0], x[1], x[2]))

    # 5. Build per-bucket unique instance CSR tables & static S_xfer / S_self probes
    rng = np.random.default_rng(seed)
    buckets: List[AnonymousBucket] = []
    all_self_list: List[np.ndarray] = []
    all_xfer_list: List[np.ndarray] = []
    probe_offsets = [0]

    pool_bucket_id = np.full(N, -1, dtype=np.int16)
    pool_anon_inst_id = np.full(N, -1, dtype=np.int32)
    global_inst_cursor = 0

    warmup_excl = exclude_warmup_indices is not None
    warm_mask_pool: Optional[np.ndarray] = None
    if warmup_excl:
        warm_flat = np.asarray(exclude_warmup_indices, dtype=np.int64).ravel()
        warm_mask_pool = np.zeros(N, dtype=bool)
        warm_mask_pool[warm_flat] = True

    for b_id, (n_rec, shape, _min_m, members, idx_all) in enumerate(group_list):
        c_sigs = cont_view[idx_all]
        sort_ord = np.argsort(c_sigs, kind="mergesort")
        idx_sorted = idx_all[sort_ord]
        sig_sorted = c_sigs[sort_ord]

        diff = np.empty(len(sig_sorted), dtype=bool)
        diff[0] = True
        diff[1:] = sig_sorted[1:] != sig_sorted[:-1]
        starts = np.where(diff)[0]
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = len(sig_sorted)
        counts = (ends - starts).astype(np.int64)
        U = len(counts)

        pool_bucket_id[idx_all] = int(b_id)
        local_u_of_sorted = np.repeat(np.arange(U, dtype=np.int32), counts)
        pool_anon_inst_id[idx_sorted] = np.int32(global_inst_cursor) + local_u_of_sorted
        global_inst_cursor += U

        if warmup_excl:
            assert warm_mask_pool is not None
            warm_in_sorted = warm_mask_pool[idx_sorted]
            warmup_seen_u = np.zeros(U, dtype=bool)
            if np.any(warm_in_sorted):
                warmup_seen_u[local_u_of_sorted[warm_in_sorted]] = True
            eligible_xfer_u = np.where(~warmup_seen_u)[0]
        else:
            warm_in_sorted = None
            eligible_xfer_u = np.arange(U, dtype=np.int64)

        assert len(eligible_xfer_u) >= 1
        np_c = min(n_probe, max(1, U // 4), len(eligible_xfer_u), max(1, U - 1))

        # S_xfer: low-frequency unexposed instances removed completely from training
        jitter = rng.random(len(eligible_xfer_u))
        low_local = np.lexsort((jitter, counts[eligible_xfer_u]))
        xfer_u = eligible_xfer_u[low_local[:np_c]]
        xfer_mask_u = np.zeros(U, dtype=bool)
        xfer_mask_u[xfer_u] = True

        xfer_probe_idx = np.empty(np_c, dtype=np.int32)
        for k_i, u_id in enumerate(xfer_u):
            s0, s1 = int(starts[u_id]), int(ends[u_id])
            xfer_probe_idx[k_i] = int(idx_sorted[int(rng.integers(s0, s1))])

        if warmup_excl and warm_in_sorted is not None and np.any(warm_in_sorted):
            warm_insts = pool_anon_inst_id[idx_sorted[warm_in_sorted]]
            assert np.intersect1d(pool_anon_inst_id[xfer_probe_idx], warm_insts).size == 0

        # S_self: frequency-proportional training instances (hold out 1 record when count >= 2)
        rem_u = np.where(~xfer_mask_u)[0]
        rem_probs = counts[rem_u].astype(np.float64)
        rem_probs /= rem_probs.sum()
        self_u = rem_u[rng.choice(len(rem_u), size=np_c, replace=False, p=rem_probs)]

        heldout_pos_by_u: Dict[int, int] = {}
        self_probe_idx = np.empty(np_c, dtype=np.int32)
        for k_i, u_id in enumerate(self_u):
            s0, s1 = int(starts[u_id]), int(ends[u_id])
            pick = int(rng.integers(s0, s1))
            self_probe_idx[k_i] = int(idx_sorted[pick])
            if (s1 - s0) >= 2:
                heldout_pos_by_u[int(u_id)] = pick

        train_inst_freqs = counts[rem_u].astype(np.float64)
        train_rec_chunks: List[np.ndarray] = []
        train_offsets = np.empty(len(rem_u) + 1, dtype=np.int64)
        cursor = 0
        for loc_i, u_id in enumerate(rem_u):
            train_offsets[loc_i] = cursor
            s0, s1 = int(starts[u_id]), int(ends[u_id])
            recs = idx_sorted[s0:s1]
            ho = heldout_pos_by_u.get(int(u_id), -1)
            if ho >= 0:
                rel = ho - s0
                if rel == 0:
                    recs = recs[1:]
                elif rel == len(recs) - 1:
                    recs = recs[:-1]
                else:
                    recs = np.concatenate([recs[:rel], recs[rel + 1 :]])
            train_rec_chunks.append(recs.astype(np.int32))
            cursor += len(recs)
        train_offsets[len(rem_u)] = cursor
        train_rec_indices = np.concatenate(train_rec_chunks)

        # Verify strict disjointness of S_xfer from training pool
        xfer_rec_all = np.concatenate([idx_sorted[starts[u] : ends[u]] for u in xfer_u])
        assert np.intersect1d(xfer_rec_all, train_rec_indices).size == 0

        buckets.append(
            AnonymousBucket(
                bucket_id=b_id,
                p_nat=float(n_rec) / float(N),
                n_records_total=int(n_rec),
                n_unique_total=int(U),
                shape=shape,
                n_merged_raw=len(members),
                train_inst_freqs=train_inst_freqs,
                train_rec_offsets=train_offsets,
                train_rec_indices=train_rec_indices,
                self_probe_indices=self_probe_idx,
                xfer_probe_indices=xfer_probe_idx,
                all_rec_indices=idx_all.astype(np.int32),
                unique_counts=counts.copy(),
            )
        )
        all_self_list.append(self_probe_idx)
        all_xfer_list.append(xfer_probe_idx)
        probe_offsets.append(probe_offsets[-1] + np_c)

    return AnonymousPoolPartition(
        buckets=buckets,
        n_raw_buckets=n_raw,
        all_self_probe_indices=np.concatenate(all_self_list).astype(np.int32),
        all_xfer_probe_indices=np.concatenate(all_xfer_list).astype(np.int32),
        probe_offsets=np.array(probe_offsets, dtype=np.int64),
        pool_bucket_id=pool_bucket_id,
        pool_anon_inst_id=pool_anon_inst_id,
        total_unique_instances=int(global_inst_cursor),
        warmup_exclusion_enabled=warmup_excl,
    )


def verify_bit_identical_histograms(
    part_clean: AnonymousPoolPartition,
    part_adv: AnonymousPoolPartition,
) -> bool:
    """Assert that every bucket shape, record count, and frequency histogram is bit-identical."""
    assert part_clean.K == part_adv.K

    def _sig(part: AnonymousPoolPartition) -> List[Tuple]:
        sigs = [
            (b.shape, b.n_records_total, b.n_unique_total, tuple(np.sort(b.unique_counts).tolist()))
            for b in part.buckets
        ]
        sigs.sort()
        return sigs

    assert _sig(part_clean) == _sig(part_adv), "Adversarial bucket histograms differ from clean pool"
    return True


def audit_buckets_against_pool(
    partition: AnonymousPoolPartition,
    pool: Dict[str, np.ndarray],
) -> Dict:
    """Post-hoc diagnostic audit verifying 100% bucket purity (never called by the sampler)."""
    st, rids = pool["stream_type"], pool["rule_id"]
    per_bucket = []
    all_pure = True
    seen = set()
    for b in partition.buckets:
        idx = b.all_rec_indices
        pairs = list(zip(st[idx].tolist(), rids[idx].tolist()))
        uniq = set(pairs)
        is_pure = len(uniq) == 1
        all_pure = all_pure and is_pure
        dom_st, dom_r = max(uniq, key=lambda p: pairs.count(p))
        seen.add((dom_st, dom_r))
        per_bucket.append({
            "bucket_id": b.bucket_id,
            "stream_type": int(dom_st),
            "rule_id": int(dom_r),
            "p_nat": b.p_nat,
            "n_probe": int(len(b.xfer_probe_indices)),
            "pure": is_pure,
        })
    return {
        "K": partition.K,
        "all_pure": all_pure,
        "n_distinct_true_groups": len(seen),
        "warmup_exclusion_enabled": bool(partition.warmup_exclusion_enabled),
        "n_probe_per_bucket": [int(len(b.xfer_probe_indices)) for b in partition.buckets],
        "per_bucket": per_bucket,
    }


# =============================================================================
# 2. Fast Batched Probe Evaluation (bits/tok)
# =============================================================================

@torch.no_grad()
def evaluate_probe_bits_per_tok(
    model: torch.nn.Module,
    pool_store: GPUPoolStore,
    probe_indices: np.ndarray,
    probe_offsets: np.ndarray,
    device: torch.device,
    use_bf16: bool = True,
    batch_size: int = 2048,
) -> np.ndarray:
    """Per-bucket mean cross-entropy in bits/tok over target positions (loss_mask == 1)."""
    was_training = model.training
    model.eval()

    n = len(probe_indices)
    seq_bits = np.empty(n, dtype=np.float64)
    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
    use_amp = use_bf16 and device.type == "cuda"

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        toks, mask = pool_store.gather(probe_indices[start:end])
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(toks[:, :-1])
        logits_f32 = logits.float()
        targets, m = toks[:, 1:], mask[:, 1:]
        B, Tm1, V = logits_f32.shape
        ce_tok = F.cross_entropy(
            logits_f32.reshape(B * Tm1, V), targets.reshape(B * Tm1), reduction="none"
        ).view(B, Tm1)
        seq_ce_nats = (ce_tok * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        seq_bits[start:end] = (seq_ce_nats / LN2).cpu().numpy()

    if was_training:
        model.train()

    K = len(probe_offsets) - 1
    return np.array(
        [float(seq_bits[int(probe_offsets[c]) : int(probe_offsets[c + 1])].mean()) for c in range(K)],
        dtype=np.float64,
    )


# =============================================================================
# 3. Coupled Transfer-Ratio Online Adaptive Sampler
# =============================================================================

@dataclass(frozen=True)
class AdaptiveConfig:
    t_base: int = 60                  # End of shared natural warmup
    update_steps: Tuple[int, ...] = ()
    lam: float = 0.20                 # Transfer-ratio smoothing prior (bits/tok)
    tau_gamma: float = 200.0          # EMA time constant (steps)
    gamma_prior: float = 0.50         # Neutral smoothing prior gamma_bar


def make_update_steps(
    protocol: WSDProtocol,
    delta_t: int,
    first_update_step: Optional[int] = None,
) -> Tuple[int, ...]:
    """Generate body-phase update steps strictly inside (warmup_steps, body_end_step)."""
    if first_update_step is None:
        first_update_step = 100 if protocol.total_steps >= 2000 else (protocol.warmup_steps + delta_t)
    steps = range(first_update_step, protocol.body_end_step, delta_t)
    return tuple(int(s) for s in steps if protocol.warmup_steps < s < protocol.body_end_step)


class AdaptiveSampler:
    """
    Stateful label-free online adaptive sampler plugging into train_model /
    train_online_with_decay_forks. Couples within-bucket exponents and
    across-bucket weights via Eq. (1)–(3) and verifies zero S_xfer exposure.
    """

    def __init__(
        self,
        partition: AnonymousPoolPartition,
        pool_store: GPUPoolStore,
        protocol: WSDProtocol,
        warmup_idx: np.ndarray,
        tail_idx: np.ndarray,
        cfg: AdaptiveConfig,
        sampler_seed: int,
        device: torch.device,
        use_bf16: bool = True,
        init_gamma_per_bucket: Optional[Sequence[float]] = None,
    ):
        assert warmup_idx.shape == (protocol.warmup_steps, protocol.batch_size)
        assert tail_idx.shape == (protocol.tail_steps, protocol.batch_size)

        self.partition = partition
        self.pool_store = pool_store
        self.protocol = protocol
        self.warmup_idx = warmup_idx.astype(np.int32, copy=False)
        self.tail_idx = tail_idx.astype(np.int32, copy=False)
        self.cfg = cfg
        self.device = device
        self.use_bf16 = use_bf16
        self.rng = np.random.default_rng(sampler_seed)

        self.K = partition.K
        self.p_nat = partition.p_nat_vec.copy()
        if init_gamma_per_bucket is not None:
            g0 = np.asarray(init_gamma_per_bucket, dtype=np.float64)
            assert g0.shape == (self.K,)
            self.gamma = np.clip(g0, 0.0, 1.0)
        else:
            self.gamma = np.full(self.K, float(cfg.gamma_prior), dtype=np.float64)

        # Direct coupled across-bucket weights: w_c = (K * p_c)^gamma_c / Z
        w_tilde0 = np.power(float(self.K) * self.p_nat, self.gamma)
        self.w = w_tilde0 / w_tilde0.sum()

        self.l_base: Optional[np.ndarray] = None
        self.last_update_step: int = int(cfg.t_base)
        self.update_step_set = set(int(s) for s in cfg.update_steps)

        self._seen_inst_counts = np.zeros(partition.total_unique_instances, dtype=np.int32)
        self._bucket_xfer_inst_ids = [
            partition.pool_anon_inst_id[b.xfer_probe_indices] for b in partition.buckets
        ]
        self._log_freqs = [np.log(b.train_inst_freqs.astype(np.float64)) for b in partition.buckets]
        self._bucket_cdf = np.empty(self.K, dtype=np.float64)
        self._inst_cdfs: List[np.ndarray] = [np.empty(1, dtype=np.float64) for _ in range(self.K)]
        self._rebuild_cdfs(within_gamma=self.gamma)

        self.sampled_schedule = np.empty((protocol.total_steps, protocol.batch_size), dtype=np.int32)
        self.trajectory: List[Dict] = []

    def _rebuild_cdfs(self, within_gamma: Optional[np.ndarray] = None) -> None:
        g_in = self.gamma if within_gamma is None else within_gamma
        w = np.clip(self.w, 1e-12, None)
        w = w / w.sum()
        self.w = w
        self._bucket_cdf = np.cumsum(w)
        self._bucket_cdf[-1] = 1.0

        for c in range(self.K):
            lf = float(g_in[c]) * self._log_freqs[c]
            lf = lf - lf.max()
            probs = np.exp(lf)
            probs /= probs.sum()
            cdf = np.cumsum(probs)
            cdf[-1] = 1.0
            self._inst_cdfs[c] = cdf

    def apply_within_bucket_exponents(self, tilde_gamma: np.ndarray) -> None:
        """Temporarily override within-bucket instance CDFs while keeping self.gamma & self.w intact."""
        self._rebuild_cdfs(within_gamma=np.asarray(tilde_gamma, dtype=np.float64))

    def _sample_body_batch_indices(self) -> np.ndarray:
        bs = self.protocol.batch_size
        u_b = self.rng.random(bs)
        b_ids = np.clip(np.searchsorted(self._bucket_cdf, u_b, side="right"), 0, self.K - 1)

        out = np.empty(bs, dtype=np.int32)
        for c in np.unique(b_ids):
            slots = np.where(b_ids == c)[0]
            m = len(slots)
            bkt = self.partition.buckets[int(c)]
            u_inst = self.rng.random(m)
            inst_ids = np.clip(
                np.searchsorted(self._inst_cdfs[int(c)], u_inst, side="right"),
                0,
                len(bkt.train_inst_freqs) - 1,
            )
            starts = bkt.train_rec_offsets[inst_ids]
            spans = bkt.train_rec_offsets[inst_ids + 1] - starts
            rel = np.minimum((self.rng.random(m) * spans).astype(np.int64), spans - 1)
            out[slots] = bkt.train_rec_indices[starts + rel]
        return out

    def batch_fn(self, step: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if step < self.protocol.warmup_steps:
            idx = self.warmup_idx[step]
        elif step >= self.protocol.body_end_step:
            idx = self.tail_idx[step - self.protocol.body_end_step]
        else:
            idx = self._sample_body_batch_indices()
        self.sampled_schedule[step] = idx
        np.add.at(self._seen_inst_counts, self.partition.pool_anon_inst_id[idx], 1)
        return self.pool_store.gather(idx)

    def assert_zero_probe_exposure(self, step_1: int) -> None:
        """Assert that held-out probe instances S_xfer have strictly zero training exposure."""
        if not self.partition.warmup_exclusion_enabled:
            return
        for c in range(self.K):
            x_cnts = self._seen_inst_counts[self._bucket_xfer_inst_ids[c]]
            assert np.all(x_cnts == 0), f"Held-out probe exposure leak at step {step_1} bucket {c}"

    def _measure_probes(self, model: torch.nn.Module) -> Tuple[np.ndarray, np.ndarray]:
        l_self = evaluate_probe_bits_per_tok(
            model, self.pool_store, self.partition.all_self_probe_indices,
            self.partition.probe_offsets, self.device, self.use_bf16,
        )
        l_xfer = evaluate_probe_bits_per_tok(
            model, self.pool_store, self.partition.all_xfer_probe_indices,
            self.partition.probe_offsets, self.device, self.use_bf16,
        )
        return l_self, l_xfer

    def step_callback(self, model: torch.nn.Module, step_1: int) -> None:
        cfg = self.cfg

        if step_1 == cfg.t_base:
            self.assert_zero_probe_exposure(step_1)
            l_self, l_xfer = self._measure_probes(model)
            self.l_base = l_xfer.copy()
            self.last_update_step = step_1
            self.trajectory.append({
                "step": int(step_1),
                "event": "baseline",
                "l_base": self.l_base.tolist(),
                "l_self": l_self.tolist(),
                "l_xfer": l_xfer.tolist(),
                "gamma": self.gamma.tolist(),
                "w": self.w.tolist(),
            })
            return

        if step_1 not in self.update_step_set:
            return

        assert self.l_base is not None
        self.assert_zero_probe_exposure(step_1)
        l_self, l_xfer = self._measure_probes(model)
        d_self = np.maximum(0.0, self.l_base - l_self)
        d_xfer = np.maximum(0.0, self.l_base - l_xfer)

        lam = float(cfg.lam)
        rho_hat = (d_xfer + lam * (1.0 - float(cfg.gamma_prior))) / (
            np.maximum(d_self, d_xfer) + lam
        )
        gamma_target = np.clip(1.0 - rho_hat, 0.0, 1.0)

        dt = max(1, step_1 - self.last_update_step)
        eta_g = 1.0 - math.exp(-float(dt) / float(cfg.tau_gamma))
        self.gamma = (1.0 - eta_g) * self.gamma + eta_g * gamma_target

        w_tilde = np.power(float(self.K) * self.p_nat, self.gamma)
        self.w = w_tilde / w_tilde.sum()

        self._rebuild_cdfs(within_gamma=self.gamma)
        self.last_update_step = step_1

        self.trajectory.append({
            "step": int(step_1),
            "event": "update",
            "dt": int(dt),
            "l_self": l_self.tolist(),
            "l_xfer": l_xfer.tolist(),
            "rho_hat": rho_hat.tolist(),
            "gamma": self.gamma.tolist(),
            "w": self.w.tolist(),
        })
