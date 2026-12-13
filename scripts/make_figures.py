"""
Publication Figure Generator & Table Verifier (scripts/make_figures.py)
=======================================================================
Dual-mode script generating all 5 paper figures (vector PDF + 300-DPI PNG)
and printing verified Table 1, Table 2, and paired significance statistics:

  1. Fast zero-GPU mode (default):
       python scripts/make_figures.py
     Reads the compact pre-computed `results/figure_data.json` (~180 KB) and
     renders all figures into `results/figures/` in ~2 seconds.

  2. Fresh-run aggregation mode:
       python scripts/make_figures.py --from-runs results/runs
     Aggregates outputs written by `scripts/run_experiments.py` into
     `results/figure_data_reproduced.json` (preserving the bundled
     `results/figure_data.json` unless `--out-data` overrides it) and renders
     fresh figures.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
from scipy import stats


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_JSON = REPO_ROOT / "results" / "figure_data.json"
DEFAULT_REPRODUCED_JSON = REPO_ROOT / "results" / "figure_data_reproduced.json"
DEFAULT_FIG_DIR = REPO_ROOT / "results" / "figures"

# Compatible with both NumPy 1.26 (np.trapz) and NumPy 2.x (np.trapezoid)
_TRAPEZOID = getattr(np, "trapezoid", None) or getattr(np, "trapz")

# Colorblind-safe Okabe-Ito publication palette
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_SKY = "#56B4E9"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_PURPLE = "#CC79A7"
C_NAVY = "#1B365D"
C_GRAY = "#666E76"
C_LGRAY = "#B8C0C8"
C_DARK = "#1F2428"


def apply_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#4A4F55",
        "axes.linewidth": 0.75,
        "axes.labelsize": 8.4,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelcolor": C_DARK,
        "axes.titlecolor": C_DARK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "xtick.color": "#33373B",
        "ytick.color": "#33373B",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "legend.fontsize": 7.2,
        "legend.frameon": False,
        "grid.color": "#E2E6EA",
        "grid.linewidth": 0.55,
        "grid.linestyle": "--",
        "lines.linewidth": 1.65,
        "lines.markersize": 4.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def mean_sd_ci(vals: List[float] | np.ndarray) -> Tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = arr.size
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)) if n > 1 else 0.0
    return m, sd, ci


def paired_test(a: List[float] | np.ndarray, b: List[float] | np.ndarray) -> Dict[str, float]:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    diff = aa - bb
    m, sd, ci = mean_sd_ci(diff)
    t_stat, p_val = stats.ttest_rel(aa, bb)
    return {
        "diff_mean": m, "diff_sd": sd, "diff_ci95": ci,
        "t": float(t_stat), "p": float(p_val),
        "wins": int(np.sum(diff > 0)), "n": int(diff.size),
    }


def trapz_time_avg(steps: List[int], vals: List[float]) -> float:
    x = np.asarray(steps, dtype=np.float64)
    y = np.asarray(vals, dtype=np.float64)
    return float(_TRAPEZOID(y, x) / (x[-1] - x[0]))


def save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.pdf", format="pdf")
    fig.savefig(fig_dir / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png")


# =============================================================================
# Optional Aggregator from Fresh `run_experiments.py` Outputs
# =============================================================================

def _r(vals, ndigits: int = 6):
    if isinstance(vals, (list, tuple, np.ndarray)):
        return [_r(x, ndigits) for x in vals]
    return round(float(vals), ndigits)


def aggregate_from_runs(runs_dir: Path) -> Dict:
    """Build compact figure_data schema from JSON files created by scripts/run_experiments.py."""
    sl = json.loads((runs_dir / "static_laws.json").read_text(encoding="utf-8"))
    cs = json.loads((runs_dir / "comp_sweep.json").read_text(encoding="utf-8"))
    lh = json.loads((runs_dir / "long_horizon.json").read_text(encoding="utf-8"))
    om = json.loads((runs_dir / "online_main.json").read_text(encoding="utf-8"))
    sc = json.loads((runs_dir / "start_convergence.json").read_text(encoding="utf-8"))
    tr = json.loads((runs_dir / "true_vs_random.json").read_text(encoding="utf-8"))

    worlds = sorted({r["world_id"] for r in sl["runs"].values()})
    n_w = len(worlds)
    steps_b = [200, 500, 900, 1300, 1700, 1800, 2000]
    steps_b_str = [str(s) for s in steps_b]
    out: Dict = {"meta": {"n_worlds": n_w, "steps_protocol_b": steps_b}}

    def sorted_runs(payload: Dict, tier: str, arm: str) -> List[Dict]:
        rows = [v for v in payload["runs"].values() if v["tier"] == tier and v["arm"] == arm]
        rows.sort(key=lambda r: r["world_id"])
        return rows

    # 1. Fig 1a
    fact_keys = ["fact_head_em", "fact_mid_em", "fact_tail_em"]
    rule_keys = ["rule_ood_head_em", "rule_ood_mid_em", "rule_ood_tail_em"]
    out["fig1a"] = {}
    for arm in ("natural", "rule_dedup_bal"):
        rows = sorted_runs(sl, "3M", arm)
        out["fig1a"][arm] = {
            "fact_tiers_pct": _r([[r["eval_history"]["2000"][k] * 100.0 for r in rows] for k in fact_keys]),
            "rule_tiers_pct": _r([[r["eval_history"]["2000"][k] * 100.0 for r in rows] for k in rule_keys]),
        }

    # 2. Protocol A Static Laws
    out["protocol_a_static"] = {}
    for tier in ("800K", "3M"):
        out["protocol_a_static"][tier] = {}
        for arm in ("natural", "rule_dedup_bal", "fact_flat_075", "freq_soft_dedup"):
            rows = sorted_runs(sl, tier, arm)
            out["protocol_a_static"][tier][arm] = {
                "acc_2000": _r([r["eval_history"]["2000"]["comp_transfer_em"] * 100.0 for r in rows]),
                "overconf_2000": _r([r["eval_history"]["2000"]["ood_overconfidence"] for r in rows]),
            }

    # 3. Protocol A Compositional Sweep
    out["protocol_a_comp_sweep"] = {"shares": [10, 24, 40, 70]}
    for tier in ("800K", "3M"):
        out["protocol_a_comp_sweep"][tier] = {}
        for arm in ("rule_bal_10", "rule_bal_24", "rule_bal_40", "rule_bal_70"):
            rows = sorted_runs(cs, tier, arm)
            out["protocol_a_comp_sweep"][tier][arm] = {
                "acc_2000": _r([r["eval_history"]["2000"]["comp_transfer_em"] * 100.0 for r in rows]),
                "macro_ent_2000": _r([r["eval_history"]["2000"]["comp_transfer_macro_ent_em"] * 100.0 for r in rows]),
                "overconf_2000": _r([r["eval_history"]["2000"]["ood_overconfidence"] for r in rows]),
            }

    # 4. Long-horizon 8,000
    out["long_horizon_8000"] = {}
    for arm in ("natural", "freq_soft_dedup", "rule_bal_24", "adaptive"):
        rows = sorted_runs(lh, "3M", arm)
        out["long_horizon_8000"][arm] = {
            "acc_8000": _r([r["eval_history"]["8000"]["comp_transfer_em"] * 100.0 for r in rows]),
            "overconf_8000": _r([r["eval_history"]["8000"]["ood_overconfidence"] for r in rows]),
        }

    # 5. Protocol B Main
    out["protocol_b_main"] = {"steps": steps_b, "methods": {}}
    for arm in (
        "natural", "freq_soft_dedup", "rule_bal_24", "rule_bal_40",
        "rule_dedup_24", "fixed_0.50", "adaptive", "adaptive_switch", "adaptive_lr_ramp",
    ):
        rows = sorted_runs(om, "3M", arm)
        out["protocol_b_main"]["methods"][arm] = {
            "acc_by_step": _r([[r["eval_history"][s]["comp_transfer_em"] * 100.0 for s in steps_b_str] for r in rows]),
            "overconf_2000": _r([r["eval_history"]["2000"]["ood_overconfidence"] for r in rows]),
        }

    # 6. Fig 3b Start Convergence
    t_steps = None
    fg_by_s, fw_by_s, grp_by_s = {}, {}, {}
    for s_key in ("0.35", "0.50", "0.65"):
        rows = sorted_runs(sc, "3M", f"adaptive_{s_key}")
        grp = {"facts": [], "comp": [], "rules": []}
        fg, fw = [], []
        for r in rows:
            w = r["world_id"]
            per_b = sc["meta"]["bucket_audits"][f"w{w}"]["per_bucket"]
            f_idx = [b["bucket_id"] for b in per_b if b["stream_type"] == 0]
            r_idx = [b["bucket_id"] for b in per_b if b["stream_type"] == 1]
            c_idx = [b["bucket_id"] for b in per_b if b["stream_type"] == 2]
            traj = r["trajectory"]
            if t_steps is None:
                t_steps = [int(e["step"]) for e in traj]
            gam = np.array([e["gamma"] for e in traj], dtype=np.float64)
            ws = np.array([e["w"] for e in traj], dtype=np.float64)
            fg.append(gam)
            fw.append(ws)
            grp["facts"].append(gam[:, f_idx].mean(axis=1))
            grp["rules"].append(gam[:, r_idx].mean(axis=1))
            grp["comp"].append(gam[:, c_idx].mean(axis=1))
        fg_by_s[s_key], fw_by_s[s_key], grp_by_s[s_key] = np.array(fg), np.array(fw), grp

    dgam = np.abs(fg_by_s["0.35"] - fg_by_s["0.65"]).mean(axis=(0, 2))
    tv = 0.5 * np.abs(fw_by_s["0.35"] - fw_by_s["0.65"]).sum(axis=2).mean(axis=0)
    out["fig3b_convergence"] = {
        "steps": t_steps,
        "abs_dgamma_035_065": _r(dgam),
        "tv_w_035_065": _r(tv),
        "starts": {},
    }
    for s_key in ("0.35", "0.50", "0.65"):
        ra = sorted_runs(sc, "3M", f"adaptive_{s_key}")
        rf = sorted_runs(sc, "3M", f"fixed_{s_key}")
        out["fig3b_convergence"]["starts"][s_key] = {
            "group_gamma": {k: _r(v) for k, v in grp_by_s[s_key].items()},
            "acc_2000_adaptive": _r([r["eval_history"]["2000"]["comp_transfer_em"] * 100.0 for r in ra]),
            "overconf_2000_adaptive": _r([r["eval_history"]["2000"]["ood_overconfidence"] for r in ra]),
            "acc_2000_fixed": _r([r["eval_history"]["2000"]["comp_transfer_em"] * 100.0 for r in rf]),
            "overconf_2000_fixed": _r([r["eval_history"]["2000"]["ood_overconfidence"] for r in rf]),
        }

    # 7. Fig 4 True vs Random
    true_g, rand_g, fact_g, true_gw, rand_gw, true_w, rand_w, fact_w = [], [], [], [], [], [], [], []
    for r in sorted_runs(tr, "3M", "adaptive"):
        w = r["world_id"]
        per_b = tr["meta"]["world_info"][f"w{w}"]["bucket_audit"]["per_bucket"]
        last = r["trajectory"][-1]
        gam_end, w_end = last["gamma"], last["w"]
        tv_w, rv_w = [], []
        tw, rw, fw_v = 0.0, 0.0, 0.0
        for b in per_b:
            bid = b["bucket_id"]
            if b["stream_type"] == 0:
                fact_g.append(gam_end[bid]); fw_v += w_end[bid]
            elif b["stream_type"] == 1:
                if b["is_random_rule"]:
                    rand_g.append(gam_end[bid]); rv_w.append(gam_end[bid]); rw += w_end[bid]
                else:
                    true_g.append(gam_end[bid]); tv_w.append(gam_end[bid]); tw += w_end[bid]
        true_gw.append(float(np.mean(tv_w)))
        rand_gw.append(float(np.mean(rv_w)))
        true_w.append(tw * 100.0); rand_w.append(rw * 100.0); fact_w.append(fw_v * 100.0)

    steps_act = [200, 500, 900, 1300, 1700, 1800]
    outcomes = {}
    for arm in ("fixed_0.50", "uniform_rule_dedup", "adaptive", "adaptive_switch"):
        rows = sorted_runs(tr, "3M", arm)
        outcomes[arm] = {
            "true_comp_active_trapz": _r([
                trapz_time_avg(steps_act, [r["eval_history"][str(s)]["true_comp_transfer_p_em"] * 100.0 for s in steps_act])
                for r in rows
            ]),
            "true_comp_2000": _r([r["eval_history"]["2000"]["true_comp_transfer_p_em"] * 100.0 for r in rows]),
            "true_rule_ood_2000": _r([r["eval_history"]["2000"]["true_rule_ood_macro_em"] * 100.0 for r in rows]),
            "random_hot_mem_2000": _r([r["eval_history"]["2000"]["pseudo_rule_hot192_p_em"] * 100.0 for r in rows]),
            "fact_overconf_2000": _r([r["eval_history"]["2000"]["ood_overconfidence"] for r in rows]),
        }

    out["fig3c_true_vs_random"] = {
        "step1975_gamma": {
            "true_rules": _r(true_g), "random_rules": _r(rand_g), "facts": _r(fact_g),
            "true_world_means": _r(true_gw), "random_world_means": _r(rand_gw),
        },
        "step1975_mass_pct": {"true_rules": _r(true_w), "random_rules": _r(rand_w), "facts": _r(fact_w)},
        "outcomes": outcomes,
    }
    return out


# =============================================================================
# Plotting Functions (Figures 1–4)
# =============================================================================

def make_fig1(data: Dict, fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.20, 2.55), gridspec_kw={"width_ratios": [1.0, 1.08], "wspace": 0.34}
    )

    f_nat = np.asarray(data["fig1a"]["natural"]["fact_tiers_pct"], dtype=np.float64)
    r_nat = np.asarray(data["fig1a"]["natural"]["rule_tiers_pct"], dtype=np.float64)
    f_rdb = np.asarray(data["fig1a"]["rule_dedup_bal"]["fact_tiers_pct"], dtype=np.float64)
    r_rdb = np.asarray(data["fig1a"]["rule_dedup_bal"]["rule_tiers_pct"], dtype=np.float64)

    x_fact = np.array([0.0, 0.85, 1.70])
    x_rule = np.array([2.95, 3.80, 4.65])
    w = 0.33

    ax1.bar(x_fact - w / 2, f_nat.mean(axis=1), width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.55, alpha=0.88, zorder=3)
    ax1.bar(x_rule - w / 2, r_nat.mean(axis=1), width=w, color=C_VERM, edgecolor=C_DARK, lw=0.55, alpha=0.82, zorder=3)
    ax1.bar(x_fact + w / 2, f_rdb.mean(axis=1), width=w, color="#DCEBF7", edgecolor=C_BLUE, lw=0.8, hatch="///", zorder=3)
    ax1.bar(x_rule + w / 2, r_rdb.mean(axis=1), width=w, color="#FDE8DC", edgecolor=C_VERM, lw=0.8, hatch="///", zorder=3)

    rng = np.random.default_rng(42)
    for idx, x0 in enumerate(x_rule - w / 2):
        ax1.scatter(x0 + rng.uniform(-0.075, 0.075, size=r_nat.shape[1]), r_nat[idx], s=8, color=C_DARK, alpha=0.35, edgecolors="none", zorder=4)
    for arr, xs in ((f_nat, x_fact - w / 2), (f_rdb, x_fact + w / 2), (r_rdb, x_rule + w / 2)):
        for idx, x0 in enumerate(xs):
            _, _, ci = mean_sd_ci(arr[idx])
            ax1.errorbar(x0, arr[idx].mean(), yerr=ci, color=C_DARK, lw=0.8, capsize=1.8, zorder=5)

    ax1.axvline(2.325, color="#C2C8CE", linestyle=":", lw=0.9, zorder=1)
    ax1.text(0.85, 111.5, "Facts (recall)", ha="center", va="center", fontsize=7.7, fontweight="bold", color=C_BLUE)
    ax1.text(3.80, 111.5, "Rules (OOD)", ha="center", va="center", fontsize=7.7, fontweight="bold", color=C_VERM)
    ax1.set_xticks(np.concatenate([x_fact, x_rule]))
    ax1.set_xticklabels(["Head", "Mid", "Tail", "Head", "Mid", "Tail"])
    ax1.set_ylim(0, 118)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylabel("Exact-Match Accuracy (%)")
    ax1.set_title("(a) Opposite Frequency Effects (3M)", pad=6)
    ax1.yaxis.grid(True, zorder=0)
    ax1.legend(
        handles=[
            mpatches.Patch(facecolor="#788088", edgecolor=C_DARK, lw=0.55, label="Natural sampling"),
            mpatches.Patch(facecolor="#EEF1F4", edgecolor=C_DARK, lw=0.75, hatch="///", label="Rule dedup + balance"),
        ],
        loc="upper center", bbox_to_anchor=(0.50, -0.17), ncol=2, fontsize=6.9, handlelength=1.35, columnspacing=1.0,
    )

    pb = data["protocol_b_main"]["methods"]
    points = [
        ("rule_bal_40",     "Rule-bal 40%",      C_GRAY,   "D", 38,  0.025, -0.35, "left",   "oracle"),
        ("rule_dedup_24",   "Rule-dedup 24%",    C_GRAY,   "^", 44, -0.025,  0.35, "right",  "oracle"),
        ("freq_soft_dedup", "Freq. soft dedup",  C_PURPLE, "v", 44, -0.028,  0.00, "right",  "lf_base"),
        ("fixed_0.50",      "Fixed exp. 0.5",    C_VERM,   "X", 50,  0.000, -2.05, "center", "lf_base"),
        ("adaptive",        "Adaptive",          C_BLUE,   "o", 56, -0.028,  0.75, "right",  "ours"),
        ("adaptive_switch", "Adaptive + switch", C_ORANGE, "P", 58,  0.000,  2.00, "center", "ours"),
    ]

    ax2.annotate("", xy=(0.44, 95.8), xytext=(0.54, 94.3), arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=C_TEAL, lw=1.25), zorder=2)
    ax2.text(0.56, 94.8, "Better", fontsize=7.2, color=C_TEAL, fontweight="bold", ha="left", va="center")

    for key, label, col, mk, sz, dx, dy, ha, grp in points:
        p = [row[-1] for row in pb[key]["acc_by_step"]]
        h = pb[key]["overconf_2000"]
        pm, _, pci = mean_sd_ci(p)
        hm, _, hci = mean_sd_ci(h)
        is_ours = grp == "ours"
        ax2.errorbar(hm, pm, xerr=hci, yerr=pci, fmt="none", ecolor=col, elinewidth=0.9, alpha=0.52, capsize=1.8, zorder=3)
        ax2.scatter(hm, pm, s=sz, marker=mk, facecolor=(col if is_ours or grp == "lf_base" else "white"), edgecolor=(C_DARK if is_ours else col), lw=(0.85 if is_ours else 1.05), zorder=5)
        ax2.text(hm + dx, pm + dy, label, fontsize=6.9, fontweight=("bold" if is_ours else "normal"), color=(C_NAVY if key == "adaptive" else (C_DARK if is_ours else "#484E54")), ha=ha, va="center", zorder=6)

    p_nat = np.mean([row[-1] for row in pb["natural"]["acc_by_step"]])
    h_nat = np.mean(pb["natural"]["overconf_2000"])
    ax2.text(0.43, 79.1, f"↓ Natural sampling off-scale ({p_nat:.1f}%, {h_nat:.2f})", fontsize=6.4, color="#6C737A", style="italic", va="bottom", ha="left")
    ax2.legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, markeredgecolor=C_DARK, markersize=5.2, label="Adaptive (ours)"),
            Line2D([0], [0], marker="X", color="w", markerfacecolor=C_VERM, markeredgecolor=C_VERM, markersize=5.0, label="Static label-free"),
            Line2D([0], [0], marker="D", color="w", markerfacecolor="white", markeredgecolor=C_GRAY, markersize=4.8, label="Rule-aware (oracle)"),
        ],
        loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=3, fontsize=6.6, handletextpad=0.3, columnspacing=0.85,
    )
    ax2.set_xlim(0.41, 1.33)
    ax2.set_ylim(78.0, 96.8)
    ax2.set_xlabel("Unseen-Fact Overconfidence (excess CE, ↓)")
    ax2.set_ylabel("Compositional Transfer Acc. (%)")
    ax2.set_title("(b) Accuracy–Overconfidence Trade-off (Protocol B)", pad=6)
    ax2.grid(True, zorder=0)

    save_fig(fig, fig_dir, "fig1_overview")


def make_fig2(data: Dict, fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.20, 2.52), gridspec_kw={"width_ratios": [0.96, 1.08], "wspace": 0.48}
    )

    cs = data["protocol_a_comp_sweep"]
    shares = cs["shares"]
    arms = ["rule_bal_10", "rule_bal_24", "rule_bal_40", "rule_bal_70"]

    ax1.axvspan(36, 44, color="#EAF4FB", alpha=0.85, zorder=0)
    for tier, col, mk, lbl in (("3M", C_BLUE, "o", "3M model"), ("800K", C_ORANGE, "s", "800K model")):
        means = [mean_sd_ci(cs[tier][a]["acc_2000"])[0] for a in arms]
        cis = [mean_sd_ci(cs[tier][a]["acc_2000"])[2] for a in arms]
        ax1.errorbar(shares, means, yerr=cis, color=col, marker=mk, linestyle="-", capsize=2.5, lw=1.75, markersize=4.9, label=lbl, zorder=4)

    ax1.text(40, 89.6, "Best (40%)", ha="center", va="bottom", fontsize=6.9, color=C_NAVY, fontweight="bold")
    ax1.set_xticks(shares)
    ax1.set_xticklabels([f"{s}%" for s in shares])
    ax1.set_xlim(4, 76)
    ax1.set_ylim(47, 94)
    ax1.set_yticks([50, 60, 70, 80, 90])
    ax1.set_xlabel("Compositional Data Share (rule-balanced)")
    ax1.set_ylabel("Compositional Transfer Acc. (%)")
    ax1.set_title("(a) Compositional Share Sweep (n=8)", pad=6)
    ax1.grid(True, zorder=0)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=2, fontsize=7.0, columnspacing=1.2)

    pa = data["protocol_a_static"]
    bar_specs = [
        ("rule_bal_40",     "Rule-bal 40%",       "preserve", cs["800K"]["rule_bal_40"]["overconf_2000"],     cs["3M"]["rule_bal_40"]["overconf_2000"]),
        ("rule_dedup_bal",  "Rule dedup + bal",   "preserve", pa["800K"]["rule_dedup_bal"]["overconf_2000"],  pa["3M"]["rule_dedup_bal"]["overconf_2000"]),
        ("rule_bal_24",     "Rule-bal 24%",       "preserve", cs["800K"]["rule_bal_24"]["overconf_2000"],     cs["3M"]["rule_bal_24"]["overconf_2000"]),
        ("natural",         "Natural sampling",   "preserve", pa["800K"]["natural"]["overconf_2000"],         pa["3M"]["natural"]["overconf_2000"]),
        ("fact_flat_075",   "Fact-flat (γ=0.75)", "flatten",  pa["800K"]["fact_flat_075"]["overconf_2000"],   pa["3M"]["fact_flat_075"]["overconf_2000"]),
        ("freq_soft_dedup", "Freq. soft dedup",   "flatten",  pa["800K"]["freq_soft_dedup"]["overconf_2000"], pa["3M"]["freq_soft_dedup"]["overconf_2000"]),
    ]

    y_pos = np.arange(len(bar_specs))
    dhs = [paired_test(h3, h8) for _, _, _, h8, h3 in bar_specs]
    vals = [d["diff_mean"] for d in dhs]
    cis = [d["diff_ci95"] for d in dhs]
    colors = [C_SKY if c == "preserve" else C_VERM for _, _, c, _, _ in bar_specs]
    edges = [C_NAVY if c == "preserve" else "#8A2B00" for _, _, c, _, _ in bar_specs]

    ax2.axhspan(3.5, 5.65, color="#FFF4EE", alpha=0.72, zorder=0)
    ax2.barh(y_pos, vals, xerr=cis, height=0.58, color=colors, edgecolor=edges, lw=0.7, alpha=0.88, error_kw=dict(ecolor=C_DARK, elinewidth=0.9, capsize=2.2), zorder=3)
    ax2.axvline(0.0, color=C_DARK, lw=0.8, zorder=2)
    ax2.axhline(3.5, color="#9AA2AA", linestyle=":", lw=0.9, zorder=2)
    for i, ((_, _, cat, _, _), val, ci) in enumerate(zip(bar_specs, vals, cis)):
        ax2.text(val + ci + 0.010, i, f"+{val:.2f}", va="center", ha="left", fontsize=6.9, fontweight=("bold" if cat == "flatten" else "normal"), color=("#8A2B00" if cat == "flatten" else C_DARK))

    ax2.text(0.388, 1.5, "Entity freq.\npreserved", fontsize=6.8, color=C_NAVY, fontweight="bold", ha="right", va="center")
    ax2.text(0.388, 3.98, "Entity freq.\nflattened", fontsize=6.8, color="#8A2B00", fontweight="bold", ha="right", va="center")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl, _, _, _ in bar_specs], fontsize=7.5)
    ax2.set_xlim(-0.025, 0.398)
    ax2.set_ylim(-0.55, 5.60)
    ax2.set_xticks([0.0, 0.1, 0.2, 0.3])
    ax2.set_xlabel(r"$\Delta$ Overconfidence (3M − 800K, excess CE)")
    ax2.set_title("(b) Capacity Scaling of Overconfidence", pad=6)
    ax2.xaxis.grid(True, zorder=0)

    save_fig(fig, fig_dir, "fig2_static_laws")


def make_fig3a(data: Dict, fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.55, 2.55))
    steps = data["protocol_b_main"]["steps"]
    pb = data["protocol_b_main"]["methods"]

    ax.axvspan(200, 1800, color="#F4F8FC", alpha=0.85, zorder=0)
    ax.axvline(1800, color="#7A828A", linestyle=":", lw=0.9, zorder=1)
    ax.text(1000, 101.8, "Active sampling", ha="center", va="top", fontsize=6.6, color="#556270", style="italic")
    ax.text(1915, 101.8, "Decay", ha="center", va="top", fontsize=6.4, color="#556270", style="italic")

    curves = [
        ("adaptive",        "Adaptive (dt=25)",      C_BLUE,   "-",  "o",  3.6, 2.0,  5, True),
        ("fixed_0.50",      "Fixed exp. 0.5",        C_VERM,   "--", "x",  4.0, 1.45, 4, False),
        ("rule_bal_40",     "Rule-bal 40% (oracle)", C_GRAY,   "-.", None, 0.0, 1.35, 3, False),
        ("freq_soft_dedup", "Freq. soft dedup",      C_PURPLE, ":",  "v",  3.2, 1.45, 3, True),
        ("natural",         "Natural sampling",      C_LGRAY,  "-",  None, 0.0, 1.3,  2, False),
    ]
    for key, label, col, ls, mk, ms, lw, zo, show_ci in curves:
        mat = np.asarray(pb[key]["acc_by_step"], dtype=np.float64)
        means = mat.mean(axis=0)
        cis = np.array([mean_sd_ci(mat[:, i])[2] for i in range(len(steps))])
        ax.plot(steps, means, color=col, linestyle=ls, marker=mk, markersize=ms, lw=lw, label=label, zorder=zo)
        if show_ci:
            ax.fill_between(steps, means - cis, means + cis, color=col, alpha=0.14, lw=0, zorder=zo - 1)

    p1800 = np.mean([row[5] for row in pb["adaptive"]["acc_by_step"]])
    p2000_sw = np.mean([row[6] for row in pb["adaptive_switch"]["acc_by_step"]])
    ax.plot([1800, 2000], [p1800, p2000_sw], color=C_ORANGE, linestyle="-", marker="P", markersize=5.0, markevery=[1], markeredgecolor=C_DARK, markeredgewidth=0.6, lw=1.7, label="+ Switch exp. 0.5", zorder=6)

    ax.set_xlim(160, 2060)
    ax.set_ylim(0, 105)
    ax.set_xticks([200, 600, 1000, 1400, 1800, 2000])
    ax.set_xticklabels(["200", "600", "1k", "1.4k", "1.8k", "2k"])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Compositional Transfer Acc. (%)")
    ax.set_title("(a) Online Training Trajectories (3M, n=8)", pad=6)
    ax.grid(True, zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=6.5, handlelength=1.6, columnspacing=0.9, labelspacing=0.25)

    save_fig(fig, fig_dir, "fig3a_trajectories")


def make_fig3b(data: Dict, fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.55, 2.55))
    fb = data["fig3b_convergence"]
    steps = np.asarray(fb["steps"], dtype=np.int64)

    ax.axvline(1800, color="#9AA2AA", linestyle=":", lw=0.85, zorder=1)
    grp_styles = [("facts", C_BLUE), ("comp", C_ORANGE), ("rules", C_TEAL)]
    init_styles = [("0.35", "--", 1.15, 0.85), ("0.50", "-", 1.80, 1.0), ("0.65", ":", 1.35, 0.9)]

    for grp, col in grp_styles:
        mat50 = np.asarray(fb["starts"]["0.50"]["group_gamma"][grp], dtype=np.float64)
        m50 = mat50.mean(axis=0)
        ci50 = np.array([mean_sd_ci(mat50[:, t])[2] for t in range(len(steps))])
        ax.fill_between(steps, m50 - ci50, m50 + ci50, color=col, alpha=0.13, lw=0, zorder=1)
        for s_key, ls, lw, alp in init_styles:
            mat = np.asarray(fb["starts"][s_key]["group_gamma"][grp], dtype=np.float64)
            ax.plot(steps, mat.mean(axis=0), color=col, linestyle=ls, lw=lw, alpha=alp, zorder=3)

    ax.text(1350, 0.885, "Facts", color=C_BLUE, fontsize=7.6, fontweight="bold", ha="center", va="top")
    ax.text(1460, 0.315, "Compositional", color="#A86D00", fontsize=7.4, fontweight="bold", ha="center", va="bottom")
    ax.text(1460, 0.068, "Rules", color="#006D4E", fontsize=7.6, fontweight="bold", ha="center", va="bottom")

    ax.set_xlim(55, 2020)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xticks([100, 500, 1000, 1500, 2000])
    ax.set_xticklabels(["100", "500", "1k", "1.5k", "2k"])
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Training Step")
    ax.set_ylabel(r"Learned Frequency Exponent $\gamma_c$")
    ax.set_title("(b) Sensitivity to Initialization (n=8)", pad=6)
    ax.grid(True, zorder=0)
    ax.legend(
        handles=[
            Line2D([0], [0], color=C_DARK, linestyle="--", lw=1.25, label=r"$\gamma_0 = 0.35$"),
            Line2D([0], [0], color=C_DARK, linestyle="-",  lw=1.75, label=r"$\gamma_0 = 0.50$"),
            Line2D([0], [0], color=C_DARK, linestyle=":",  lw=1.40, label=r"$\gamma_0 = 0.65$"),
        ],
        loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=3, fontsize=6.9, handlelength=1.8, columnspacing=1.0,
    )

    save_fig(fig, fig_dir, "fig3b_convergence")


def make_fig3c(data: Dict, fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.20, 2.40), gridspec_kw={"width_ratios": [0.90, 1.20], "wspace": 0.34}
    )

    fc = data["fig3c_true_vs_random"]
    g_true = np.asarray(fc["step1975_gamma"]["true_rules"], dtype=np.float64)
    g_rand = np.asarray(fc["step1975_gamma"]["random_rules"], dtype=np.float64)
    g_fact = np.asarray(fc["step1975_gamma"]["facts"], dtype=np.float64)
    gap = float(g_rand.min() - g_true.max())

    ax1.axhspan(g_true.max(), g_rand.min(), color="#EAF7F0", alpha=0.92, zorder=0)
    ax1.axhline(g_true.max(), color=C_TEAL, linestyle=":", lw=0.75, zorder=1)
    ax1.axhline(g_rand.min(), color=C_VERM, linestyle=":", lw=0.75, zorder=1)
    ax1.text(1.78, 0.5 * (g_true.max() + g_rand.min()), f"Gap = {gap:.3f}\n(zero overlap)", fontsize=6.5, color="#006A4B", fontweight="bold", ha="center", va="center", zorder=4)

    rng = np.random.default_rng(7)
    groups = [
        (0, g_true, f"True Rules\n({len(g_true)})", C_TEAL),
        (1, g_rand, f"Random Lookup\n({len(g_rand)})", C_VERM),
        (2, g_fact, f"Facts\n({len(g_fact)})", C_BLUE),
    ]
    for xpos, arr, _, col in groups:
        ax1.scatter(xpos + rng.uniform(-0.17, 0.17, size=arr.size), arr, s=15, color=col, alpha=0.68, edgecolors="white", lw=0.35, zorder=3)
        m = float(arr.mean())
        q25, q75 = np.percentile(arr, [25, 75])
        ax1.plot([xpos - 0.24, xpos + 0.24], [m, m], color=C_DARK, lw=2.0, zorder=5)
        ax1.plot([xpos, xpos], [q25, q75], color=C_DARK, lw=1.2, zorder=4)
        offset_y, va = (0.055, "bottom") if xpos != 2 else (-0.095, "top")
        ax1.text(xpos, (arr.max() if xpos != 2 else arr.min()) + offset_y, f"{m:.3f}", ha="center", va=va, fontsize=7.0, fontweight="bold", color=C_DARK)

    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels([g[2] for g in groups], fontsize=7.4)
    ax1.set_xlim(-0.48, 2.48)
    ax1.set_ylim(-0.03, 1.05)
    ax1.set_ylabel(r"Learned Exponent $\gamma_c$ (step 1975)")
    ax1.set_title("(a) Identical Histograms, Disjoint Exponents", pad=6)
    ax1.yaxis.grid(True, zorder=0)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color("#4A4F55")
    ax2_r.spines["right"].set_linewidth(0.75)

    outcomes = fc["outcomes"]
    arms_plot = [("fixed_0.50", "Fixed exp. 0.5", C_VERM), ("uniform_rule_dedup", "Uniform rule dedup", C_GRAY), ("adaptive", "Adaptive (dt=25)", C_BLUE)]
    x_pct, x_bits, bw = np.array([0.0, 1.0, 2.0]), 3.15, 0.24
    offsets = [-bw, 0.0, bw]

    for i, (arm_key, lbl, col) in enumerate(arms_plot):
        dx = offsets[i]
        pct_keys = ["true_comp_active_trapz", "true_comp_2000", "random_hot_mem_2000"]
        means = [mean_sd_ci(outcomes[arm_key][k])[0] for k in pct_keys]
        cis = [mean_sd_ci(outcomes[arm_key][k])[2] for k in pct_keys]
        ax2.bar(x_pct + dx, means, width=bw, yerr=cis, color=col, edgecolor=C_DARK, lw=0.55, alpha=0.88, error_kw=dict(ecolor=C_DARK, elinewidth=0.75, capsize=1.6), label=lbl, zorder=3)
        for j, (val, ci) in enumerate(zip(means, cis)):
            if val >= 0.5:
                ax2.text(x_pct[j] + dx, val + ci + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=6.1, color=C_DARK, fontweight=("bold" if arm_key == "adaptive" else "normal"))

        hm, _, hci = mean_sd_ci(outcomes[arm_key]["fact_overconf_2000"])
        ax2_r.bar(x_bits + dx, hm, width=bw, yerr=hci, color=col, edgecolor=C_DARK, lw=0.55, alpha=0.68, hatch="///", error_kw=dict(ecolor=C_DARK, elinewidth=0.75, capsize=1.6), zorder=3)
        ax2_r.text(x_bits + dx, hm + hci + 0.025, f"{hm:.2f}", ha="center", va="bottom", fontsize=6.1, color=C_DARK, fontweight=("bold" if arm_key == "adaptive" else "normal"))

    ax2.axvline(2.58, color="#B8C0C8", linestyle=":", lw=0.9, zorder=1)
    ax2.set_xticks([0.0, 1.0, 2.0, x_bits])
    ax2.set_xticklabels(["True-Comp\n200–1.8k (↑)", "True-Comp\n@2000 (↑)", "Random Hot\nMem. (↓)", "Fact Overconf.\n(excess CE, ↓)"], fontsize=6.9)
    ax2.set_ylim(0, 84)
    ax2_r.set_ylim(0, 1.34)
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2_r.set_yticks([0.0, 0.4, 0.8, 1.2])
    ax2.set_ylabel("Accuracy / Mem. (%)")
    ax2_r.set_ylabel("Overconfidence (excess CE)", fontsize=7.8)
    ax2.set_title("(b) Accuracy & Overconfidence (3M, n=8)", pad=6)
    ax2.yaxis.grid(True, zorder=0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=3, fontsize=6.8, handlelength=1.2, columnspacing=1.0)

    save_fig(fig, fig_dir, "fig3c_true_vs_random")


def print_summary_tables(data: Dict) -> None:
    print("\n=== Table 1: Protocol A Static Reweighting (n=8, step 2000, mean +/- 95% CI) ===")
    pa = data["protocol_a_static"]
    for arm, lbl in (
        ("natural", "Natural sampling"),
        ("rule_dedup_bal", "Rule dedup + bal"),
        ("fact_flat_075", "  + Fact-flat (0.75)"),
        ("freq_soft_dedup", "Freq. soft dedup"),
    ):
        p8, _, c8 = mean_sd_ci(pa["800K"][arm]["acc_2000"])
        h8, _, hc8 = mean_sd_ci(pa["800K"][arm]["overconf_2000"])
        p3, _, c3 = mean_sd_ci(pa["3M"][arm]["acc_2000"])
        h3, _, hc3 = mean_sd_ci(pa["3M"][arm]["overconf_2000"])
        print(f"  {lbl:<22s} | 800K: {p8:5.1f} +/- {c8:4.1f}%  H={h8:.3f} +/- {hc8:.3f} | 3M: {p3:5.1f} +/- {c3:4.1f}%  H={h3:.3f} +/- {hc3:.3f}")

    print("\n=== Table 2: Protocol B Online Comparison (3M, n=8, mean +/- 95% CI) ===")
    pb = data["protocol_b_main"]["methods"]
    act_steps = [200, 500, 900, 1300, 1700, 1800]
    for arm, lbl in (
        ("natural", "Natural sampling"),
        ("freq_soft_dedup", "Freq. soft dedup"),
        ("rule_bal_24", "Rule-bal 24% (oracle)"),
        ("rule_bal_40", "Rule-bal 40% (oracle)"),
        ("rule_dedup_24", "Rule-dedup 24% (oracle)"),
        ("fixed_0.50", "Fixed exponent 0.5"),
        ("adaptive", "Adaptive (dt=25)"),
        ("adaptive_switch", "Adaptive + switch"),
        ("adaptive_lr_ramp", "Adaptive + LR-ramp"),
    ):
        act = [trapz_time_avg(act_steps, row[:6]) for row in pb[arm]["acc_by_step"]]
        p2k = [row[6] for row in pb[arm]["acc_by_step"]]
        h2k = pb[arm]["overconf_2000"]
        am, _, aci = mean_sd_ci(act)
        pm, _, pci = mean_sd_ci(p2k)
        hm, _, hci = mean_sd_ci(h2k)
        print(f"  {lbl:<24s} | Active: {am:5.1f} +/- {aci:3.1f}% | Final: {pm:5.1f} +/- {pci:4.1f}% | Overconf: {hm:.3f} +/- {hci:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication figures from compact summary or fresh runs.")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA_JSON), help="Path to compact figure_data.json.")
    parser.add_argument("--from-runs", type=str, default=None, help="Optional directory of fresh outputs from run_experiments.py.")
    parser.add_argument(
        "--out-data",
        type=str,
        default=None,
        help="Output path for aggregated JSON when using --from-runs (default: results/figure_data_reproduced.json).",
    )
    parser.add_argument("--fig-dir", type=str, default=str(DEFAULT_FIG_DIR), help="Output directory for PDF/PNG figures.")
    args = parser.parse_args()

    data_path = Path(args.data)
    fig_dir = Path(args.fig_dir)

    if args.from_runs is not None:
        data = aggregate_from_runs(Path(args.from_runs))
        out_path = Path(args.out_data) if args.out_data is not None else DEFAULT_REPRODUCED_JSON
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp_path.replace(out_path)
        print(f"Aggregated fresh runs into {out_path} ({out_path.stat().st_size / 1024.0:.1f} KB)")
    else:
        data = json.loads(data_path.read_text(encoding="utf-8"))

    apply_pub_style()
    make_fig1(data, fig_dir)
    make_fig2(data, fig_dir)
    make_fig3a(data, fig_dir)
    make_fig3b(data, fig_dir)
    make_fig3c(data, fig_dir)
    print_summary_tables(data)


if __name__ == "__main__":
    main()
