# Not All Repetition Is Equal

**Yujie Pu** · [Technical Note (PDF)](paper/main.pdf)

How often should a model see the same training example?

We study this question in a controlled synthetic setting where a Transformer learns Zipfian facts, bijective rules, and two-step compositions of the two. Repeating facts helps memorization, while repeating rule examples encourages models to memorize inputs instead of learning the rule. Most data-mixing methods only tune domain shares, and frequency-based deduplication flattens repetition across all domains alike.

![Overview: Opposite frequency effects and online accuracy-overconfidence trade-off](assets/fig1_overview.png)

---

## Main Findings

- **Facts and rules need opposite repetition schedules, and flattening facts hurts small and large models differently.** Deduplicating and balancing rules while keeping natural fact counts strongly improves compositional transfer without hurting calibration. Flattening fact counts causes a sharp accuracy drop at **800K**, while at **3M** it shows up mainly as much higher overconfidence on unseen entities—a gap that remains under uniform soft deduplication even after training $4\times$ longer.
- **Compositional transfer is highest around a 40% compositional share.** Among the four shares tested (10% to 70%) under rule-balanced sampling, raising the compositional share to 40% lifts transfer accuracy at both model sizes, while pushing to 70% begins to starve atomic facts.
- **A simple label-free online sampler separates real rules from identical-histogram random lookup tables.** Using small held-out probes per bucket during training, our online sampler automatically learns separate schedules for facts, composition, and rules across starting exponents and beats frequency-based soft deduplication on both accuracy and calibration. When half the rules are replaced by random lookup tables with the exact same frequency histograms, it separates real rules from random tables with zero overlap.

![Adversarial test: True rules vs random lookup tables with identical exact-example frequency histograms](assets/fig3c_true_vs_random.png)

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Tested with Python 3.12 and PyTorch 2.x (CUDA `bf16` + native SDPA on a single laptop/desktop GPU).

### 2. Run sanity checks (<15 seconds)

```bash
python tests/test_sanity.py
```

Checks the 8 bijective rules, disjoint entity/value splits, paired static schedules, 17-bucket unlabeled clustering purity, bit-identical adversarial histograms, and zero probe exposure.

### 3. Regenerate all paper figures without a GPU (~2 seconds)

```bash
python scripts/make_figures.py
```

Reads `results/figure_data.json`, prints Tables 1 and 2 to stdout, and writes all 5 vector PDFs and 300-DPI PNGs to `results/figures/`.

### 4. Reproduce GPU experiments

Each 2,000-step 3M run takes about 25 seconds on a single RTX 5070 Laptop GPU. Every suite supports `--smoke` (a quick 40-step end-to-end check), `--worlds` (any subset of `0..7`), and `--resume` (atomic per-run saving):

```bash
# Quick end-to-end check
python scripts/run_experiments.py --exp online_main --smoke

# Run individual suites (8 worlds; 4 worlds for long_horizon)
python scripts/run_experiments.py --exp static_laws --resume
python scripts/run_experiments.py --exp comp_sweep --resume
python scripts/run_experiments.py --exp long_horizon --resume
python scripts/run_experiments.py --exp online_main --resume
python scripts/run_experiments.py --exp start_convergence --resume
python scripts/run_experiments.py --exp true_vs_random --resume

# Or run all 6 suites in order
python scripts/run_experiments.py --exp all --resume

# Aggregate fresh runs and regenerate figures
# (writes results/figure_data_reproduced.json without overwriting results/figure_data.json)
python scripts/make_figures.py --from-runs results/runs
```

---

## Method & Summary Tables

<details>
<summary><strong>Online controller equations (click to expand)</strong></summary>

Without stream or rule labels, `src/adaptive_sampler.py` groups raw sequences by structural templates into $K = 17$ anonymous buckets. At the end of warmup ($t_0 = 60$), each bucket reserves two 64-example probes: a training-distribution probe $\mathcal{S}_c^{\mathrm{self}}$ (drawn by pool frequency) and a strictly held-out probe $\mathcal{S}_c^{\mathrm{xfer}}$ (excluded from warmup and training). Every $\Delta t = 25$ steps, we measure training-probe progress $\Delta_c^{\mathrm{self}}(t) = [L_c^{\mathrm{base}} - L_c^{\mathrm{self}}(t)]_+$ and held-out progress $\Delta_c^{\mathrm{xfer}}(t) = [L_c^{\mathrm{base}} - L_c^{\mathrm{xfer}}(t)]_+$ in bits/token, and update the bucket exponent starting from $\gamma_c(t_0) = \gamma_0$ via:

$$
\hat{\rho}_c(t) = \frac{\Delta_c^{\mathrm{xfer}}(t) + \lambda (1 - \bar{\gamma})}{\max(\Delta_c^{\mathrm{self}}(t), \Delta_c^{\mathrm{xfer}}(t)) + \lambda},
\qquad
\gamma_c(t) = (1 - \eta)\,\gamma_c(t - \Delta t) + \eta\,(1 - \hat{\rho}_c(t))
$$

with $\lambda = 0.20$, fixed smoothing prior $\bar{\gamma} = 0.50$, $\tau_\gamma = 200$, and $\eta = 1 - e^{-\Delta t / \tau_\gamma}$. The same exponent $\gamma_c(t)$ controls both within-bucket instance weights and across-bucket sampling mass:

$$
q_c(u \mid t) \propto f_c(u)^{\gamma_c(t)},
\qquad
w_c(t) = \frac{(K p_c)^{\gamma_c(t)}}{\sum_{j=1}^{K} (K p_j)^{\gamma_j(t)}}
$$

During the learning-rate decay phase (steps 1800–2000), we also test relaxing only the within-bucket exponent via $\tilde{\gamma}_c(t) = 0.5 + \kappa(t)(\gamma_c(t) - 0.5)$ while keeping $w_c(t)$ adaptive: **switch** ($\kappa \equiv 0$) and **LR-ramp** ($\kappa = r_{\mathrm{lr}}(t)$).

</details>

<details>
<summary><strong>Tables 1 &amp; 2: Static and online benchmark numbers (click to expand)</strong></summary>

### Table 1 — Protocol A Static Reweighting (Step 2000, Mean ± 95% CI across 8 worlds)

| Sampling Policy | 800K Acc. (%) | 800K Overconf. ↓ | 3M Acc. (%) | 3M Overconf. ↓ |
| --- | :---: | :---: | :---: | :---: |
| Natural sampling | $17.7 \pm 7.4$ | $0.502 \pm 0.015$ | $35.0 \pm 12.5$ | $0.555 \pm 0.055$ |
| Rule dedup + balance | **$59.0 \pm 13.1$** | **$0.476 \pm 0.022$** | **$75.3 \pm 7.1$** | **$0.503 \pm 0.033$** |
| $\quad$ + Fact-flat ($\gamma_{\mathrm{fact}} = 0.75$) | $37.7 \pm 17.0$ | $0.708 \pm 0.031$ | $69.7 \pm 9.1$ | $0.889 \pm 0.047$ |
| Freq. soft dedup | $54.6 \pm 7.8$ | $0.609 \pm 0.034$ | $75.1 \pm 6.7$ | $0.875 \pm 0.040$ |

### Table 2 — Protocol B Online Comparison (3M, Mean ± 95% CI across 8 worlds)

| Method | Label-Free | Active Mean [200–1.8k] (%) | Final Acc. @2k (%) | Overconf. @2k ↓ |
| --- | :---: | :---: | :---: | :---: |
| Natural sampling | Yes | $6.9 \pm 3.5$ | $34.2 \pm 12.6$ | $0.548 \pm 0.023$ |
| Freq. soft dedup | Yes | $28.5 \pm 5.7$ | $81.1 \pm 6.0$ | $1.067 \pm 0.033$ |
| Rule-bal 24% (static oracle) | No | $41.1 \pm 4.0$ | $85.7 \pm 3.1$ | **$0.440 \pm 0.022$** |
| Rule-bal 40% (static oracle) | No | $41.1 \pm 3.0$ | $86.6 \pm 1.8$ | $0.502 \pm 0.036$ |
| Rule-dedup 24% (static oracle) | No | $41.9 \pm 3.5$ | $89.1 \pm 1.4$ | $0.776 \pm 0.041$ |
| Fixed exponent $\gamma \equiv 0.5$ | Yes | $40.9 \pm 3.8$ | **$93.5 \pm 1.5$** | $1.236 \pm 0.033$ |
| **Adaptive ($\Delta t = 25$)** | Yes | **$42.6 \pm 4.4$** | $91.1 \pm 1.2$ | $0.879 \pm 0.025$ |
| **Adaptive + switch (decay $\tilde{\gamma} \to 0.5$)** | Yes | **$42.6 \pm 4.4$** | $93.1 \pm 1.5$ | $1.000 \pm 0.051$ |
| **Adaptive + LR-ramp (decay $\tilde{\gamma} \to 0.5$)** | Yes | **$42.6 \pm 4.4$** | $91.3 \pm 1.3$ | $0.864 \pm 0.057$ |

</details>

---

## Repository Structure

```text
adaptive-repetition/
├── assets/
│   ├── fig1_overview.png          # Overview figure embedded in README
│   └── fig3c_true_vs_random.png   # Adversarial test figure embedded in README
├── paper/
│   └── main.pdf                   # Technical Note PDF
├── results/
│   └── figure_data.json           # Compact pre-computed summary data for instant plotting
├── scripts/
│   ├── run_experiments.py         # Resumable CLI reproducing all 6 experiment suites
│   └── make_figures.py            # Figure generator (instant summary mode + fresh-run mode)
├── src/
│   ├── env.py                     # Synthetic worlds, 8 bijective rules, soft-dedup scorer, adversarial pools
│   ├── models.py                  # 4-layer causal Transformer with RoPE & tied embeddings (800K / 3M)
│   ├── samplers.py                # Protocol A & B samplers, paired schedules, soft dedup
│   ├── train.py                   # WSD training loop, step-1800 decay forks, evaluators
│   └── adaptive_sampler.py        # Template clustering, zero-exposure probes, online controller
├── tests/
│   └── test_sanity.py             # <15s self-contained sanity tests
├── requirements.txt
└── LICENSE
```

---

## License

Released under the [MIT License](LICENSE).
