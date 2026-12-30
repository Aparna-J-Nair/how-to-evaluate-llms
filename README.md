# `eval-science`: How Should You Actually Evaluate an LLM?

> **A hands-on, from-scratch Python guide to modern LLM evaluation science (2025–2026) — covering statistical rigor, clustered error bars, `pass@k` vs. `pass^k`, LLM-as-a-Judge bias & calibration, data contamination, benchmark saturation, and Item Response Theory (IRT).**

[![Notebooks](https://img.shields.io/badge/Notebooks-3%20Executed%20.ipynb-0072B2?logo=jupyter&logoColor=white)](#repository-contents)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Runtime](https://img.shields.io/badge/Full%20Run-~32s%20on%20CPU-009E73)](#quickstart-reproduce-locally)

Every notebook is **100% original, written in plain, readable Python** (no complicated wrappers, no black-box eval harnesses, no API keys, and no large downloads), and **already executed end-to-end** with real results, tables, and 8 embedded charts that render directly on GitHub.

---

## Why This Repo Exists

Legacy LLM evaluation ("Model A got 84.2%, Model B got 82.8%, ship Model A!") breaks down in four well-documented ways:

1. **Missing or wrong error bars** — treating correlated rollouts as independent shrinks confidence intervals and creates fake leaderboard flips.
2. **Confusing capability with reliability** — `pass@8` asks *"did it succeed at least once?"* while production agents need `pass^8` (*"did it succeed all 8 times?"*).
3. **Trusting uncalibrated LLM judges** — position bias, verbosity bias, family-leakage bias, and imperfect sensitivity/specificity can shift reported scores by **7–10+ percentage points**.
4. **Ignoring contamination & saturation** — memorized test items crash under tiny perturbations, and ceilinged benchmarks stop separating frontier models.

This repo gives you a **simple, auditable 3-tier evaluation stack**:

```mermaid
flowchart LR
    A["Tier 1: Statistical Rigor\n(01_statistical_rigor_and_power.ipynb)"] --> B["Tier 2: Judge Calibration\n(02_judge_calibration_and_bias.ipynb)"]
    B --> C["Tier 3: Eval Health & Integrity\n(03_contamination_saturation_and_eval_health.ipynb)"]
    A -.- A1["Wilson CI · Clustered SE\nPaired tests · Power · pass^k"]
    B -.- B1["Swap audit · Cohen's κ\nRogan-Gladen · PPI 95% CI"]
    C -.- C1["Perturbation drop · Min-K% AUC\nIRT 2PL · Saturation flags"]
```

---

## Repository Contents

| Notebook | Runtime | Charts | What You Learn & Reuse |
|---|---:|---:|---|
| [`01_statistical_rigor_and_power.ipynb`](./01_statistical_rigor_and_power.ipynb) | ~6s | 3 | `wilson_ci`, `clustered_se`, `paired_bootstrap_diff`, `mcnemar_exact_pvalue`, sample-size planning, `pass@k` vs. `pass^k`, and a plug-and-play `audit_eval_records()` helper for real JSONL logs. |
| [`02_judge_calibration_and_bias.ipynb`](./02_judge_calibration_and_bias.ipynb) | ~3s | 3 | `cohens_kappa`, `swap_consistency`, `rogan_gladen_accuracy`, and `ppi_corrected_mean` (Prediction-Powered Inference) + auditing position, verbosity, and family-leakage bias. |
| [`03_contamination_saturation_and_eval_health.ipynb`](./03_contamination_saturation_and_eval_health.ipynb) | ~18s | 2 | Trains a real **87K-param PyTorch causal Transformer** on a controlled leaked corpus, then detects memorization with perturbation drops + **Min-K% ROC-AUC** and flags bad/saturated items via **2PL IRT**. |

> **Total execution time:** **~32 seconds** on a laptop CPU.

---

## Detailed Guide & Verified Results

### Notebook 01 — Statistical Rigor & Power (`01_statistical_rigor_and_power.ipynb`)

**The question:** *When is an accuracy gap real vs. noise, and how many questions do you actually need?*

**Key results from our live run:**
- **Clustering trap (`100 prompts × 5 rollouts = 500 generations`, tied models at `75%` true accuracy, difficulty spread `2.0`):**
  - Naive SE (ignores clustering): **`2.99%`** → false-positive "winner" rate **`23.8%`** (nearly **5× higher** than the target `5%`!).
  - Cluster-robust SE (respects prompt grouping): **`4.76%`** → false-positive rate **`5.3%`**.
  - Naive error bars underestimated true uncertainty by **`1.59×`**.
- **How many questions do you actually need?** (two-sided $\alpha = 0.05$, 80% power, unpaired, baseline `75%`):

| True Gain ($\Delta$) | Baseline → New | Required $n$ (unpaired, 80% power) |
|---|---|---:|
| `+1%` | 75% → 76% | 29,034 |
| `+2%` | 75% → 77% | 7,155 |
| `+3%` | 75% → 78% | 3,132 |
| `+5%` | 75% → 80% | 1,091 |
| `+10%` | 75% → 85% | 248 |

- **Capability vs. Reliability (`pass@k` vs. `pass^k`):**
  - `75%`-per-try agent over `k = 8` runs: **`pass@8 = 100.0%`**, **`pass^8 = 10.0%`**.
  - `90%`-per-try agent over `k = 8` runs: **`pass@8 = 100.0%`**, **`pass^8 = 43.0%`**.
- **Plug-and-play demo (`audit_eval_records` on 250 paired items):**
  - Model A: `76.8%` (95% Wilson CI `[71.2%, 81.6%]`) vs. Model B: `67.6%` (`[61.6%, 73.1%]`).
  - Paired diff: **`+9.20% pts`** (95% paired CI `[+2.80%, +15.20%]`), discordant items `only A=45, only B=22`, paired bootstrap `p = 0.0045`, exact McNemar `p = 0.0067`.

**Functions you can copy into your own eval scripts:**
- `wilson_ci(successes, n)` — accurate 95% CI for binary proportions (even near 0% or 100%).
- `clustered_se(scores_by_cluster)` — cluster-robust SE when prompts have multiple rollouts.
- `paired_bootstrap_diff(scores_a, scores_b)` — paired item-level CI and two-sided p-value.
- `mcnemar_exact_pvalue(scores_a, scores_b)` — exact test on discordant items only.
- `required_sample_size(p_base, effect)` — power calculation before running expensive evals.
- `audit_eval_records(records)` — drop in real JSONL rows `{"id": ..., "model_a": 0/1, "model_b": 0/1}` from Claude, GPT, Llama, or Qwen.

---

### Notebook 02 — Auditing & De-Biasing LLM-as-a-Judge (`02_judge_calibration_and_bias.ipynb`)

**The question:** *How badly can an automated LLM judge distort your scores — and how do you fix it with a small human calibration set?*

**1. Pairwise Judge Bias Audit (`1,000` simulated pairs):**
- **Position bias:** picks Slot A **`58.1%`** of the time (unbiased = `50.0%`); order-swap consistency is only **`76.6%`** (unbiased = `100.0%`).
- **Verbosity bias (on near-ties):** longer response wins **`90.1%`** vs. shorter **`43.6%`**.
- **Preference leakage (self-family bias):** same-family answer wins **`66.3%`** vs. other-family **`59.1%`**.
- **Agreement with humans:** accuracy `80.7%`, **Cohen's $\kappa = 0.611$**.

**2. Calibrating a Biased Binary Judge (`true accuracy = 62.0%`, `TPR = 0.90`, `TNR = 0.65`, `2,000` unlabeled items + `150` human labels, `300` trials):**

| Estimator | Mean Est. | Bias | RMSE | 95% CI Coverage |
|---|---:|---:|---:|---:|
| Raw LLM Judge (no calibration) | 69.2% | **+7.2% pts** | 7.29% pts | **0.0%** |
| Rogan-Gladen (plug-in) | 62.2% | +0.2% pts | 6.10% pts | — (needs bootstrap) |
| Human-Only (`n = 150`) | 62.1% | +0.1% pts | 4.12% pts | 95.0% |
| **PPI Calibrated Judge** | **62.3%** | **+0.3% pts** | **3.65% pts** | **95.0%** |

> **Why this matters:** With zero calibration, the raw judge gives a confidently wrong answer (`69.2%`) whose 95% CI misses the true score **100% of the time**. **Prediction-Powered Inference (PPI)** restores **95.0% coverage** while beating human-only RMSE (`3.65%` vs. `4.12% pts`).

**3. Honest Crossover — When Does a Judge Actually Beat Human-Only Grading?**

| Judge Accuracy (`TPR = TNR`) | Mean Cohen's $\kappa$ | RMSE Change vs. Human-Only | Recommendation |
|---:|---:|---:|---|
| 55% | 0.09 | −42.0% | **Hurts** — use human-only |
| 65% | 0.29 | −18.0% | **Hurts** — use human-only |
| 75% | 0.48 | −3.9% | **Hurts** — use human-only |
| 80% | 0.58 | +0.1% | Break-even |
| 85% | 0.69 | +13.8% | **Helps** |
| 90% | 0.79 | +21.5% | **Helps** |
| 95% | 0.90 | +51.2% | **Helps strongly** |

This directly reproduces the practical rule of thumb: **check Cohen's $\kappa \gtrsim 0.60$ before trusting an automated judge** to reduce variance.

---

### Notebook 03 — Contamination, Saturation & IRT Health (`03_contamination_saturation_and_eval_health.ipynb`)

**The question:** *Did the model actually learn the skill, or memorize the test set? And which benchmark questions are saturated or broken?*

**1. Real PyTorch Contamination Experiment (`TinyLM`, `87,168` parameters, trained from scratch in `13.7s`):**
We train on 2-operator modular arithmetic (`mod 13`) with three disjoint test slices (`120` items each): **Clean**, **Template-Leaked**, and **Exact-Leaked** (repeated `4×` in training).

| Eval Slice | Original Accuracy | Perturbed Twin Accuracy | Drop (Memorization Gap) |
|---|---:|---:|---:|
| Clean (unseen) | 25.0% | 20.0% | +5.0% pts |
| Template-Leaked | 8.3% | 15.8% | −7.5% pts |
| **Exact-Leaked** | **100.0%** | **15.8%** | **+84.2% pts** |

- **Min-K% Probability Contamination Detector (`k = 25%`):**
  - Exact-Leaked vs. Clean: **ROC-AUC = `0.982`**
  - Template-Leaked vs. Clean: **ROC-AUC = `0.761`**

*(Note: Template-Leaked scored lower than Clean here on the raw unperturbed slice simply because the random operator split gave easier operators like `max`/`*` to the held-out pair sample — which is another great real-world reminder to always match difficulty distributions across eval slices!)*

**2. Benchmark Saturation & 2-Parameter Item Response Theory (IRT 2PL):**
Simulates 7 model generations (`M1` weak → `M7` frontier) on `120` items (`80` healthy, `25` saturated/easy, `10` impossible, `5` mislabeled/broken with negative discrimination):

| Model | True Ability $\theta$ | Saturated Slice Acc | Full Eval Acc | Fitted IRT $\hat{\theta}$ |
|---|---:|---:|---:|---:|
| M1 | −2.20 | 80.0% | 20.8% | −1.38 |
| M2 | −1.20 | 92.0% | 30.8% | −0.94 |
| M3 | −0.30 | **100.0%** | 38.3% | −0.49 |
| M4 | +0.60 | **100.0%** | 55.0% | +0.13 |
| M5 | +1.40 | **96.0%** | 60.0% | +0.35 |
| M6 | +2.20 | **100.0%** | 74.2% | +0.90 |
| M7 | +3.00 | **100.0%** | 85.0% | +1.43 |

- On the saturated slice, **`M3` through `M7` hit a flat 96–100% ceiling** — raw accuracy stops separating them.
- **Fitted IRT latent ability $\hat{\theta}$** cleanly separates every single generation monotonically.
- **Automated health flags:** detected **all `5 / 5` broken/mislabeled items** (`â < 0`), plus `18` saturated (`≥95%` pass) and `9` impossible (`≤5%` pass) items.

---

## "Before You Trust an LLM Eval" Checklist

Keep this checklist handy when reviewing any benchmark claim, leaderboard, or internal model release:

- [ ] **Error bars included?** Report 95% Wilson or bootstrap CIs — never a bare percentage.
- [ ] **Clustering accounted for?** If you run multiple rollouts per prompt or grouped sub-questions, use cluster-robust SEs.
- [ ] **Paired comparison used?** Evaluate both models on the *exact same items* and run a paired bootstrap or McNemar test.
- [ ] **Enough statistical power?** Check `required_sample_size()` before claiming a 1–2% gain is meaningful.
- [ ] **Right reliability metric?** Use `pass@k` for best-of-k capability, and **`pass^k`** for agentic/production reliability.
- [ ] **Judge audited for bias?** Check position-swap consistency, verbosity bias, and self-family preference leakage.
- [ ] **Judge calibrated against humans?** Measure Cohen's $\kappa$ (`≥ 0.6`) and report **PPI / bias-corrected CIs** — never raw judge scores alone.
- [ ] **Contamination checked?** Test perturbed/fresh twins and check Min-K% score separation.
- [ ] **Saturation & broken items checked?** Inspect item pass rates and fit a simple 2PL IRT model to flag dead-easy or negatively discriminating questions.

---

## How to Use These Helpers on Real Model Outputs

Once you evaluate real models (Claude, GPT, Llama, Qwen, etc.), export paired item-level JSONL results:

```json
{"id": "q_001", "model_a": 1, "model_b": 0}
{"id": "q_002", "model_a": 1, "model_b": 1}
{"id": "q_003", "model_a": 0, "model_b": 1}
```

Then pass them directly into `audit_eval_records(records)` from [`01_statistical_rigor_and_power.ipynb`](./01_statistical_rigor_and_power.ipynb):

```python
import json

with open("my_eval_results.jsonl") as f:
    records = [json.loads(line) for line in f]

audit_eval_records(records)
```

---

## Quickstart (Reproduce Locally)

Zero external datasets or API keys needed. Runs cleanly on CPU or GPU:

```bash
pip install numpy scipy pandas matplotlib torch jupyter
jupyter notebook
```

Open any of the three notebooks and run **Kernel → Restart & Run All** (~32 seconds total across all three).

---

## Honest Limitations

- **Notebooks 01 & 02 use controlled simulations** so exact ground truth is known (which lets us prove 95% CI coverage, false-positive rates, and exact bias correction). Pairing them with real human-labeled subsets from your own domain is the natural next step.
- **Notebook 03 uses a tiny `87K`-parameter Transformer** on synthetic modular arithmetic so contamination effects can be created intentionally and audited cleanly on CPU. On frontier LLMs, exact n-gram overlap, paraphrased leakage, and pre-training distribution shift are subtler — combine multiple detectors (perturbation tests + live benchmarks + Min-K%) rather than relying on one score alone.
- **Binary pass/fail focus:** All formulas here target binary grading (`0/1`). Multi-level rubric scores (`1–5`) follow the same paired/clustered bootstrap and PPI principles using continuous sample means and variances.

---

## Further Reading (2024–2026 Eval Research Themes)

- *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations* (Anthropic, 2024) — clustered SEs, paired comparisons, power analysis.
- *Prediction-Powered Inference* (Angelopoulos et al., *Science*) — unbiased estimates and valid CIs when mixing cheap model predictions with small human calibration sets.
- *Detecting Pretraining Data from Large Language Models* (Shi et al., *ICLR*) — Min-K% Probability membership inference.
- *Preference Leakage: A Contamination Problem in LLM-as-a-Judge* (*ICLR 2025/2026*) — same-family judge bias when grading synthetic outputs.
- Dynamic/contamination-resistant benchmarks: **LiveBench**, **LiveCodeBench**, **SWE-bench Verified**, **GPQA Diamond**, **Humanity's Last Exam (HLE)**.

---

*Built as an independent, readable, fully reproducible LLM evaluation science lab.*
