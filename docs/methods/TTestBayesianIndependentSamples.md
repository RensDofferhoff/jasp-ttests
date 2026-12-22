# Methods Card: Bayesian Independent Samples T-Test (`TTestBayesianIndependentSamples`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, preprocessing, missing-value handling, tables, plots, and footnotes in `jasp-ttests` (`src/jasp_ttests/bayesian_independent.py`) onto the mathematical derivations in **`jaspBayesCore`** ([Chapter 01: Bayesian T-Tests](../../../../../tmp/jaspbayes-rs/docs/methods/01-ttests.md)) and shared workflows in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md)).

- **Analysis ID:** `TTestBayesianIndependentSamples`
- **Source:** `python/modules/jasp-ttests/src/jasp_ttests/bayesian_independent.py`, `_common.py`, `independent.py`
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs`) — Chapter 01 Equations `(1.1)`–`(1.6)`, `(2.1)`–`(2.3)`, `(4.1)`–`(4.4)`
- **Reference R Implementation:** `jaspTTests` + `BayesFactor 0.9.12-4.8` (`ttestBF` / `ttest.tstat`, and `jaspTTests` Gibbs sampler for Bayesian Mann–Whitney)

---

## 1. Statistical Model & Hypotheses

Given two independent groups $X = (x_1, \dots, x_{n_1})$ (Group 1) and $Y = (y_1, \dots, y_{n_2})$ (Group 2), the standardized effect size is oriented as **Group 1 minus Group 2**:

- **Student (`test = "student"`):** Normal equal-variance model with pooled sample standard deviation $s_p$, effective sample size $n_{\mathrm{eff}} = \frac{n_1 n_2}{n_1 + n_2}$, degrees of freedom $\nu = n_1 + n_2 - 2$, and pooled $t$ statistic $t = (\bar{x} - \bar{y}) / \bigl(s_p \sqrt{1/n_1 + 1/n_2}\bigr)$ (see Chapter 01, Eq. `(1.1)`).
  - $\mathcal{H}_0: \delta = 0$
  - $\mathcal{H}_1$ (`two-sided`): $\delta \neq 0$
  - $\mathcal{H}_+$ (`greater`): $\delta > 0$ ($\mu_1 > \mu_2$)
  - $\mathcal{H}_-$ (`less`): $\delta < 0$ ($\mu_1 < \mu_2$)
- **Mann–Whitney (`test = "mann_whitney"`, alias `"wilcoxon"`):** Rank-based latent-normal shift model (van Doorn et al., 2020) with Cauchy prior $\delta \sim \mathrm{Cauchy}(0, r)$ truncated to the hypothesis support and reported Mann–Whitney $W$ statistic (see Chapter 01, Section 4, Eq. `(4.1)`–`(4.3)`).

---

## 2. QML Option Mapping & Defaults

| UI / QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `dependent` | `dependent` | `[]` | One or more scale variables; each variable is analyzed independently in its own cached `@jasp.step`. |
| `group` | `group` | `""` | Grouping factor; must have **exactly 2 non-null levels** (see Section 3). |
| `test` | `test_type` | `"student"` | `"student"` $\to$ `ttest_bf_from_stat` / `informed_ttest_bf`; `"mann_whitney"` (or `"wilcoxon"`) $\to$ `wilcoxon_bf(..., paired=False)`. |
| `alternative` | `alternative` | `"two-sided"` | `"two-sided"`, `"greater"`, or `"less"` (normalized via `jasp_bayes.normalize_hypothesis`). |
| `bayesFactorType` | `bf_type` | `"BF10"` | Display transform via `jasp_graphs.bf_display_value`: `"BF10"`, `"BF01"`, or `"LogBF10"`. |
| `effectSizeStandardized` / `priorWidth` | `prior_type`, `prior_scale` | `"default"`, $r = \sqrt{2}/2$ *(QML `0.707`)* | Default JZS Cauchy $\delta \sim \mathrm{Cauchy}(0, r)$ (Eq. `(1.2)`–`(1.3)`). **Mann–Whitney always coerces `prior_type = "default"`** using `prior_scale`. |
| `informativeStandardizedEffectSize` + `informative*` | `prior_type`, `prior_location`, `prior_scale`, `prior_df` | `"cauchy"` / `"t"` / `"normal"` | Student informed priors (Eq. `(2.1)`–`(2.3)`): $\mathrm{Cauchy}(\mu_0, \gamma)$, $t_\kappa(\mu_0, \gamma)$, or $\mathcal{N}(\mu_0, \sigma_0^2)$. |
| `wilcoxonSamples`, `wilcoxon_chains`, `setSeed`, `seed` | `wilcoxon_samples`, `wilcoxon_chains`, `set_seed`, `seed` | `1000`, `5`, `False`, `1` | Gibbs sampler settings for Mann–Whitney (`100 <= samples <= 50000`, `1 <= chains <= 16`). When `setSeed = False`, deterministic seed `1` is passed and frozen in CAS via `@jasp.step(cache="always")`. |
| `naAction` | `na_action` | `"perDependent"` | `"perDependent"` (exclude missing values per variable) or `"listwise"` (complete cases across all selected dependents when $\ge 2$ dependents). |
| `priorAndPosteriorPlot*` | `prior_and_posterior_plot*` | `False`, info `True`, CI `0.95` | Posterior curve, median, equal-tailed CrI, and Savage–Dickey points (`@method:informed-ttest-posterior-curve` for Student; shifted $t_\nu$ reconstruction for Mann–Whitney). |
| `bfRobustnessPlot*` | `bf_robustness_plot*` | `False`, info `True` | Enabled **only** when `test == "student"` and `prior_type == "default"`. Sweeps $r \in [0.0005, 1.5]$ via `jasp_bayes.make_prior_width_grid` + `jaspbayes_rs.robustness_curve`. |
| `bfSequentialPlot*` | `bf_sequential_plot*` | `False`, robustness `False` | Enabled **only** when `test == "student"` and `prior_type == "default"`. Calls `jaspbayes_rs.sequential_independent(..., max_points=250)` (and optionally overlays Wide $r=1$, Ultrawide $r=\sqrt{2}$). |
| `descriptives`, `descriptivesPlot*`, `barPlot*`, `raincloudPlot*` | `descriptives*`, `bar_plot*`, `raincloud_*` | `False`, CI `0.95` | Group means, SD, SE, CV, and Jeffreys-prior Credible Intervals (Section 4). |

---

## 3. Data Preprocessing, Level Ordering & Guardrails

1. **Group level ordering (`ordered_group_levels`):** Determined once on the full grouping column *before* per-variable missing-value filtering:
   - Preserves factor category order for `pl.Enum` / `pl.Categorical` columns (never re-sorting alphabetically);
   - Sorts numerically for numeric columns;
   - Sorts lexicographically for raw string columns.
   - Raises an error if the number of distinct non-null levels is not 2.
2. **Per-variable validation (`_per_var_error`):**
   - **Non-finite check:** Rejects variables containing `±Inf` in rows with a non-null group (`"Infinity found in '<var>'."`).
   - **Sample size check:** Requires $n_1 \ge 2$ and $n_2 \ge 2$ after grouping and NA filtering.
   - **Zero-variance check:** Rejects variables where $s_1 = 0$ and $s_2 = 0$ simultaneously (`"The variance in '<var>' is equal to 0 after grouping on '<group>'."`).
   - **Zero pooled SE with unequal means:** `_pooled_t_stat` maps $s_p = 0, \bar{x} \neq \bar{y}$ to $\pm\infty$ and $s_p = 0, \bar{x} = \bar{y}$ to $t = 0$.
   - **Mann–Whitney sample cap:** Caps total observations at $n_1 + n_2 \le 50{,}000$ to protect against $O(N \cdot S \cdot C)$ Gibbs runtime; recommends Student Bayesian t-test or Classical Mann–Whitney above this threshold.
   - Failed variables emit a `NaN` row with a cell-targeted footnote on the BF column rather than aborting other selected dependents.

---

## 4. Tables, Plots & Auxiliary Formulas

### Main Inference Table (`bayesian_ttest_main`)
- **Student:** Columns `[variable, BF symbol, error %]`, where `error % = 100 * rel_error` is the quadrature relative error bound returned by `jaspBayesCore` (`1e-10`% for closed-form two-sided Informed Normal).
- **Mann–Whitney:** Columns `[variable, BF symbol, W, Rhat]`, plus footnote: *"Result based on data augmentation algorithm with 5 chains of `<wilcoxonSamples>` iterations."*
- **Directional footnote:** Attached for `"greater"` / `"less"` naming the exact Group 1 and Group 2 display labels.

### Group Descriptives & Jeffreys Credible Interval (`posterior_summary_group_mean`)
For each group $g \in \lbrace 1, 2\rbrace$ with sample size $n_g$, sample mean $\bar{y}_g$, sample standard deviation $s_g$ (ddof $= 1$), $\mathrm{SE}_g = s_g / \sqrt{n_g}$, and $\mathrm{CV}_g = s_g / \bar{y}_g$ (`NaN` if $\bar{y}_g = 0$), the marginal posterior of the group mean under the reference Jeffreys prior $p(\mu_g, \sigma_g) \propto 1/\sigma_g$ is:
```math
\mu_g \mid y_g \sim t_{n_g - 1}\!\left(\bar{y}_g,\, \frac{s_g}{\sqrt{n_g}}\right)
```
yielding the exact equal-tailed $(1 - \alpha)$ credible interval $\bar{y}_g \pm t_{1 - \alpha/2, n_g - 1} \frac{s_g}{\sqrt{n_g}}$ (blank / `None` when $n_g < 2$ or $s_g = 0$). Used in `Group Descriptives`, `Descriptives Plot`, and `Bar Plot` (when `barPlotErrorType == "ci"`).

### Posterior Density Plot Reconstruction
- **Student:** Exact normalized posterior curve on an adaptive grid via `informed_posterior_curve` (Chapter 01, Eq. `(1.4)`–`(1.5)`).
- **Mann–Whitney (`build_wilcoxon_posterior_curve`):** Smoothly reconstructs the plotted posterior curve as a shifted Student $t_\nu$ ($\nu = n_1 + n_2 - 2$) centered at the MCMC median with scale $\hat{s} = (\mathrm{CI}_{0.975} - \mathrm{CI}_{0.025}) / (2 t_{0.975, \nu})$ (renormalized on the directional half-line for one-sided hypotheses), while preserving the Rao–Blackwellized Savage–Dickey `bf10` and `posterior_at_zero = prior_at_zero / bf10`.

---

## 5. Known Differences vs. `jaspTTests` R & `BayesFactor 0.9.12-4.8`

| Area | `jaspTTests` R + `BayesFactor 0.9.12-4.8` | `jasp-ttests` + `jaspBayesCore` |
|---|---|---|
| **Student JZS & One-Sided Robustness** | Uses `BayesFactor::ttest.tstat` (which falls back to 10,000-draw Monte Carlo for one-sided robustness sweeps and can fail on extreme opposing tails). | Deterministic log-space quadrature for every BF, posterior summary, and robustness point — zero Monte Carlo jitter and finite log-BFs on extreme opposing tails (e.g., $t = 12$, `less`). |
| **Informed Normal `error %`** | Reported as blank (`NA`) because closed-form expression has no `stats::integrate` error return. | Reports `error % = 1e-10` (`rel_error = 1e-12`), reflecting exact closed-form evaluation precision. |
| **Mann–Whitney Gibbs Sampler** | `jaspTTests` R contains a proposal-overwrite bug (`oldDeltaProp <- ±0.5 * oldDeltaProp`) biasing $\mathrm{BF}_{10}$ downward, omits burn-in, and estimates $p(0 \mid y)$ via `logspline` KDE. | Fixes the proposal bug (matching the exact van Doorn et al., 2020 analytical benchmark $\mathrm{BF}_{10} = 1.1380$ at $n_1=n_2=3, W=1$), applies burn-in $\max(S/4, 200)$, and uses Rao–Blackwellized Savage–Dickey estimation. |
| **Mann–Whitney Posterior Plot** | Non-parametric `logspline` KDE over MCMC draws. | Smooth shifted $t_\nu$ density matched to MCMC median and 95% CrI, anchored to the Rao–Blackwellized Savage–Dickey ratio at $\delta = 0$. |
| **Sequential Analysis Trajectory** | Evaluates every prefix including leading degenerate prefixes ($n_1 < 2$ or $n_2 < 2$) padded as $\mathrm{BF} = 1$. | Uses $O(N)$ prefix sums + Rayon (`sequential_independent`), begins at the first prefix with $n_1 \ge 2$ and $n_2 \ge 2$, and uniformly strides to $\le 250$ checkpoints (always retaining the first valid and final observations) for large $N$. |
