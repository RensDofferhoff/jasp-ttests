# Methods Card: Bayesian One-Sample T-Test (`TTestBayesianOneSample`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, preprocessing, missing-value handling, tables, plots, and footnotes in `jasp-ttests` (`src/jasp_ttests/bayesian_one_sample.py`) onto the mathematical derivations in **`jaspBayesCore`** ([Chapter 01: Bayesian T-Tests](../../../../../tmp/jaspbayes-rs/docs/methods/01-ttests.md)) and shared workflows in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md)).

- **Analysis ID:** `TTestBayesianOneSample`
- **Source:** `python/modules/jasp-ttests/src/jasp_ttests/bayesian_one_sample.py`, `_common.py`, `one_sample.py`
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs`) — Chapter 01 Equations `(1.1)`–`(1.6)`, `(2.1)`–`(2.3)`, `(4.1)`–`(4.4)`
- **Reference R Implementation:** `jaspTTests` + `BayesFactor 0.9.12-4.8` (`ttestBF` / `ttest.tstat`, and `jaspTTests` signed-rank Gibbs sampler for Bayesian Wilcoxon Signed-Rank)

---

## 1. Statistical Model & Hypotheses

Given a single scale sample $X = (x_1, \dots, x_n)$ tested against a null constant $\mu_0$ (`testValue`, default $0$), define shifted observations $d_i = x_i - \mu_0$ and standardized effect size $\delta = (\mu - \mu_0) / \sigma$:

- **Student (`test = "student"`):** Normal one-sample model with sample mean $\bar{x}$, sample standard deviation $s$ (ddof $= 1$), $\mathrm{SE} = s / \sqrt{n}$, effective sample size $n_{\mathrm{eff}} = n$, degrees of freedom $\nu = n - 1$, and $t = (\bar{x} - \mu_0) / (s / \sqrt{n})$ (Chapter 01, Eq. `(1.1)`, `@method:jzs-ttest-one-sample`, dispatched via `ttest_bf_from_stat` / `informed_ttest_bf` with `n2 = None`).
  - $\mathcal{H}_0: \delta = 0$ ($\mu = \mu_0$)
  - $\mathcal{H}_1$ (`two-sided`, QML `"twoSided"`): $\delta \neq 0$ ($\mu \neq \mu_0$)
  - $\mathcal{H}_+$ (`greater`): $\delta > 0$ ($\mu > \mu_0$)
  - $\mathcal{H}_-$ (`less`): $\delta < 0$ ($\mu < \mu_0$)
- **Wilcoxon signed-rank (`test = "wilcoxon"`):** Rank-based latent-normal model on $d_i = x_i - \mu_0$ (van Doorn et al., 2020) with prior $\delta \sim \mathrm{Cauchy}(0, r)$ truncated to the hypothesis support, retaining exact zero differences ($x_i = \mu_0$) via the symmetric conditional Eq. `(4.1)`, reporting positive rank-sum $W^+$ over non-zero differences, Gelman–Rubin $\hat{R}$, and Rao–Blackwellized Savage–Dickey $\mathrm{BF}$ (Chapter 01, Section 4, Eq. `(4.1)`–`(4.4)`, `@method:rank-wilcoxon-signed-rank-bf`, `@method:rank-savage-dickey-rb`).

---

## 2. QML Option Mapping & Defaults

| UI / QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `dependent` | `dependent` | `[]` | One or more scale variables (`coerce_str_list`); each variable runs independently in its own cached `@jasp.step`. |
| `testValue` | `test_value` | `0.0` | Null constant $\mu_0$ subtracted from each observation ($x_i - \mu_0$); also drawn as `reference_value` on Descriptives and Bar plots. |
| `standardizedEffectSize` | `standardized_effect_size` | `True` | Hidden QML compatibility checkbox (`visible: false`); accepted without altering dispatch (all priors act on $\delta$). |
| `test` | `test_type` | `"student"` | `"student"` $\to$ `ttest_bf_from_stat` / `informed_ttest_bf` (`n2=None`); `"wilcoxon"` $\to$ `wilcoxon_bf(shifted, None, paired=False, ...)`. |
| `alternative` | `alternative` | `"two-sided"` | `"two-sided"` (QML `"twoSided"`), `"greater"`, or `"less"` (normalized by `normalize_alternative`). |
| `bayesFactorType` | `bf_type` | `"BF10"` | Display transform via `jasp_graphs.bf_display_value(..., log_bf10=...)`: `"BF10"`, `"BF01"`, or `"LogBF10"`. |
| `effectSizeStandardized`, `defaultStandardizedEffectSize`, `priorWidth` | `prior_type`, `prior_scale` | `"default"`, $r = \sqrt{2}/2$ *(QML `0.707`)* | Default JZS Cauchy $\delta \sim \mathrm{Cauchy}(0, r)$ (Eq. `(1.2)`–`(1.3)`, `@method:jzs-ttest-bf`). **Wilcoxon always coerces `prior_type = "default"`** using `priorWidth`, ignoring all `informative*` fields. |
| `informativeStandardizedEffectSize`, `informativeCauchyLocation`, `informativeCauchyScale` | `prior_type = "cauchy"`, `prior_location`, `prior_scale` | `0.0`, `0.707` | Student informed Cauchy prior $\mathrm{Cauchy}(\mu_0, \gamma)$ (`@method:informed-ttest-bf`, Eq. `(2.1)`–`(2.2)`). |
| `informativeTLocation`, `informativeTScale`, `informativeTDf` | `prior_type = "t"`, `prior_location`, `prior_scale`, `prior_df` | `0.0`, `0.707`, `1.0` | Student informed $t$ prior $t_\kappa(\mu_0, \gamma)$ (`@method:informed-ttest-bf`, Eq. `(2.1)`–`(2.2)`). |
| `informativeNormalMean`, `informativeNormalStd` | `prior_type = "normal"`, `prior_location`, `prior_scale` | `0.0`, `0.707` | Student informed Normal prior $\mathcal{N}(\mu_0, \sigma_0^2)$ (`@method:informed-ttest-bf`, closed-form Eq. `(2.3)` for two-sided; Eq. `(2.2)` for one-sided). |
| `wilcoxonSamples`, `wilcoxon_chains`, `setSeed`, `seed` | `wilcoxon_samples`, `wilcoxon_chains`, `set_seed`, `seed` | `1000`, `5`, `False`, `1` | Gibbs sampler settings (`100 <= samples <= 50000`, QML max `10000`; `1 <= chains <= 16`, engine enforces $C \ge 2$). Effective seed is `seed if set_seed else 1`, frozen in CAS via `@jasp.step(cache="always")`. |
| `naAction` | `na_action` | `"perDependent"` | `"perDependent"` (or `"perVariable"`): exclude nulls per variable; `"listwise"`: complete rows across `sorted(set(dependent))` only when `len(dependent) > 1`. |
| `priorAndPosteriorPlot`, `priorAndPosteriorPlotAdditionalInfo`, `priorAndPosteriorPlotCiLevel` | `prior_and_posterior_plot`, `prior_and_posterior_plot_additional_info`, `prior_and_posterior_plot_ci_level` | `False`, `True`, `0.95` | Posterior curve, median, equal-tailed CrI, pizza wheel, and Savage–Dickey points (`@method:informed-ttest-posterior-summary`, `@method:informed-ttest-posterior-curve` for Student; shifted $t_{n-1}$ for Wilcoxon). `PercentField` values in $(1, 100)$ auto-divide by $100$. |
| `bfRobustnessPlot`, `bfRobustnessPlotAdditionalInfo` | `bf_robustness_plot`, `bf_robustness_plot_additional_info` | `False`, `True` | Enabled **only** when `test == "student"` and `prior_type == "default"`. Sweeps $r \in [0.0005, \max(1.5, r_{\mathrm{user}})]$ (400+ points) via `jasp_bayes.make_prior_width_grid` + `jaspbayes_rs.robustness_curve` (`@method:jzs-ttest-robustness`). |
| `bfSequentialPlot`, `bfSequentialPlotRobustness` | `bf_sequential_plot`, `bf_sequential_plot_robustness` | `False`, `False` | Enabled **only** when `test == "student"` and `prior_type == "default"`. Calls `jaspbayes_rs.sequential_one_sample(x, mu0=test_value, ...)` (`@method:jzs-ttest-sequential-one-sample`); optionally overlays Wide ($r=1$) and Ultrawide ($r=\sqrt{2}$) via `jasp_bayes.build_sequential_chart` (`show_pizza=True`). |
| `descriptives`, `descriptivesPlot`, `descriptivesPlotCiLevel` | `descriptives`, `descriptives_plot`, `descriptives_plot_ci_level` | `False`, `False`, `0.95` | Sample $N$, Mean, SD, SE, CV, and Jeffreys-prior CrI (Section 4). **`descriptivesPlotCiLevel` controls the CrI width of both the Descriptives table and Descriptives Plot.** |
| `barPlot`, `barPlotErrorType`, `barPlotCiLevel`, `barPlotYAxisFixedToZero` | `bar_plot`, `bar_plot_error_type`, `bar_plot_ci_level`, `bar_plot_y_axis_fixed_to_zero` | `False`, `"ci"`, `0.95`, `True` | Bar plot of sample mean with Jeffreys CrI (`"ci"`) or $\pm\mathrm{SE}$ (`"se"`) error bars, optional zero baseline, and horizontal reference line at `testValue`. |
| `raincloudPlot`, `raincloudPlotHorizontal` | `raincloud_plot`, `raincloud_horizontal` | `False`, `False` | Single-group raincloud of finite non-null rows inside `report.optional(...)`, guarded at `max_rows = 50_000` (`load_raincloud_indexed_frame`, `cache="never"`). |

---

## 3. Data Preprocessing, Missing-Value Policy & Guardrails

1. **Empty variable selection:** Emits an empty `bayesian_ttest_main` table titled `"Bayesian One Sample T-Test"` and an info callout (`setup_hint`: *"Select at least one dependent variable to run the analysis."*).
2. **Missing-value policy (`naAction`):**
   - `"perDependent"` (default; `"perVariable"` behaves identically): selects `data.select([var])` and drops nulls independently per variable, preserving per-column CAS isolation.
   - `"listwise"` (active only when `len(dependent) > 1`): selects all dependents and keeps rows with no nulls across `sorted(set(dependent))`.
3. **Per-variable validation (isolated to a `NaN` row with cell-targeted footnote on `col="bf"`, never aborting other dependents; failed variables emit no plots):**
   - **Infinity check:** Rejects `±Inf` in non-null active column(s) with *"Infinity found in `'<var>'`."* (no descriptives row emitted).
   - **Sample size check ($n < 2$):** Rejects variables with fewer than 2 finite observations with *"Number of observations is < 2 in `'<var>'`."* If `descriptives` is enabled, still emits a descriptives row from the column's finite non-null values (`mean` if $n \ge 1$, `sd`/`se`/`cv = NaN`, `ci_lo`/`ci_hi = None`).
   - **Zero-variance check ($s = 0$):** Intercepted before engine dispatch with *"The variance in `'<var>'` is equal to 0."* (even though `_one_sample_t_stat` maps `se == 0` to `0` or `±Inf`). If `descriptives` is enabled, emits `sd = 0`, `se = 0`, `cv = 0` (when $\bar{x} \neq 0$, else `NaN`), and blank (`None`) CrI bounds.
   - **Wilcoxon sample cap & runtime errors:** Caps Wilcoxon at $n \le 50{,}000$ observations (*"Bayesian Wilcoxon sampling is limited to 50,000 observations (got `<n>` for `'<var>'`)."*); any `ValueError` from `wilcoxon_bf` (e.g., all shifted differences equal to zero) is isolated into a `NaN` row + footnote on `bf`.
4. **Caching & deterministic seeding:** Summary extraction, Student BF, posterior curve, robustness sweep, and sequential trajectory each run inside per-variable `@jasp.step` boundaries. `compute_bayesian_one_sample_wilcoxon` uses `@jasp.step(cache="always")` with seed `opts.seed if opts.set_seed else 1`, freezing the MCMC draw in CAS. Raincloud plots use `cache="never"` with `max_rows = 50_000` so oversized datasets emit an overridable warning card instead of failing the main table.

---

## 4. Tables, Plots & Auxiliary Formulas

### Main Inference Table (`bayesian_ttest_main`)
- **Student** (title `"Bayesian One Sample T-Test"`): Columns `[var, BF symbol, error %]`, where `error % = 100 * rel_error` (`1e-10`% for closed-form two-sided Informed Normal; blank/`None` on failed rows).
- **Wilcoxon** (title `"Bayesian Wilcoxon Signed-Rank Test"`): Columns `[var, BF symbol, W, Rhat]` (`NaN` on failed rows), plus table footnote: *"Result based on data augmentation algorithm with 5 chains of `<wilcoxonSamples>` iterations."* (Footnote text hardcodes the QML default `5` chains even if `wilcoxon_chains` is overridden programmatically.)
- **Hypothesis / test-value footnote:** Emits *"For all tests, the alternative hypothesis specifies that the population mean is greater than `<testValue:g>`."* (`greater`), *"...is less than `<testValue:g>`."* (`less`), or *"...differs from `<testValue:g>`."* (`two-sided` only when `testValue != 0`).

### Descriptives Table, Descriptives Plot & Bar Plot (`posterior_summary_group_mean`)
For finite sample $x$ with size $n$, mean $\bar{x}$, SD $s$ (ddof $= 1$), $\mathrm{SE} = s/\sqrt{n}$, and signed $\mathrm{CV} = s/\bar{x}$ (`NaN` if $\bar{x} = 0$), the marginal posterior under the Jeffreys reference prior $p(\mu, \sigma) \propto 1/\sigma$ is:
```math
\mu \mid x \sim t_{n - 1}\!\left(\bar{x},\, \frac{s}{\sqrt{n}}\right)
```
giving equal-tailed $(1 - \alpha)$ CrI $\bar{x} \pm t_{1 - \alpha/2, n - 1} \frac{s}{\sqrt{n}}$ (blank/`None` when $n < 2$ or $s = 0$). Both `Descriptives Plot` (`connect_groups=False`) and `Bar Plot` draw a horizontal reference line at `testValue`. When CrI bounds are unavailable due to zero variance, `Descriptives Plot` and `Bar Plot` (`barPlotErrorType == "ci"` only, not `"se"`) attach the caption *"Credible intervals are unavailable for measures with zero variance."*

### Prior & Posterior, Robustness & Sequential Plots
- **Student Prior & Posterior (`compute_posterior_curve_generic`):** Calls `jaspbayes_rs.ttest_posterior_summary` / `informed_posterior_summary` (`n_points = 200`, Chapter 01 Eq. `(1.4)`–`(1.5)`), expands the plotting grid to the canonical display window around $[-2.5, 2.5]$ (or $\mu_0 \pm 2\gamma$) and $\mathrm{CI} \pm 1.5\Delta$ (clipped at $0$ for directional tests), evaluates exact truncated prior density via SciPy, linearly interpolates the Rust posterior density, and retains exact Rust `prior_at_zero` and `posterior_at_zero`.
- **Wilcoxon Prior & Posterior (`build_wilcoxon_posterior_curve`):** Smoothly reconstructs a shifted Student $t_{n-1}$ density centered at the MCMC median with scale $\hat{s} = (\mathrm{CI}_{0.975} - \mathrm{CI}_{0.025}) / (2 t_{0.975, n-1})$ (renormalized on the directional half-line for one-sided hypotheses; `posterior_at_zero` uses the shifted $t$ PDF at $0$ for `two-sided` and anchors to `prior_at_zero / bf10` for `greater`/`less` when `bf10` is finite and positive).
- **Sequential Trajectory (`compute_one_sample_sequential_curve`):** Calls `jaspbayes_rs.sequential_one_sample` (Eq. `(1.6)`): evaluates every integer $k \in \lbrace 2, \dots, n\rbrace$ for $n \le 500$, or `np.unique(np.linspace(2, n, 250, dtype=int64))` for $n > 500$, emitting $\mathrm{BF}_{10} = 1$ ($\ln\mathrm{BF}_{10} = 0$) on zero-SE prefixes.

---

## 5. Known Differences vs. `jaspTTests` R & `BayesFactor 0.9.12-4.8`

| Area | `jaspTTests` R + `BayesFactor 0.9.12-4.8` | `jasp-ttests` + `jaspBayesCore` |
|---|---|---|
| **Student JZS & One-Sided Robustness** | Uses `BayesFactor::ttest.tstat` (10,000-draw Monte Carlo fallback for one-sided robustness; complement-subtraction cancellation on extreme opposing tails). | Deterministic log-space quadrature for every BF, posterior summary, and robustness grid point (Eq. `(1.2)`–`(1.3)`), with zero MC jitter and exact opposing tails. |
| **Informed Normal `error %`** | Reported as blank (`NA`) because the closed form has no `stats::integrate` error bound. | Reports `error % = 1e-10` (`rel_error = 1e-12`, Eq. `(2.3)`). |
| **Wilcoxon Signed-Rank Gibbs & Zeros** | Estimates $p(0 \mid x)$ and directional masses via `logspline` KDE over MCMC draws. | Applies explicit burn-in $\max(\lfloor S/4 \rfloor, 200)$, draws exact symmetric truncated-normal latents $\mathcal{TN}(\delta, 1; -b_0, +b_0)$ for exact zero differences $x_i = \mu_0$ (Eq. `(4.1)`), and uses log-space Rao–Blackwellized Savage–Dickey estimation (Eq. `(4.3)`–`(4.4)`). |
| **Wilcoxon Posterior Plot** | Non-parametric `logspline` KDE over MCMC draws. | Smooth shifted $t_{n-1}$ reconstruction matched to MCMC median and 95% CrI (with one-sided `posterior_at_zero` anchored to `prior_at_zero / bf10`). |
| **Sequential Analysis Trajectory** | Evaluates every prefix from $n = 1$ (padding $n = 1$ as $\mathrm{BF} = 1$). | Uses $O(N)$ centered prefix sums + Rayon (`sequential_one_sample`), starts at $k = 2$, emits $\mathrm{BF} = 1$ on zero-SE prefixes, strides to $\le 250$ checkpoints for $n > 500$, and restricts the plot to `student` + `default` prior. |
| **Descriptives CrI & Default Seeding** | Fixed 95% CrI in Descriptives table; unseeded RNG when `setSeed = False`. | Descriptives table CrI width tracks `descriptivesPlotCiLevel` (default 95%); passes deterministic `seed = 1` frozen via `@jasp.step(cache="always")` when `setSeed = False`. |
