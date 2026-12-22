# Methods Card: Bayesian Paired Samples T-Test (`TTestBayesianPairedSamples`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, preprocessing, missing-value handling, tables, plots, and footnotes in `jasp-ttests` (`src/jasp_ttests/bayesian_paired.py`) onto the mathematical derivations in **`jaspBayesCore`** ([Chapter 01: Bayesian T-Tests](../../../../../tmp/jaspbayes-rs/docs/methods/01-ttests.md)) and shared workflows in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md)).

- **Analysis ID:** `TTestBayesianPairedSamples`
- **Source:** `python/modules/jasp-ttests/src/jasp_ttests/bayesian_paired.py`, `_common.py`, `paired.py`
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs`) — Chapter 01 Equations `(1.1)`–`(1.6)`, `(2.1)`–`(2.3)`, `(4.1)`–`(4.4)`
- **Reference R Implementation:** `jaspTTests` + `BayesFactor 0.9.12-4.8` (`ttestBF` / `ttest.tstat`, and `jaspTTests` signed-rank Gibbs sampler for Bayesian Wilcoxon Signed-Rank)

---

## 1. Statistical Model & Hypotheses

Given paired observations $(X, Y) = \bigl((x_1, y_1), \dots, (x_n, y_n)\bigr)$ (Measure 1 and Measure 2), paired differences are oriented as **Measure 1 minus Measure 2**, $d_i = x_i - y_i$ ($i = 1, \dots, n$), with standardized effect size $\delta = \mu_d / \sigma_d$:

- **Student (`test = "student"`):** Normal one-sample model on paired differences $d_i$ with mean $\bar{d}$, sample standard deviation $s_d$ (ddof $= 1$), $\mathrm{SE}_d = s_d / \sqrt{n}$, effective sample size $n_{\mathrm{eff}} = n$, degrees of freedom $\nu = n - 1$, and $t = \bar{d} / (s_d / \sqrt{n})$ (Chapter 01, Eq. `(1.1)`, `@method:jzs-ttest-paired`, dispatched via `ttest_bf_from_stat` / `informed_ttest_bf` with `n2 = None`).
  - $\mathcal{H}_0: \delta = 0$ ($\mu_1 = \mu_2$)
  - $\mathcal{H}_1$ (`two-sided`, QML `"twoSided"`): $\delta \neq 0$ ($\mu_1 \neq \mu_2$)
  - $\mathcal{H}_+$ (`greater`): $\delta > 0$ ($\mu_1 > \mu_2$)
  - $\mathcal{H}_-$ (`less`): $\delta < 0$ ($\mu_1 < \mu_2$)
- **Wilcoxon signed-rank (`test = "wilcoxon"`):** Rank-based latent-normal model on paired differences $d_i = x_i - y_i$ (van Doorn et al., 2020) with prior $\delta \sim \mathrm{Cauchy}(0, r)$ truncated to the hypothesis support, retaining exact zero differences ($d_i = 0$) via the symmetric conditional Eq. `(4.1)`, reporting positive rank-sum $W^+$ over non-zero differences, Gelman–Rubin $\hat{R}$, and Rao–Blackwellized Savage–Dickey $\mathrm{BF}$ (Chapter 01, Section 4, Eq. `(4.1)`–`(4.4)`, `@method:rank-wilcoxon-signed-rank-bf`, `@method:rank-savage-dickey-rb`).

---

## 2. QML Option Mapping & Defaults

| UI / QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `pairs` | `pairs` | `[]` | List of `(Measure 1, Measure 2)` scale variable pairs (`coerce_pairs` drops incomplete pairs); each pair runs independently in its own cached `@jasp.step`. |
| `test` | `test_type` | `"student"` | `"student"` $\to$ `ttest_bf_from_stat` / `informed_ttest_bf` (`n2=None`); `"wilcoxon"` $\to$ `wilcoxon_bf(x, y, paired=True, ...)`. |
| `alternative` | `alternative` | `"two-sided"` | `"two-sided"` (QML `"twoSided"`), `"greater"`, or `"less"` (normalized by `normalize_alternative`). |
| `bayesFactorType` | `bf_type` | `"BF10"` | Display transform via `jasp_graphs.bf_display_value(..., log_bf10=...)`: `"BF10"`, `"BF01"`, or `"LogBF10"`. |
| `effectSizeStandardized`, `defaultStandardizedEffectSize`, `priorWidth` | `prior_type`, `prior_scale` | `"default"`, $r = \sqrt{2}/2$ *(QML `0.707`)* | Default JZS Cauchy $\delta \sim \mathrm{Cauchy}(0, r)$ (Eq. `(1.2)`–`(1.3)`, `@method:jzs-ttest-bf`). **Wilcoxon always coerces `prior_type = "default"`** using `priorWidth`, ignoring all `informative*` fields. |
| `informativeStandardizedEffectSize`, `informativeCauchyLocation`, `informativeCauchyScale` | `prior_type = "cauchy"`, `prior_location`, `prior_scale` | `0.0`, `0.707` | Student informed Cauchy prior $\mathrm{Cauchy}(\mu_0, \gamma)$ (`@method:informed-ttest-bf`, Eq. `(2.1)`–`(2.2)`). |
| `informativeTLocation`, `informativeTScale`, `informativeTDf` | `prior_type = "t"`, `prior_location`, `prior_scale`, `prior_df` | `0.0`, `0.707`, `1.0` | Student informed $t$ prior $t_\kappa(\mu_0, \gamma)$ (`@method:informed-ttest-bf`, Eq. `(2.1)`–`(2.2)`). |
| `informativeNormalMean`, `informativeNormalStd` | `prior_type = "normal"`, `prior_location`, `prior_scale` | `0.0`, `0.707` | Student informed Normal prior $\mathcal{N}(\mu_0, \sigma_0^2)$ (`@method:informed-ttest-bf`, closed-form Eq. `(2.3)` for two-sided; Eq. `(2.2)` for one-sided). |
| `wilcoxonSamples`, `wilcoxon_chains`, `setSeed`, `seed` | `wilcoxon_samples`, `wilcoxon_chains`, `set_seed`, `seed` | `1000`, `5`, `False`, `1` | Gibbs sampler settings (`100 <= samples <= 50000`, QML max `10000`; `1 <= chains <= 16`, engine enforces $C \ge 2$). Effective seed is `seed if set_seed else 1`, frozen in CAS via `@jasp.step(cache="always")`. |
| `naAction` | `na_action` | `"perDependent"` | `"perDependent"` (or `"perVariable"`): complete pairs per `(v1, v2)` for tests/plots, marginal finite observations per unique measure for Descriptives table; `"listwise"`: complete rows across all unique pair variables only when `len(pairs) > 1`. |
| `priorAndPosteriorPlot`, `priorAndPosteriorPlotAdditionalInfo`, `priorAndPosteriorPlotCiLevel` | `prior_and_posterior_plot`, `prior_and_posterior_plot_additional_info`, `prior_and_posterior_plot_ci_level` | `False`, `True`, `0.95` | Posterior curve, median, equal-tailed CrI, pizza wheel, and Savage–Dickey points (`@method:informed-ttest-posterior-summary`, `@method:informed-ttest-posterior-curve` for Student; shifted $t_{n-1}$ for Wilcoxon). `PercentField` values in $(1, 100)$ auto-divide by $100$. |
| `bfRobustnessPlot`, `bfRobustnessPlotAdditionalInfo` | `bf_robustness_plot`, `bf_robustness_plot_additional_info` | `False`, `True` | Enabled **only** when `test == "student"` and `prior_type == "default"`. Sweeps $r \in [0.0005, \max(1.5, r_{\mathrm{user}})]$ (400+ points) via `jasp_bayes.make_prior_width_grid` + `jaspbayes_rs.robustness_curve` (`@method:jzs-ttest-robustness`). |
| `bfSequentialPlot`, `bfSequentialPlotRobustness` | `bf_sequential_plot`, `bf_sequential_plot_robustness` | `False`, `False` | Enabled **only** when `test == "student"` and `prior_type == "default"`. Calls `jaspbayes_rs.sequential_one_sample(diff, mu0=0.0, ...)` (`@method:jzs-ttest-sequential-one-sample`) on $d_i = x_i - y_i$; optionally overlays Wide ($r=1$) and Ultrawide ($r=\sqrt{2}$) via `jasp_bayes.build_sequential_chart` (`show_pizza=True`). |
| `descriptives`, `descriptivesPlot`, `descriptivesPlotCiLevel` | `descriptives`, `descriptives_plot`, `descriptives_plot_ci_level` | `False`, `False`, `0.95` | Marginal Jeffreys CrI per unique measure in `Descriptives` table; complete-pair marginal Jeffreys CrI (connected means) in `Descriptives Plot`. **`descriptivesPlotCiLevel` controls the CrI width of both.** |
| `barPlot`, `barPlotErrorType`, `barPlotCiLevel`, `barPlotYAxisFixedToZero` | `bar_plot`, `bar_plot_error_type`, `bar_plot_ci_level`, `bar_plot_y_axis_fixed_to_zero` | `False`, `"ci"`, `0.95`, `True` | Two-bar plot (`Measure 1`, `Measure 2`) on complete pairs with marginal Jeffreys CrI (`"ci"`) or $\pm\mathrm{SE}$ (`"se"`) error bars and optional zero baseline. |
| `raincloudPlot` | `raincloud_plot` | `False` | Always-vertical (`horizontal=False`) two-measure raincloud plot of complete pairs (`row_ids = rids + rids`; no horizontal toggle in QML). |
| `differenceRaincloudPlot`, `differenceRaincloudPlotHorizontal` | `difference_raincloud_plot`, `difference_raincloud_horizontal` | `False`, `False` | Single-group raincloud plot of paired differences $x_i - y_i$ with optional horizontal orientation. Both raincloud plots share the `50_000`-row `report.optional(...)` guard (`load_raincloud_indexed_frame`, `cache="never"`). |

---

## 3. Data Preprocessing, Missing-Value Policy & Guardrails

1. **Empty pair selection:** Emits an empty `bayesian_ttest_main` table titled `"Bayesian Paired Samples T-Test"` plus an info callout (`setup_hint`: *"Select at least one variable pair to run the analysis."*).
2. **Missing-value policy (`naAction`) — tests/plots vs. Descriptives table:**
   - **Inference, sequential, descriptives/bar, and raincloud plots:** Under `"perDependent"` (default), each pair drops rows where either `v1` or `v2` is null (`extract_pair_arrays`); under `"listwise"` with `len(pairs) > 1`, rows must be complete across all unique columns (`sorted(set(_unique_pair_cols(pairs)))`). With a single pair (`len(pairs) == 1`), `use_listwise` is `False`, so both modes use complete pairs of `[v1, v2]`.
   - **Descriptives table:** Under `"perDependent"` (or single-pair `"listwise"`), reports **all marginal finite observations** for each unique measure in first-seen order (`_unique_pair_cols(pairs)`), not only complete pairs (matching `jaspTTests` R). With partial missingness, `Descriptives` table means/$N$s can therefore differ from the complete-pair means shown in `Descriptives Plot` and `Bar Plot`. Marginal rows are still emitted for measures belonging to failed pairs (supporting $n = 1$ with `sd`/`se`/`cv = NaN` and `ci_lo`/`ci_hi = None`).
3. **Per-pair validation (isolated to a `NaN` row with cell-targeted footnote on `col="bf"`, never aborting other pairs; failed pairs emit no plots):**
   - **Infinity check:** Rejects `±Inf` in non-null active column(s) with *"Infinity found in `'<d1> - <d2>'`."*
   - **Identical-variable check (`v1 == v2`):** Rejects self-paired variables with *"Variables `<d1>` and `<d2>` are the same!"* (isolated as a `NaN` row, unlike frequentist `TTestPairedSamples` which raises a `ValueError`).
   - **Sample size check ($n < 2$ complete pairs):** Emits *"No complete pairs are available for `'<d1> - <d2>'` (number of observations is < 2)."*
   - **Zero difference-variance check (`sd_diff == 0.0`):** Rejects constant differences (including both measures constant) with *"The variance of the difference between `'<d1>'` and `'<d2>'` is equal to 0."* **One constant measure is allowed:** when only one measure has zero variance while the other varies (`sd_diff > 0`), the Bayesian test succeeds, while that measure's CrI is omitted (`None`) in Descriptives and plots.
   - **Wilcoxon sample cap & runtime errors:** Caps Wilcoxon at $n \le 50{,}000$ complete pairs (*"Bayesian Wilcoxon sampling is limited to 50,000 pairs (got `<n>` for `'<v1>'` - `'<v2>'`)."*); any `ValueError` from `wilcoxon_bf` is isolated into a `NaN` row + footnote on `bf`.
4. **Caching & deterministic seeding:** Summary extraction, Student BF, posterior curve, robustness sweep, and sequential trajectory run inside per-pair `@jasp.step` boundaries (`data.select([v1, v2])` under `"perDependent"`). `compute_bayesian_paired_wilcoxon` uses `@jasp.step(cache="always")` with seed `opts.seed if opts.set_seed else 1`. Both raincloud plots share `load_raincloud_indexed_frame` (`cache="never"`, `max_rows = 50_000`) inside `report.optional(...)`.

---

## 4. Tables, Plots & Auxiliary Formulas

### Main Inference Table (`bayesian_ttest_main`)
- **Student** (title `"Bayesian Paired Samples T-Test"`): Columns `[Measure 1, Measure 2, BF symbol, error %]`, where `error % = 100 * rel_error` (`1e-10`% for closed-form two-sided Informed Normal; blank/`None` on failed rows).
- **Wilcoxon** (title `"Bayesian Wilcoxon Signed-Rank Test"`): Columns `[Measure 1, Measure 2, BF symbol, W, Rhat]` (`NaN` on failed rows), plus table footnote: *"Result based on data augmentation algorithm with 5 chains of `<wilcoxonSamples>` iterations."* (Footnote text hardcodes the QML default `5` chains even if `wilcoxon_chains` is overridden programmatically.)
- **Directional footnote:** Emits *"For all tests, the alternative hypothesis specifies that Measure 1 is greater than Measure 2."* (`greater`) or *"...is less than Measure 2."* (`less`).

### Descriptives Table, Descriptives Plot & Bar Plot (`posterior_summary_group_mean`)
Unlike frequentist `TTestPairedSamples` (which applies Morey within-subject SE normalization on paired plots), `TTestBayesianPairedSamples` computes the **unadjusted marginal Jeffreys-prior posterior** independently for each measure $m \in \lbrace 1, 2\rbrace$ under $p(\mu_m, \sigma_m) \propto 1/\sigma_m$ (matching `jaspTTests` R):
```math
\mu_m \mid y_m \sim t_{n_m - 1}\!\left(\bar{y}_m,\, \frac{s_m}{\sqrt{n_m}}\right)
```
yielding equal-tailed $(1 - \alpha)$ CrI $\bar{y}_m \pm t_{1 - \alpha/2, n_m - 1} \frac{s_m}{\sqrt{n_m}}$ (blank/`None` when $n_m < 2$ or $s_m = 0$) and signed $\mathrm{CV}_m = s_m / \bar{y}_m$ (`NaN` if $\bar{y}_m = 0$). `Descriptives` evaluates this on marginal finite columns (or listwise-filtered columns when `use_listwise`), whereas `Descriptives Plot` (`connect_groups=True`) and `Bar Plot` (`"ci"` uses `barPlotCiLevel`; `"se"` uses $\bar{y}_m \pm \mathrm{SE}_m$) evaluate it on **complete pairs** ($n_1 = n_2 = n$). If either measure has zero variance, `Descriptives Plot` and `Bar Plot` (`barPlotErrorType == "ci"` only, not `"se"`) attach the caption *"Credible intervals are unavailable for measures with zero variance."*

### Prior & Posterior, Robustness & Sequential Plots
- **Student Prior & Posterior (`compute_posterior_curve_generic`):** Calls `jaspbayes_rs.ttest_posterior_summary` / `informed_posterior_summary` (`n2 = None`, `n_points = 200`, Chapter 01 Eq. `(1.4)`–`(1.5)`) mapped onto the canonical display window, retaining exact Rust `prior_at_zero` and `posterior_at_zero`.
- **Wilcoxon Prior & Posterior (`build_wilcoxon_posterior_curve`):** Smoothly reconstructs a shifted Student $t_{n-1}$ density centered at the MCMC median with scale $\hat{s} = (\mathrm{CI}_{0.975} - \mathrm{CI}_{0.025}) / (2 t_{0.975, n-1})$ (renormalized on the directional half-line for one-sided hypotheses; `posterior_at_zero` uses the shifted $t$ PDF at $0$ for `two-sided` and anchors to `prior_at_zero / bf10` for `greater`/`less` when `bf10` is finite and positive).
- **Sequential Trajectory (`compute_paired_sequential_curve`):** Calls `jaspbayes_rs.sequential_one_sample(diff, mu0=0.0, ...)` (Eq. `(1.6)`) on $d_i = x_i - y_i$: evaluates every integer $k \in \lbrace 2, \dots, n\rbrace$ for $n \le 500$, or `np.unique(np.linspace(2, n, 250, dtype=int64))` for $n > 500$, emitting $\mathrm{BF}_{10} = 1$ ($\ln\mathrm{BF}_{10} = 0$) on zero-SE prefixes.

---

## 5. Known Differences vs. `jaspTTests` R & `BayesFactor 0.9.12-4.8`

| Area | `jaspTTests` R + `BayesFactor 0.9.12-4.8` | `jasp-ttests` + `jaspBayesCore` |
|---|---|---|
| **Student JZS & One-Sided Robustness** | Uses `BayesFactor::ttest.tstat` (10,000-draw Monte Carlo fallback for one-sided robustness; complement-subtraction cancellation on extreme opposing tails). | Deterministic log-space quadrature for every BF, posterior summary, and robustness grid point (Eq. `(1.2)`–`(1.3)`), with zero MC jitter and exact opposing tails. |
| **Informed Normal `error %`** | Reported as blank (`NA`) because the closed form has no `stats::integrate` error bound. | Reports `error % = 1e-10` (`rel_error = 1e-12`, Eq. `(2.3)`). |
| **Wilcoxon Signed-Rank Gibbs & Zeros** | Estimates $p(0 \mid d)$ and directional masses via `logspline` KDE over MCMC draws. | Applies explicit burn-in $\max(\lfloor S/4 \rfloor, 200)$, draws exact symmetric truncated-normal latents $\mathcal{TN}(\delta, 1; -b_0, +b_0)$ for exact zero differences $d_i = 0$ (Eq. `(4.1)`), and uses log-space Rao–Blackwellized Savage–Dickey estimation (Eq. `(4.3)`–`(4.4)`). |
| **Wilcoxon Posterior Plot** | Non-parametric `logspline` KDE over MCMC draws. | Smooth shifted $t_{n-1}$ reconstruction matched to MCMC median and 95% CrI (with one-sided `posterior_at_zero` anchored to `prior_at_zero / bf10`). |
| **Sequential Analysis Trajectory** | Evaluates every prefix from $n = 1$ (padding $n = 1$ as $\mathrm{BF} = 1$). | Uses $O(N)$ centered prefix sums + Rayon (`sequential_one_sample`), starts at $k = 2$, emits $\mathrm{BF} = 1$ on zero-SE prefixes, strides to $\le 250$ checkpoints for $n > 500$, and restricts the plot to `student` + `default` prior. |
| **Descriptives CrI & Default Seeding** | Fixed 95% CrI in Descriptives table; unseeded RNG when `setSeed = False`. | Descriptives table CrI width tracks `descriptivesPlotCiLevel` (default 95%); passes deterministic `seed = 1` frozen via `@jasp.step(cache="always")` when `setSeed = False`. |
