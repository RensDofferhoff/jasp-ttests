"""Bayesian One-Sample T-Test powered by pure-Rust `jaspbayes_rs` + `jasp-graphs`."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

import jasp
import jasp_graphs as jg

from ._common import (
    Alternative,
    BayesTTestResult,
    NaAction,
    PriorType,
    build_bayesian_group_bar_chart,
    build_bayesian_group_descriptives_chart,
    build_sequential_robustness_chart,
    build_wilcoxon_posterior_curve,
    coerce_bayesian_prior_fields,
    coerce_str_list,
    compute_posterior_curve_generic,
    compute_robustness_curve_generic,
    import_jaspbayes,
    load_raincloud_indexed_frame,
    posterior_summary_group_mean,
)
from .one_sample import (
    OneSampleSummary,
    extract_one_sample_array,
    extract_one_sample_summary,
)

BayesOneSampleTestType = Literal["student", "wilcoxon"]


class BayesianTTestOneSampleOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    dependent: list[str] = Field(default_factory=list)
    test_value: float = Field(default=0.0, alias="testValue")
    standardized_effect_size: bool = Field(default=True, alias="standardizedEffectSize")
    test_type: BayesOneSampleTestType = Field(default="student", alias="test")
    alternative: Alternative = "two-sided"
    bf_type: jg.BFType = Field(default="BF10", alias="bayesFactorType")
    prior_type: PriorType = "default"
    prior_scale: float = Field(default=0.7071067811865476, gt=0.0)
    prior_location: float = 0.0
    prior_df: float = Field(default=1.0, gt=0.0)
    wilcoxon_samples: int = Field(default=1000, ge=100, le=50000, alias="wilcoxonSamples")
    wilcoxon_chains: int = Field(default=5, ge=1, le=16)
    seed: int = 1
    set_seed: bool = Field(default=False, alias="setSeed")
    prior_and_posterior_plot: bool = Field(default=False, alias="priorAndPosteriorPlot")
    prior_and_posterior_plot_additional_info: bool = Field(
        default=True, alias="priorAndPosteriorPlotAdditionalInfo"
    )
    prior_and_posterior_plot_ci_level: float = Field(
        default=0.95, gt=0.0, lt=1.0, alias="priorAndPosteriorPlotCiLevel"
    )
    bf_robustness_plot: bool = Field(default=False, alias="bfRobustnessPlot")
    bf_robustness_plot_additional_info: bool = Field(
        default=True, alias="bfRobustnessPlotAdditionalInfo"
    )
    bf_sequential_plot: bool = Field(default=False, alias="bfSequentialPlot")
    bf_sequential_plot_robustness: bool = Field(
        default=False, alias="bfSequentialPlotRobustness"
    )
    descriptives: bool = False
    descriptives_plot: bool = Field(default=False, alias="descriptivesPlot")
    descriptives_plot_ci_level: float = Field(
        default=0.95, gt=0.0, lt=1.0, alias="descriptivesPlotCiLevel"
    )
    bar_plot: bool = Field(default=False, alias="barPlot")
    bar_plot_error_type: Literal["ci", "se"] = Field(default="ci", alias="barPlotErrorType")
    bar_plot_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="barPlotCiLevel")
    bar_plot_y_axis_fixed_to_zero: bool = Field(
        default=True, alias="barPlotYAxisFixedToZero"
    )
    raincloud_plot: bool = Field(default=False, alias="raincloudPlot")
    raincloud_horizontal: bool = Field(default=False, alias="raincloudPlotHorizontal")
    na_action: NaAction = Field(default="perDependent", alias="naAction")

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml_options(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = coerce_bayesian_prior_fields(data)
        if "dependent" in out:
            out["dependent"] = coerce_str_list(out["dependent"])
        return out


def _one_sample_t_stat(summary: OneSampleSummary, test_value: float) -> float:
    diff = summary.mean - test_value
    if summary.se == 0.0:
        if diff == 0.0:
            return 0.0
        return float("inf") if diff > 0.0 else float("-inf")
    return diff / summary.se


@jasp.step
def compute_bayesian_one_sample_student(
    summary: OneSampleSummary,
    test_value: float,
    prior_type: PriorType,
    prior_location: float,
    prior_scale: float,
    prior_df: float,
    alternative: Alternative,
) -> BayesTTestResult:
    jb = import_jaspbayes()
    t_stat = _one_sample_t_stat(summary, test_value)
    if prior_type == "default":
        res = jb.ttest_bf_from_stat(
            t_stat,
            summary.n,
            None,
            rscale=prior_scale,
            alternative=alternative,
        )
    else:
        res = jb.informed_ttest_bf(
            t_stat,
            summary.n,
            None,
            prior_type=prior_type,
            location=prior_location,
            scale=prior_scale,
            df=prior_df,
            alternative=alternative,
        )
    rel_err = res.get("rel_error")
    return BayesTTestResult(
        label=summary.var,
        bf10=float(res["bf10"]),
        bf01=float(res["bf01"]),
        log_bf10=float(res["log_bf10"]),
        error_pct=float(rel_err) * 100.0 if rel_err is not None else None,
        stat=float(res.get("t_stat", t_stat)),
        n1=summary.n,
        n2=None,
    )


def _compute_bayesian_one_sample_wilcoxon_impl(
    sub: jasp.DatasetView,
    summary: OneSampleSummary,
    test_value: float,
    prior_scale: float,
    alternative: Alternative,
    n_samples: int,
    n_chains: int,
    seed: int,
    listwise_vars: list[str] | None = None,
) -> BayesTTestResult:
    """Seeded Gibbs sampler for Bayesian One-Sample Wilcoxon signed-rank test."""
    max_wilcoxon_n = 50_000
    if summary.n > max_wilcoxon_n:
        raise ValueError(
            f"Bayesian Wilcoxon sampling is limited to {max_wilcoxon_n:,} observations "
            f"(got {summary.n:,} for '{summary.var}')."
        )
    _, x = extract_one_sample_array(sub, summary.var, listwise_vars=listwise_vars)
    shifted = x - test_value
    jb = import_jaspbayes()
    res = jb.wilcoxon_bf(
        shifted.tolist(),
        None,
        paired=False,
        rscale=prior_scale,
        alternative=alternative,
        n_samples=n_samples,
        n_chains=n_chains,
        seed=seed,
    )
    return BayesTTestResult(
        label=summary.var,
        bf10=float(res["bf10"]),
        bf01=float(res["bf01"]),
        log_bf10=float(res["log_bf10"]),
        error_pct=None,
        stat=float(res["w_stat"]),
        r_hat=float(res["r_hat"]),
        n1=summary.n,
        n2=None,
        median=float(res["median"]),
        ci_lower=float(res["ci_lower"]),
        ci_upper=float(res["ci_upper"]),
    )


@jasp.step(cache="always")
def compute_bayesian_one_sample_wilcoxon(
    sub: jasp.DatasetView,
    summary: OneSampleSummary,
    test_value: float,
    prior_scale: float,
    alternative: Alternative,
    n_samples: int,
    n_chains: int,
    seed: int,
    listwise_vars: list[str] | None = None,
) -> BayesTTestResult:
    """Seeded Gibbs sampler for Bayesian One-Sample Wilcoxon signed-rank test."""
    return _compute_bayesian_one_sample_wilcoxon_impl(
        sub,
        summary,
        test_value,
        prior_scale,
        alternative,
        n_samples,
        n_chains,
        seed,
        listwise_vars,
    )


@jasp.step
def compute_one_sample_sequential_curve(
    sub: jasp.DatasetView,
    var: str,
    test_value: float,
    prior_scale: float,
    alternative: Alternative,
    listwise_vars: list[str] | None = None,
) -> pl.DataFrame:
    """Compute cumulative BF10 for one-sample t-test using pure-Rust `jaspbayes_rs.sequential_one_sample`."""
    jb = import_jaspbayes()
    _, x = extract_one_sample_array(sub, var, listwise_vars=listwise_vars)
    n_total = len(x)
    if n_total < 2:
        return pl.DataFrame(schema={"n": pl.Int64, "bf10": pl.Float64, "log_bf10": pl.Float64})

    if n_total <= 500:
        res = jb.sequential_one_sample(
            x.tolist(), mu0=test_value, rscale=prior_scale, alternative=alternative
        )
        return pl.DataFrame(
            {
                "n": [int(v) for v in res["n"]],
                "bf10": [float(v) for v in res["bf10"]],
                "log_bf10": [float(v) for v in res["log_bf10"]],
            }
        )

    checkpoints = np.unique(np.linspace(2, n_total, 250, dtype=np.int64))
    diff = x - test_value
    shift = float(np.mean(diff))
    centered = diff - shift
    csum = np.cumsum(centered)
    csq = np.cumsum(centered * centered)
    n_vals: list[int] = []
    bf_vals: list[float] = []
    log_bf_vals: list[float] = []
    for k in checkpoints.tolist():
        s = float(csum[k - 1])
        ss = max(float(csq[k - 1]) - (s * s) / k, 0.0)
        sd = math.sqrt(ss / (k - 1))
        se = sd / math.sqrt(k)
        mean_k = shift + s / k
        t_k = mean_k / se if se > 0.0 else 0.0
        out = jb.ttest_bf_from_stat(t_k, k, None, rscale=prior_scale, alternative=alternative)
        n_vals.append(int(k))
        bf_vals.append(float(out["bf10"]))
        log_bf_vals.append(float(out["log_bf10"]))
    return pl.DataFrame({"n": n_vals, "bf10": bf_vals, "log_bf10": log_bf_vals})


@jasp.analysis("TTestBayesianOneSample")
def ttest_bayesian_one_sample(
    data: jasp.Dataset, opts: BayesianTTestOneSampleOptions
) -> jasp.Report:
    """Bayesian One-Sample T-Test using pure-Rust `jaspbayes_rs` + `jasp-graphs`."""
    report = jasp.Report()

    bf_label = jg.bf_symbol(opts.bf_type, opts.alternative)
    if opts.test_type == "wilcoxon":
        cols = [
            jasp.TableColumn(key="var", label="", type="string"),
            jasp.TableColumn(key="bf", label=bf_label, type="number"),
            jasp.TableColumn(key="W", label="W", type="number", symbol="W"),
            jasp.TableColumn(key="r_hat", label="Rhat", type="number"),
        ]
    else:
        cols = [
            jasp.TableColumn(key="var", label="", type="string"),
            jasp.TableColumn(key="bf", label=bf_label, type="number"),
            jasp.TableColumn(key="error_pct", label="error %", type="number"),
        ]

    if not opts.dependent:
        report.table(
            "bayesian_ttest_main",
            "Bayesian One Sample T-Test",
            columns=cols,
            rows=[],
        )
        report.callout(
            "setup_hint",
            "Select at least one dependent variable to run the analysis.",
            level="info",
            title="Waiting for variables",
        )
        return report

    supports_default_plots = opts.test_type == "student" and opts.prior_type == "default"

    use_listwise = opts.na_action == "listwise" and len(opts.dependent) > 1
    listwise_vars = sorted(set(opts.dependent)) if use_listwise else None
    full_sub = data.select(opts.dependent) if use_listwise else None

    main_title = (
        "Bayesian Wilcoxon Signed-Rank Test"
        if opts.test_type == "wilcoxon"
        else "Bayesian One Sample T-Test"
    )
    report.pending("bayesian_ttest_main", main_title, node_type="table")
    if opts.descriptives:
        report.pending("descriptives", "Descriptives", node_type="table")

    rows: list[dict[str, Any]] = []
    footnotes: list[jasp.Footnote] = []
    desc_rows: list[dict[str, Any]] = []
    computed: list[tuple[jasp.DatasetView, OneSampleSummary, BayesTTestResult]] = []

    def _nan_os_row(disp_v: str) -> dict[str, Any]:
        if opts.test_type == "wilcoxon":
            return {"var": disp_v, "bf": float("nan"), "W": float("nan"), "r_hat": float("nan")}
        return {"var": disp_v, "bf": float("nan"), "error_pct": None}

    ci_lvl = opts.descriptives_plot_ci_level
    ci_pct = int(round(ci_lvl * 100))

    for var in opts.dependent:
        disp_var = data.display_name(var)
        var_sub = full_sub if full_sub is not None else data.select([var])

        raw_v = var_sub.to_polars()
        if listwise_vars:
            df_nn = raw_v.select(listwise_vars).drop_nulls()
            has_inf = any(
                df_nn.filter(pl.col(c).cast(pl.Float64).is_infinite()).height > 0
                for c in listwise_vars
            )
        else:
            has_inf = raw_v.get_column(var).drop_nulls().cast(pl.Float64).is_infinite().any()

        if has_inf:
            ridx = len(rows)
            rows.append(_nan_os_row(disp_var))
            footnotes.append(
                jasp.Footnote(
                    id=f"fn_inf_{var}",
                    text=f"Infinity found in '{disp_var}'.",
                    target=jasp.FootnoteTarget(row=ridx, col="bf"),
                )
            )
            continue

        try:
            summary = extract_one_sample_summary(var_sub, var, listwise_vars)
        except ValueError:
            ridx = len(rows)
            rows.append(_nan_os_row(disp_var))
            footnotes.append(
                jasp.Footnote(
                    id=f"fn_n_{var}",
                    text=f"Number of observations is < 2 in '{disp_var}'.",
                    target=jasp.FootnoteTarget(row=ridx, col="bf"),
                )
            )
            if opts.descriptives:
                vals = var_sub.to_polars().get_column(var).drop_nulls().cast(pl.Float64).to_numpy()
                vals = vals[np.isfinite(vals)]
                n_v = len(vals)
                ps = posterior_summary_group_mean(vals, ci_lvl)
                desc_rows.append(
                    {
                        "var": disp_var,
                        "n": n_v,
                        "mean": float(np.mean(vals)) if n_v >= 1 else float("nan"),
                        "sd": float("nan"),
                        "se": float("nan"),
                        "cv": float("nan"),
                        "ci_lo": ps["ci_lower"],
                        "ci_hi": ps["ci_upper"],
                    }
                )
            continue

        if summary.sd == 0.0:
            ridx = len(rows)
            rows.append(_nan_os_row(disp_var))
            footnotes.append(
                jasp.Footnote(
                    id=f"fn_var_{var}",
                    text=f"The variance in '{disp_var}' is equal to 0.",
                    target=jasp.FootnoteTarget(row=ridx, col="bf"),
                )
            )
            if opts.descriptives:
                _, x_vals = extract_one_sample_array(var_sub, var, listwise_vars=listwise_vars)
                ps = posterior_summary_group_mean(x_vals, ci_lvl)
                desc_rows.append(
                    {
                        "var": disp_var,
                        "n": summary.n,
                        "mean": summary.mean,
                        "sd": summary.sd,
                        "se": summary.se,
                        "cv": 0.0 if summary.mean != 0.0 else float("nan"),
                        "ci_lo": ps["ci_lower"],
                        "ci_hi": ps["ci_upper"],
                    }
                )
            continue

        try:
            if opts.test_type == "wilcoxon":
                res = compute_bayesian_one_sample_wilcoxon(
                    var_sub,
                    summary,
                    opts.test_value,
                    opts.prior_scale,
                    opts.alternative,
                    opts.wilcoxon_samples,
                    opts.wilcoxon_chains,
                    (opts.seed if opts.set_seed else 1),
                    listwise_vars,
                )
                rows.append(
                    {
                        "var": disp_var,
                        "bf": jg.bf_display_value(res.bf10, opts.bf_type, log_bf10=res.log_bf10),
                        "W": res.stat,
                        "r_hat": res.r_hat,
                    }
                )
            else:
                res = compute_bayesian_one_sample_student(
                    summary,
                    opts.test_value,
                    opts.prior_type,
                    opts.prior_location,
                    opts.prior_scale,
                    opts.prior_df,
                    opts.alternative,
                )
                rows.append(
                    {
                        "var": disp_var,
                        "bf": jg.bf_display_value(res.bf10, opts.bf_type, log_bf10=res.log_bf10),
                        "error_pct": res.error_pct,
                    }
                )
        except ValueError as exc:
            ridx = len(rows)
            rows.append(_nan_os_row(disp_var))
            footnotes.append(
                jasp.Footnote(
                    id=f"fn_err_{var}",
                    text=str(exc),
                    target=jasp.FootnoteTarget(row=ridx, col="bf"),
                )
            )
            continue

        computed.append((var_sub, summary, res))

        if opts.descriptives:
            _, x_vals = extract_one_sample_array(var_sub, var, listwise_vars=listwise_vars)
            ps = posterior_summary_group_mean(x_vals, ci_lvl)
            desc_rows.append(
                {
                    "var": disp_var,
                    "n": summary.n,
                    "mean": summary.mean,
                    "sd": summary.sd,
                    "se": summary.se,
                    "cv": (summary.sd / summary.mean) if summary.mean != 0.0 else float("nan"),
                    "ci_lo": ps["ci_lower"],
                    "ci_hi": ps["ci_upper"],
                }
            )

    if opts.test_type == "wilcoxon":
        footnotes.append(
            jasp.Footnote(
                id="fn_wx",
                text=f"Result based on data augmentation algorithm with 5 chains of {opts.wilcoxon_samples} iterations.",
            )
        )
    if opts.alternative == "greater":
        footnotes.append(
            jasp.Footnote(
                id="fn_alt",
                text=f"For all tests, the alternative hypothesis specifies that the population mean is greater than {opts.test_value:g}.",
            )
        )
    elif opts.alternative == "less":
        footnotes.append(
            jasp.Footnote(
                id="fn_alt",
                text=f"For all tests, the alternative hypothesis specifies that the population mean is less than {opts.test_value:g}.",
            )
        )
    elif opts.test_value != 0.0:
        footnotes.append(
            jasp.Footnote(
                id="fn_tv",
                text=f"For all tests, the alternative hypothesis specifies that the population mean differs from {opts.test_value:g}.",
            )
        )

    report.table(
        "bayesian_ttest_main",
        main_title,
        columns=cols,
        rows=rows,
        footnotes=footnotes,
    )

    if opts.descriptives:
        cri_title = f"{ci_pct}% Credible Interval"
        report.table(
            "descriptives",
            "Descriptives",
            columns=[
                jasp.TableColumn(key="var", label="", type="string"),
                jasp.TableColumn(key="n", label="N", type="int"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="sd", label="SD", type="number"),
                jasp.TableColumn(key="se", label="SE", type="number"),
                jasp.TableColumn(key="cv", label="Coefficient of variation", type="number"),
                jasp.TableColumn(key="ci_lo", label="Lower", type="number", overtitle=cri_title),
                jasp.TableColumn(key="ci_hi", label="Upper", type="number", overtitle=cri_title),
            ],
            rows=desc_rows,
        )

    if opts.prior_and_posterior_plot:
        for _, s, res in computed:
            disp_var = data.display_name(s.var)
            if opts.test_type == "wilcoxon":
                if res.median is None or res.ci_lower is None or res.ci_upper is None:
                    continue
                post = build_wilcoxon_posterior_curve(
                    median_raw=res.median,
                    ci_lower_95=res.ci_lower,
                    ci_upper_95=res.ci_upper,
                    bf10=res.bf10,
                    n1=s.n,
                    n2=None,
                    rscale=opts.prior_scale,
                    alternative=opts.alternative,
                    ci_level=opts.prior_and_posterior_plot_ci_level,
                )
            else:
                post = compute_posterior_curve_generic(
                    res.stat,
                    s.n,
                    None,
                    opts.prior_type,
                    opts.prior_location,
                    opts.prior_scale,
                    opts.prior_df,
                    opts.alternative,
                    opts.prior_and_posterior_plot_ci_level,
                )
            chart = jg.prior_and_posterior(
                post.x,
                post.prior_density,
                post.posterior_density,
                bf10=res.bf10,
                log_bf10=res.log_bf10,
                median=post.median,
                ci_lower=post.ci_lower,
                ci_upper=post.ci_upper,
                ci_level=opts.prior_and_posterior_plot_ci_level,
                prior_at_zero=post.prior_at_zero,
                posterior_at_zero=post.posterior_at_zero,
                hypothesis=opts.alternative,
                bf_type=opts.bf_type,
                show_pizza=opts.prior_and_posterior_plot_additional_info,
                show_cri=opts.prior_and_posterior_plot_additional_info,
                width=480,
                height=300,
            )
            report.plot(
                f"plots/prior_posterior/{s.var}",
                f"Prior and Posterior — {disp_var}",
                chart,
                width=480,
                height=380,
            )

    if supports_default_plots and opts.bf_robustness_plot:
        for _, s, res in computed:
            disp_var = data.display_name(s.var)
            curve = compute_robustness_curve_generic(
                res.stat, s.n, None, opts.alternative, opts.prior_scale
            )
            chart = jg.bf_robustness(
                curve["rscale"].to_numpy(),
                curve["bf10"].to_numpy(),
                log_bf10=curve["log_bf10"].to_numpy(),
                user_rscale=opts.prior_scale,
                user_bf10=res.bf10,
                user_log_bf10=res.log_bf10,
                hypothesis=opts.alternative,
                bf_type=opts.bf_type,
                show_max_bf=opts.bf_robustness_plot_additional_info,
                show_pizza=opts.bf_robustness_plot_additional_info,
                width=480,
                height=320,
            )
            report.plot(
                f"plots/robustness/{s.var}",
                f"Bayes Factor Robustness Check — {disp_var}",
                chart,
                width=480,
                height=400,
            )

    if supports_default_plots and opts.bf_sequential_plot:
        for var_sub, s, _ in computed:
            disp_var = data.display_name(s.var)
            seq = compute_one_sample_sequential_curve(
                var_sub, s.var, opts.test_value, opts.prior_scale, opts.alternative, listwise_vars
            )
            if seq.height == 0:
                continue
            if opts.bf_sequential_plot_robustness:
                seq_wide = compute_one_sample_sequential_curve(
                    var_sub, s.var, opts.test_value, 1.0, opts.alternative, listwise_vars
                )
                seq_ultra = compute_one_sample_sequential_curve(
                    var_sub, s.var, opts.test_value, math.sqrt(2.0), opts.alternative, listwise_vars
                )
                rob_curves: dict[str, dict[str, Any]] = {
                    "Wide (r = 1)": {
                        "n": seq_wide["n"].to_list(),
                        "bf10": seq_wide["bf10"].to_list(),
                        "log_bf10": seq_wide["log_bf10"].to_list(),
                    },
                    "Ultrawide (r = √2)": {
                        "n": seq_ultra["n"].to_list(),
                        "bf10": seq_ultra["bf10"].to_list(),
                        "log_bf10": seq_ultra["log_bf10"].to_list(),
                    },
                }
                chart = jg.bf_sequential(
                    seq["n"].to_numpy(),
                    seq["bf10"].to_numpy(),
                    log_bf10=seq["log_bf10"].to_numpy() if "log_bf10" in seq.columns else None,
                    hypothesis=opts.alternative,
                    bf_type=opts.bf_type,
                    robustness_curves=rob_curves,
                    width=480,
                    height=320,
                )
            else:
                chart = jg.bf_sequential(
                    seq["n"].to_numpy(),
                    seq["bf10"].to_numpy(),
                    log_bf10=seq["log_bf10"].to_numpy() if "log_bf10" in seq.columns else None,
                    hypothesis=opts.alternative,
                    bf_type=opts.bf_type,
                    width=480,
                    height=320,
                )
            report.plot(
                f"plots/sequential/{s.var}",
                f"Sequential Analysis — {disp_var}",
                chart,
                width=480,
                height=400,
            )

    if opts.descriptives_plot:
        for var_sub, s, _ in computed:
            disp_var = data.display_name(s.var)
            _, x_vals = extract_one_sample_array(var_sub, s.var, listwise_vars=listwise_vars)
            ps = posterior_summary_group_mean(x_vals, opts.descriptives_plot_ci_level)
            chart, caption = build_bayesian_group_descriptives_chart(
                [disp_var],
                [ps],
                group_label="",
                value_label=disp_var,
                ci_level=opts.descriptives_plot_ci_level,
                test_value=opts.test_value,
                connect_groups=False,
                width=420,
                height=300,
            )
            report.plot(
                f"plots/descriptives/{s.var}",
                f"Descriptives Plot — {disp_var}",
                chart,
                caption=caption,
                width=420,
                height=300,
            )

    if opts.bar_plot:
        for var_sub, s, _ in computed:
            disp_var = data.display_name(s.var)
            _, x_vals = extract_one_sample_array(var_sub, s.var, listwise_vars=listwise_vars)
            ps = posterior_summary_group_mean(x_vals, opts.bar_plot_ci_level)
            chart, caption = build_bayesian_group_bar_chart(
                [disp_var],
                [ps],
                group_label="",
                value_label=disp_var,
                error_type=opts.bar_plot_error_type,
                ci_level=opts.bar_plot_ci_level,
                fix_zero=opts.bar_plot_y_axis_fixed_to_zero,
                test_value=opts.test_value,
                width=420,
                height=300,
            )
            report.plot(
                f"plots/bar/{s.var}",
                f"Bar Plot — {disp_var}",
                chart,
                caption=caption,
                width=420,
                height=300,
            )

    if opts.raincloud_plot:
        sub = full_sub if full_sub is not None else data.select(opts.dependent)
        lw_cols = list(opts.dependent) if use_listwise else None
        raw_rc: pl.DataFrame | None = None
        for _, s, _ in computed:
            disp_var = data.display_name(s.var)
            with report.optional(f"plots/raincloud/{s.var}", title=f"Raincloud Plot — {disp_var}"):
                if raw_rc is None:
                    raw_rc = load_raincloud_indexed_frame(sub, lw_cols)
                pts_df = (
                    raw_rc.select(["_row_id", s.var])
                    .drop_nulls()
                    .filter(pl.col(s.var).cast(pl.Float64).is_finite())
                )
                vals = pts_df.get_column(s.var).cast(pl.Float64).to_numpy()
                rids = pts_df.get_column("_row_id").to_list()
                report.plot(
                    f"plots/raincloud/{s.var}",
                    f"Raincloud Plot — {disp_var}",
                    jg.raincloud(
                        [disp_var] * len(vals),
                        vals,
                        row_ids=rids,
                        group_label="",
                        value_label=disp_var,
                        horizontal=opts.raincloud_horizontal,
                        width=480,
                        height=320,
                    ),
                    width=480,
                    height=320,
                )

    return report
