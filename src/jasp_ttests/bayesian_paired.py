"""Bayesian Paired Samples T-Test powered by pure-Rust `jaspbayes_rs` + `jasp-graphs`."""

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
    coerce_pairs,
    compute_posterior_curve_generic,
    compute_robustness_curve_generic,
    import_jaspbayes,
    load_raincloud_indexed_frame,
    posterior_summary_group_mean,
)
from .paired import (
    PairSummary,
    _unique_pair_cols,
    extract_pair_arrays,
    extract_pair_summary,
)

BayesPairedTestType = Literal["student", "wilcoxon"]


class BayesianTTestPairedOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    pairs: list[tuple[str, str]] = Field(default_factory=list)
    test_type: BayesPairedTestType = Field(default="student", alias="test")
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
    difference_raincloud_plot: bool = Field(default=False, alias="differenceRaincloudPlot")
    difference_raincloud_horizontal: bool = Field(
        default=False, alias="differenceRaincloudPlotHorizontal"
    )
    na_action: NaAction = Field(default="perDependent", alias="naAction")

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml_options(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = coerce_bayesian_prior_fields(data)
        if "pairs" in out:
            out["pairs"] = coerce_pairs(out["pairs"])
        return out


def _paired_t_stat(summary: PairSummary) -> float:
    if summary.se_diff == 0.0:
        if summary.mean_diff == 0.0:
            return 0.0
        return float("inf") if summary.mean_diff > 0.0 else float("-inf")
    return summary.mean_diff / summary.se_diff


@jasp.step
def compute_bayesian_paired_student(
    summary: PairSummary,
    prior_type: PriorType,
    prior_location: float,
    prior_scale: float,
    prior_df: float,
    alternative: Alternative,
) -> BayesTTestResult:
    jb = import_jaspbayes()
    t_stat = _paired_t_stat(summary)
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
        label=f"{summary.v1} - {summary.v2}",
        bf10=float(res["bf10"]),
        bf01=float(res["bf01"]),
        log_bf10=float(res["log_bf10"]),
        error_pct=float(rel_err) * 100.0 if rel_err is not None else None,
        stat=float(res.get("t_stat", t_stat)),
        n1=summary.n,
        n2=None,
    )


def _compute_bayesian_paired_wilcoxon_impl(
    sub: jasp.DatasetView,
    summary: PairSummary,
    prior_scale: float,
    alternative: Alternative,
    n_samples: int,
    n_chains: int,
    seed: int,
    listwise_vars: list[str] | None = None,
) -> BayesTTestResult:
    """Seeded Gibbs sampler for Bayesian Wilcoxon signed-rank paired test."""
    max_wilcoxon_n = 50_000
    if summary.n > max_wilcoxon_n:
        raise ValueError(
            f"Bayesian Wilcoxon sampling is limited to {max_wilcoxon_n:,} pairs "
            f"(got {summary.n:,} for '{summary.v1}' - '{summary.v2}')."
        )
    _, x, y, _ = extract_pair_arrays(sub, summary.v1, summary.v2, listwise_vars=listwise_vars)
    jb = import_jaspbayes()
    res = jb.wilcoxon_bf(
        x.tolist(),
        y.tolist(),
        paired=True,
        rscale=prior_scale,
        alternative=alternative,
        n_samples=n_samples,
        n_chains=n_chains,
        seed=seed,
    )
    return BayesTTestResult(
        label=f"{summary.v1} - {summary.v2}",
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
def compute_bayesian_paired_wilcoxon(
    sub: jasp.DatasetView,
    summary: PairSummary,
    prior_scale: float,
    alternative: Alternative,
    n_samples: int,
    n_chains: int,
    seed: int,
    listwise_vars: list[str] | None = None,
) -> BayesTTestResult:
    """Seeded Gibbs sampler for Bayesian Wilcoxon signed-rank paired test."""
    return _compute_bayesian_paired_wilcoxon_impl(
        sub, summary, prior_scale, alternative, n_samples, n_chains, seed, listwise_vars
    )


@jasp.step
def compute_paired_sequential_curve(
    sub: jasp.DatasetView,
    v1: str,
    v2: str,
    prior_scale: float,
    alternative: Alternative,
    listwise_vars: list[str] | None = None,
) -> pl.DataFrame:
    """Compute cumulative BF10 on paired differences using pure-Rust `jaspbayes_rs.sequential_one_sample`."""
    jb = import_jaspbayes()
    _, _, _, diff = extract_pair_arrays(sub, v1, v2, listwise_vars=listwise_vars)
    n_total = len(diff)
    if n_total < 2:
        return pl.DataFrame(schema={"n": pl.Int64, "bf10": pl.Float64, "log_bf10": pl.Float64})

    if n_total <= 500:
        res = jb.sequential_one_sample(
            diff.tolist(), mu0=0.0, rscale=prior_scale, alternative=alternative
        )
        return pl.DataFrame(
            {
                "n": [int(v) for v in res["n"]],
                "bf10": [float(v) for v in res["bf10"]],
                "log_bf10": [float(v) for v in res["log_bf10"]],
            }
        )

    # Strided cumulative checkpoints for very large N
    checkpoints = np.unique(np.linspace(2, n_total, 250, dtype=np.int64))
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


@jasp.analysis("TTestBayesianPairedSamples")
def ttest_bayesian_paired(
    data: jasp.Dataset, opts: BayesianTTestPairedOptions
) -> jasp.Report:
    """Bayesian Paired Samples T-Test using pure-Rust `jaspbayes_rs` + `jasp-graphs`."""
    report = jasp.Report()

    bf_label = jg.bf_symbol(opts.bf_type, opts.alternative)
    if opts.test_type == "wilcoxon":
        cols = [
            jasp.TableColumn(key="v1", label="Measure 1", type="string"),
            jasp.TableColumn(key="v2", label="Measure 2", type="string"),
            jasp.TableColumn(key="bf", label=bf_label, type="number"),
            jasp.TableColumn(key="W", label="W", type="number", symbol="W"),
            jasp.TableColumn(key="r_hat", label="Rhat", type="number"),
        ]
    else:
        cols = [
            jasp.TableColumn(key="v1", label="Measure 1", type="string"),
            jasp.TableColumn(key="v2", label="Measure 2", type="string"),
            jasp.TableColumn(key="bf", label=bf_label, type="number"),
            jasp.TableColumn(key="error_pct", label="error %", type="number"),
        ]

    if not opts.pairs:
        report.table(
            "bayesian_ttest_main",
            "Bayesian Paired Samples T-Test",
            columns=cols,
            rows=[],
        )
        report.callout(
            "setup_hint",
            "Select at least one variable pair to run the analysis.",
            level="info",
            title="Waiting for variables",
        )
        return report

    supports_default_plots = opts.test_type == "student" and opts.prior_type == "default"

    all_cols = _unique_pair_cols(opts.pairs)
    use_listwise = opts.na_action == "listwise" and len(opts.pairs) > 1
    listwise_vars = sorted(set(all_cols)) if use_listwise else None
    full_sub = data.select(all_cols) if use_listwise else None

    main_title = (
        "Bayesian Wilcoxon Signed-Rank Test"
        if opts.test_type == "wilcoxon"
        else "Bayesian Paired Samples T-Test"
    )
    report.pending("bayesian_ttest_main", main_title, node_type="table")
    if opts.descriptives:
        report.pending("descriptives", "Descriptives", node_type="table")

    rows: list[dict[str, Any]] = []
    footnotes: list[jasp.Footnote] = []
    desc_rows: list[dict[str, Any]] = []
    computed: list[tuple[jasp.DatasetView, PairSummary, BayesTTestResult]] = []

    def _nan_pair_row(d1: str, d2: str) -> dict[str, Any]:
        if opts.test_type == "wilcoxon":
            return {"v1": d1, "v2": d2, "bf": float("nan"), "W": float("nan"), "r_hat": float("nan")}
        return {"v1": d1, "v2": d2, "bf": float("nan"), "error_pct": None}

    ci_lvl = opts.descriptives_plot_ci_level
    ci_pct = int(round(ci_lvl * 100))

    for v1, v2 in opts.pairs:
        disp_v1 = data.display_name(v1)
        disp_v2 = data.display_name(v2)
        pair_sub = full_sub if full_sub is not None else data.select([v1, v2])

        raw_p = pair_sub.to_polars()
        has_inf = False
        if listwise_vars:
            df_nn = raw_p.select(listwise_vars).drop_nulls()
            has_inf = any(
                df_nn.filter(pl.col(c).cast(pl.Float64).is_infinite()).height > 0
                for c in listwise_vars
            )
        else:
            df_nn = raw_p.select([v1, v2]).drop_nulls()
            has_inf = (
                df_nn.filter(pl.col(v1).cast(pl.Float64).is_infinite()).height > 0
                or df_nn.filter(pl.col(v2).cast(pl.Float64).is_infinite()).height > 0
            )

        if has_inf:
            ridx = len(rows)
            rows.append(_nan_pair_row(disp_v1, disp_v2))
            footnotes.append(
                jasp.Footnote(
                    id=f"fn_inf_{v1}_{v2}",
                    text=f"Infinity found in '{disp_v1} - {disp_v2}'.",
                    target=jasp.FootnoteTarget(row=ridx, col="bf"),
                )
            )
            continue

        if v1 == v2:
            ridx = len(rows)
            rows.append(_nan_pair_row(disp_v1, disp_v2))
            footnotes.append(
                jasp.Footnote(
                    id=f"fn_same_{v1}_{v2}",
                    text=f"Variables {disp_v1} and {disp_v2} are the same!",
                    target=jasp.FootnoteTarget(row=ridx, col="bf"),
                )
            )
            continue

        try:
            summary = extract_pair_summary(pair_sub, v1, v2, listwise_vars)
        except ValueError:
            ridx = len(rows)
            rows.append(_nan_pair_row(disp_v1, disp_v2))
            footnotes.append(
                jasp.Footnote(
                    id=f"fn_n_{v1}_{v2}",
                    text=f"No complete pairs are available for '{disp_v1} - {disp_v2}' (number of observations is < 2).",
                    target=jasp.FootnoteTarget(row=ridx, col="bf"),
                )
            )
            continue

        if summary.sd_diff == 0.0:
            ridx = len(rows)
            rows.append(_nan_pair_row(disp_v1, disp_v2))
            footnotes.append(
                jasp.Footnote(
                    id=f"fn_var_{v1}_{v2}",
                    text=f"The variance of the difference between '{disp_v1}' and '{disp_v2}' is equal to 0.",
                    target=jasp.FootnoteTarget(row=ridx, col="bf"),
                )
            )
            continue

        try:
            if opts.test_type == "wilcoxon":
                res = compute_bayesian_paired_wilcoxon(
                    pair_sub,
                    summary,
                    opts.prior_scale,
                    opts.alternative,
                    opts.wilcoxon_samples,
                    opts.wilcoxon_chains,
                    (opts.seed if opts.set_seed else 1),
                    listwise_vars,
                )
                rows.append(
                    {
                        "v1": disp_v1,
                        "v2": disp_v2,
                        "bf": jg.bf_display_value(res.bf10, opts.bf_type, log_bf10=res.log_bf10),
                        "W": res.stat,
                        "r_hat": res.r_hat,
                    }
                )
            else:
                res = compute_bayesian_paired_student(
                    summary,
                    opts.prior_type,
                    opts.prior_location,
                    opts.prior_scale,
                    opts.prior_df,
                    opts.alternative,
                )
                rows.append(
                    {
                        "v1": disp_v1,
                        "v2": disp_v2,
                        "bf": jg.bf_display_value(res.bf10, opts.bf_type, log_bf10=res.log_bf10),
                        "error_pct": res.error_pct,
                    }
                )
        except ValueError as exc:
            ridx = len(rows)
            rows.append(_nan_pair_row(disp_v1, disp_v2))
            footnotes.append(
                jasp.Footnote(
                    id=f"fn_err_{v1}_{v2}",
                    text=str(exc),
                    target=jasp.FootnoteTarget(row=ridx, col="bf"),
                )
            )
            continue

        computed.append((pair_sub, summary, res))

    if opts.descriptives:
        # PR #454: descriptives table reports ALL marginal finite observations per unique measure
        # (unless naAction == "listwise" across >1 pair), supporting n=1 and omitting zero-variance CIs.
        src_df = full_sub.to_polars() if full_sub is not None else data.select(all_cols).to_polars()
        if use_listwise:
            src_df = src_df.drop_nulls()
            for col in all_cols:
                src_df = src_df.filter(pl.col(col).cast(pl.Float64).is_finite())
        for m_name in all_cols:
            vals = src_df.get_column(m_name).drop_nulls().cast(pl.Float64).to_numpy()
            vals = vals[np.isfinite(vals)]
            n_m = len(vals)
            mean_m = float(np.mean(vals)) if n_m >= 1 else float("nan")
            sd_m = float(np.std(vals, ddof=1)) if n_m >= 2 else float("nan")
            se_m = (sd_m / math.sqrt(n_m)) if (n_m >= 2 and math.isfinite(sd_m)) else float("nan")
            cv_m = (sd_m / mean_m) if (n_m >= 2 and math.isfinite(sd_m) and mean_m != 0.0) else float("nan")
            ps = posterior_summary_group_mean(vals, ci_lvl)
            desc_rows.append(
                {
                    "var": data.display_name(m_name),
                    "n": n_m,
                    "mean": mean_m,
                    "sd": sd_m,
                    "se": se_m,
                    "cv": cv_m,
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
                text="For all tests, the alternative hypothesis specifies that Measure 1 is greater than Measure 2.",
            )
        )
    elif opts.alternative == "less":
        footnotes.append(
            jasp.Footnote(
                id="fn_alt",
                text="For all tests, the alternative hypothesis specifies that Measure 1 is less than Measure 2.",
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
            pid = f"{s.v1}_{s.v2}"
            d1, d2 = data.display_name(s.v1), data.display_name(s.v2)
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
                f"plots/prior_posterior/{pid}",
                f"Prior and Posterior — {d1} - {d2}",
                chart,
                width=480,
                height=380,
            )

    if supports_default_plots and opts.bf_robustness_plot:
        for _, s, res in computed:
            pid = f"{s.v1}_{s.v2}"
            d1, d2 = data.display_name(s.v1), data.display_name(s.v2)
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
                f"plots/robustness/{pid}",
                f"Bayes Factor Robustness Check — {d1} - {d2}",
                chart,
                width=480,
                height=400,
            )

    if supports_default_plots and opts.bf_sequential_plot:
        for pair_sub, s, _ in computed:
            pid = f"{s.v1}_{s.v2}"
            d1, d2 = data.display_name(s.v1), data.display_name(s.v2)
            seq = compute_paired_sequential_curve(
                pair_sub, s.v1, s.v2, opts.prior_scale, opts.alternative, listwise_vars
            )
            if seq.height == 0:
                continue
            if opts.bf_sequential_plot_robustness:
                seq_wide = compute_paired_sequential_curve(
                    pair_sub, s.v1, s.v2, 1.0, opts.alternative, listwise_vars
                )
                seq_ultra = compute_paired_sequential_curve(
                    pair_sub, s.v1, s.v2, math.sqrt(2.0), opts.alternative, listwise_vars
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
                f"plots/sequential/{pid}",
                f"Sequential Analysis — {d1} - {d2}",
                chart,
                width=480,
                height=400,
            )

    if opts.descriptives_plot:
        for pair_sub, s, _ in computed:
            pid = f"{s.v1}_{s.v2}"
            d1, d2 = data.display_name(s.v1), data.display_name(s.v2)
            _, x_vals, y_vals, _ = extract_pair_arrays(
                pair_sub, s.v1, s.v2, listwise_vars=listwise_vars
            )
            p1 = posterior_summary_group_mean(x_vals, opts.descriptives_plot_ci_level)
            p2 = posterior_summary_group_mean(y_vals, opts.descriptives_plot_ci_level)
            chart, caption = build_bayesian_group_descriptives_chart(
                [d1, d2],
                [p1, p2],
                group_label="Measure",
                value_label="Mean",
                ci_level=opts.descriptives_plot_ci_level,
                connect_groups=True,
                width=420,
                height=300,
            )
            report.plot(
                f"plots/descriptives/{pid}",
                f"Descriptives Plot — {d1} - {d2}",
                chart,
                caption=caption,
                width=420,
                height=300,
            )

    if opts.bar_plot:
        for pair_sub, s, _ in computed:
            pid = f"{s.v1}_{s.v2}"
            d1, d2 = data.display_name(s.v1), data.display_name(s.v2)
            _, x_vals, y_vals, _ = extract_pair_arrays(
                pair_sub, s.v1, s.v2, listwise_vars=listwise_vars
            )
            p1 = posterior_summary_group_mean(x_vals, opts.bar_plot_ci_level)
            p2 = posterior_summary_group_mean(y_vals, opts.bar_plot_ci_level)
            chart, caption = build_bayesian_group_bar_chart(
                [d1, d2],
                [p1, p2],
                group_label="Measure",
                value_label="Mean",
                error_type=opts.bar_plot_error_type,
                ci_level=opts.bar_plot_ci_level,
                fix_zero=opts.bar_plot_y_axis_fixed_to_zero,
                width=420,
                height=300,
            )
            report.plot(
                f"plots/bar/{pid}",
                f"Bar Plot — {d1} - {d2}",
                chart,
                caption=caption,
                width=420,
                height=300,
            )

    if opts.raincloud_plot or opts.difference_raincloud_plot:
        sub = full_sub if full_sub is not None else data.select(all_cols)
        lw_cols = list(all_cols) if use_listwise else None
        raw_rc: pl.DataFrame | None = None
        for _, s, _ in computed:
            pid = f"{s.v1}_{s.v2}"
            d1, d2 = data.display_name(s.v1), data.display_name(s.v2)
            lbl = f"{d1} - {d2}"
            if opts.raincloud_plot:
                with report.optional(f"plots/raincloud/{pid}", title=f"Raincloud Plot — {lbl}"):
                    if raw_rc is None:
                        raw_rc = load_raincloud_indexed_frame(sub, lw_cols)
                    pts_df = (
                        raw_rc.select(["_row_id", s.v1, s.v2])
                        .drop_nulls()
                        .filter(
                            pl.col(s.v1).cast(pl.Float64).is_finite()
                            & pl.col(s.v2).cast(pl.Float64).is_finite()
                        )
                    )
                    x_arr = pts_df.get_column(s.v1).cast(pl.Float64).to_numpy()
                    y_arr = pts_df.get_column(s.v2).cast(pl.Float64).to_numpy()
                    rids = pts_df.get_column("_row_id").to_list()
                    report.plot(
                        f"plots/raincloud/{pid}",
                        f"Raincloud Plot — {lbl}",
                        jg.raincloud(
                            [d1] * len(x_arr) + [d2] * len(y_arr),
                            np.concatenate([x_arr, y_arr]),
                            row_ids=rids + rids,
                            group_label="Measure",
                            value_label="Value",
                            horizontal=False,
                            width=480,
                            height=320,
                        ),
                        width=480,
                        height=320,
                    )
            if opts.difference_raincloud_plot:
                with report.optional(
                    f"plots/raincloud_diff/{pid}",
                    title=f"Raincloud Difference Plot — {lbl}",
                ):
                    if raw_rc is None:
                        raw_rc = load_raincloud_indexed_frame(sub, lw_cols)
                    pts_df = (
                        raw_rc.select(["_row_id", s.v1, s.v2])
                        .drop_nulls()
                        .filter(
                            pl.col(s.v1).cast(pl.Float64).is_finite()
                            & pl.col(s.v2).cast(pl.Float64).is_finite()
                        )
                    )
                    x_arr = pts_df.get_column(s.v1).cast(pl.Float64).to_numpy()
                    y_arr = pts_df.get_column(s.v2).cast(pl.Float64).to_numpy()
                    rids = pts_df.get_column("_row_id").to_list()
                    report.plot(
                        f"plots/raincloud_diff/{pid}",
                        f"Raincloud Difference Plot — {lbl}",
                        jg.raincloud(
                            [lbl] * len(x_arr),
                            x_arr - y_arr,
                            row_ids=rids,
                            group_label="",
                            value_label=f"Difference ({lbl})",
                            horizontal=opts.difference_raincloud_horizontal,
                            width=480,
                            height=320,
                        ),
                        width=480,
                        height=320,
                    )

    return report
