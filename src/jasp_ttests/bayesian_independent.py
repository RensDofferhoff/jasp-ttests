"""Bayesian Independent Samples T-Test powered by pure-Rust `jaspbayes_rs` + `jasp-graphs`."""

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
    NaAction,
    PosteriorCurveData,
    PriorType,
    build_bayesian_group_bar_chart,
    build_bayesian_group_descriptives_chart,
    build_sequential_robustness_chart,
    build_wilcoxon_posterior_curve,
    coerce_bayesian_prior_fields,
    coerce_single_str,
    coerce_str_list,
    compute_posterior_curve_generic,
    compute_robustness_curve_generic,
    import_jaspbayes,
    load_raincloud_indexed_frame,
    ordered_group_levels,
    posterior_summary_group_mean,
)
from .independent import (
    GroupSplit,
    extract_group_summary,
    extract_two_groups,
)

BayesTestType = Literal["student", "mann_whitney"]

# Backward-compatible helper alias
_import_jaspbayes = import_jaspbayes


class BayesianTTestIndependentOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    dependent: list[str] = Field(default_factory=list)
    group: str = ""
    test_type: BayesTestType = Field(default="student", alias="test")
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
        if "group" in out:
            out["group"] = coerce_single_str(out["group"])
        if out.get("test_type") == "wilcoxon":
            out["test_type"] = "mann_whitney"
        return out


class BayesTTestResult(BaseModel):
    var: str
    bf10: float
    bf01: float
    log_bf10: float
    error_pct: float | None = None
    stat: float
    r_hat: float | None = None
    n1: int
    n2: int
    median: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None


def _pooled_t_stat(split: GroupSplit) -> float:
    df = float(split.n1 + split.n2 - 2)
    sp2 = ((split.n1 - 1) * split.sd1**2 + (split.n2 - 1) * split.sd2**2) / df
    sp = math.sqrt(max(sp2, 0.0))
    se_diff = sp * math.sqrt(1.0 / split.n1 + 1.0 / split.n2)
    if se_diff == 0.0:
        if split.mean1 == split.mean2:
            return 0.0
        return float("inf") if split.mean1 > split.mean2 else float("-inf")
    return (split.mean1 - split.mean2) / se_diff


@jasp.step
def compute_bayesian_student(
    split: GroupSplit,
    prior_type: PriorType,
    prior_location: float,
    prior_scale: float,
    prior_df: float,
    alternative: Alternative,
) -> BayesTTestResult:
    jb = import_jaspbayes()
    t_stat = _pooled_t_stat(split)
    if prior_type == "default":
        res = jb.ttest_bf_from_stat(
            t_stat,
            split.n1,
            split.n2,
            rscale=prior_scale,
            alternative=alternative,
        )
    else:
        res = jb.informed_ttest_bf(
            t_stat,
            split.n1,
            split.n2,
            prior_type=prior_type,
            location=prior_location,
            scale=prior_scale,
            df=prior_df,
            alternative=alternative,
        )
    rel_err = res.get("rel_error")
    return BayesTTestResult(
        var=split.var,
        bf10=float(res["bf10"]),
        bf01=float(res["bf01"]),
        log_bf10=float(res["log_bf10"]),
        error_pct=float(rel_err) * 100.0 if rel_err is not None else None,
        stat=float(res.get("t_stat", t_stat)),
        n1=split.n1,
        n2=split.n2,
    )


@jasp.step(cache="always")
def compute_bayesian_wilcoxon(
    sub: jasp.DatasetView,
    split: GroupSplit,
    prior_scale: float,
    alternative: Alternative,
    n_samples: int,
    n_chains: int,
    seed: int,
    listwise_vars: list[str] | None = None,
) -> BayesTTestResult:
    """Seeded Gibbs sampler — `cache="always"` freezes the exact MCMC draw in CAS."""
    total_n = split.n1 + split.n2
    max_wilcoxon_n = 50_000
    if total_n > max_wilcoxon_n:
        raise ValueError(
            f"Bayesian Mann-Whitney (Gibbs) sampling scales as O(N × samples × chains) and is "
            f"limited to {max_wilcoxon_n:,} observations (got {total_n:,} for '{split.var}'). "
            f"Use the Student Bayesian t-test or Classical Mann-Whitney test for large datasets."
        )
    _, x, y = extract_two_groups(sub, split.var, split.group_col, listwise_vars=listwise_vars)
    jb = import_jaspbayes()
    res = jb.wilcoxon_bf(
        x.tolist(),
        y.tolist(),
        paired=False,
        rscale=prior_scale,
        alternative=alternative,
        n_samples=n_samples,
        n_chains=n_chains,
        seed=seed,
    )
    return BayesTTestResult(
        var=split.var,
        bf10=float(res["bf10"]),
        bf01=float(res["bf01"]),
        log_bf10=float(res["log_bf10"]),
        error_pct=None,
        stat=float(res["w_stat"]),
        r_hat=float(res["r_hat"]),
        n1=split.n1,
        n2=split.n2,
        median=float(res["median"]),
        ci_lower=float(res["ci_lower"]),
        ci_upper=float(res["ci_upper"]),
    )


@jasp.step
def compute_posterior_curve(
    t_stat: float,
    n1: int,
    n2: int,
    prior_type: PriorType,
    prior_location: float,
    prior_scale: float,
    prior_df: float,
    alternative: Alternative,
    ci_level: float = 0.95,
) -> PosteriorCurveData:
    """Compute prior & posterior densities + median & CrI for 2-sample Bayesian t-test."""
    return compute_posterior_curve_generic.__wrapped__(
        t_stat,
        n1,
        n2,
        prior_type,
        prior_location,
        prior_scale,
        prior_df,
        alternative,
        ci_level,
    )


@jasp.step
def compute_robustness_curve(
    t_stat: float,
    n1: int,
    n2: int,
    alternative: Alternative,
    user_rscale: float,
) -> pl.DataFrame:
    """Sweep Cauchy prior width r in [0.05, max(1.5, user_rscale)] using parallel Rust `jaspbayes_rs`."""
    return compute_robustness_curve_generic.__wrapped__(t_stat, n1, n2, alternative, user_rscale)


@jasp.step
def compute_sequential_curve(
    sub: jasp.DatasetView,
    var: str,
    group: str,
    level1: str,
    level2: str,
    prior_scale: float,
    alternative: Alternative,
    listwise_vars: list[str] | None = None,
) -> pl.DataFrame:
    """Compute cumulative BF10 as observations arrive sequentially (vectorized + strided for large N)."""
    jb = import_jaspbayes()
    raw = sub.to_polars()
    if listwise_vars:
        df = raw.select([*listwise_vars, group]).drop_nulls()
        for col in listwise_vars:
            df = df.filter(pl.col(col).cast(pl.Float64).is_finite())
        df = df.select([var, group])
    else:
        df = raw.select([var, group]).drop_nulls()
    raw_vals = df.get_column(var).cast(pl.Float64).to_numpy()
    finite_mask = np.isfinite(raw_vals)
    grp_str = df.get_column(group).cast(pl.String)
    is_g1 = (grp_str == level1).to_numpy() & finite_mask
    is_g2 = (grp_str == level2).to_numpy() & finite_mask

    total_len = len(raw_vals)
    if total_len == 0:
        return pl.DataFrame(schema={"n": pl.Int64, "bf10": pl.Float64, "log_bf10": pl.Float64})

    finite_vals = raw_vals[finite_mask]
    shift = float(np.mean(finite_vals)) if len(finite_vals) > 0 else 0.0
    centered = np.where(finite_mask, raw_vals - shift, 0.0)

    c1_n = np.cumsum(is_g1, dtype=np.int64)
    c2_n = np.cumsum(is_g2, dtype=np.int64)
    valid_idx = np.flatnonzero((c1_n >= 2) & (c2_n >= 2))
    if len(valid_idx) == 0:
        return pl.DataFrame(schema={"n": pl.Int64, "bf10": pl.Float64, "log_bf10": pl.Float64})

    if len(valid_idx) > 250:
        pick = np.unique(np.linspace(0, len(valid_idx) - 1, 250, dtype=np.int64))
        checkpoints = valid_idx[pick]
    else:
        checkpoints = valid_idx

    v1 = np.where(is_g1, centered, 0.0)
    v2 = np.where(is_g2, centered, 0.0)
    c1_sum = np.cumsum(v1)
    c2_sum = np.cumsum(v2)
    c1_sq = np.cumsum(v1 * v1)
    c2_sq = np.cumsum(v2 * v2)

    n_vals: list[int] = []
    bf_vals: list[float] = []
    log_bf_vals: list[float] = []
    with jasp.progress(f"Sequential analysis ({var})", total=len(checkpoints)) as bar:
        for pos in checkpoints:
            k = int(pos)
            n1 = int(c1_n[k])
            n2 = int(c2_n[k])
            s1, s2 = float(c1_sum[k]), float(c2_sum[k])
            ss1 = max(float(c1_sq[k]) - (s1 * s1) / n1, 0.0)
            ss2 = max(float(c2_sq[k]) - (s2 * s2) / n2, 0.0)
            df_k = float(n1 + n2 - 2)
            sp = math.sqrt((ss1 + ss2) / df_k)
            se = sp * math.sqrt(1.0 / n1 + 1.0 / n2)
            m1, m2 = s1 / n1, s2 / n2
            if se <= 0.0:
                n_vals.append(k + 1)
                bf_vals.append(1.0)
                log_bf_vals.append(0.0)
            else:
                t_k = (m1 - m2) / se
                out = jb.ttest_bf_from_stat(
                    t_k, n1, n2, rscale=prior_scale, alternative=alternative
                )
                n_vals.append(k + 1)
                bf_vals.append(float(out["bf10"]))
                log_bf_vals.append(float(out["log_bf10"]))
            bar.advance(1)
    return pl.DataFrame({"n": n_vals, "bf10": bf_vals, "log_bf10": log_bf_vals})


@jasp.analysis("TTestBayesianIndependentSamples")
def ttest_bayesian_independent(
    data: jasp.Dataset, opts: BayesianTTestIndependentOptions
) -> jasp.Report:
    """Bayesian Independent Samples T-Test using pure-Rust `jaspbayes_rs` + `jasp-graphs`."""
    report = jasp.Report()

    bf_label = jg.bf_symbol(opts.bf_type, opts.alternative)
    if opts.test_type == "mann_whitney":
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

    if not opts.dependent or not opts.group:
        report.table(
            "bayesian_ttest_main",
            "Bayesian Independent Samples T-Test",
            columns=cols,
            rows=[],
        )
        report.callout(
            "setup_hint",
            "Select at least one dependent variable and a grouping variable with 2 levels to run the analysis.",
            level="info",
            title="Waiting for variables",
        )
        return report

    disp_group = data.display_name(opts.group)
    raw_grp = data.select([opts.group]).to_polars()
    group_levels = ordered_group_levels(raw_grp, opts.group)
    if len(group_levels) != 2:
        labels = [lbl for _, lbl in group_levels]
        raise ValueError(
            f"Grouping variable '{disp_group}' must have exactly 2 levels (found {len(group_levels)}: {labels})"
        )
    (raw_l1, g1_lbl), (raw_l2, g2_lbl) = group_levels

    supports_default_plots = opts.test_type == "student" and opts.prior_type == "default"

    use_listwise = opts.na_action == "listwise" and len(opts.dependent) > 1
    listwise_vars = list(opts.dependent) if use_listwise else None
    full_sub = data.select([*opts.dependent, opts.group]) if use_listwise else None

    def _per_var_error(v_sub: jasp.DatasetView, v_name: str, disp_v: str) -> tuple[GroupSplit | None, str | None]:
        raw_v = v_sub.to_polars()
        df_nn = raw_v.filter(pl.col(opts.group).is_not_null())
        chk_cols = listwise_vars if listwise_vars else [v_name]
        for chk in chk_cols:
            if df_nn.filter(pl.col(chk).cast(pl.Float64).is_infinite()).height > 0:
                return None, f"Infinity found in '{data.display_name(chk)}'."
        try:
            sp = extract_group_summary(v_sub, v_name, opts.group, listwise_vars)
        except ValueError as exc:
            msg = str(exc)
            if "observations" in msg:
                return None, f"Number of observations is < 2 in '{disp_v}' after grouping on '{disp_group}'."
            return None, msg
        if sp.sd1 == 0.0 and sp.sd2 == 0.0:
            return None, f"The variance in '{disp_v}' is equal to 0 after grouping on '{disp_group}'."
        return sp, None

    prechecked = [
        (var, data.display_name(var), full_sub if full_sub is not None else data.select([var, opts.group]))
        for var in opts.dependent
    ]
    checked_splits = [(var, disp_v, v_sub, *_per_var_error(v_sub, var, disp_v)) for var, disp_v, v_sub in prechecked]

    main_title = (
        "Bayesian Mann-Whitney U Test"
        if opts.test_type == "mann_whitney"
        else "Bayesian Independent Samples T-Test"
    )
    report.pending("bayesian_ttest_main", main_title, node_type="table")
    if opts.descriptives:
        report.pending("descriptives", "Group Descriptives", node_type="table")
    for var, disp_v, _, sp, verr in checked_splits:
        if verr is None and sp is not None:
            if opts.prior_and_posterior_plot:
                report.pending(f"plots/prior_posterior/{var}", f"Prior and Posterior — {disp_v}")
            if supports_default_plots and opts.bf_robustness_plot:
                report.pending(f"plots/robustness/{var}", f"Bayes Factor Robustness Check — {disp_v}")
            if supports_default_plots and opts.bf_sequential_plot:
                report.pending(f"plots/sequential/{var}", f"Sequential Analysis — {disp_v}")
            if opts.descriptives_plot:
                report.pending(f"plots/descriptives/{var}", f"Descriptives Plot — {disp_v}")
            if opts.bar_plot:
                report.pending(f"plots/bar/{var}", f"Bar Plot — {disp_v}")
            if opts.raincloud_plot:
                report.pending(f"plots/raincloud/{var}", f"Raincloud Plot — {disp_v}")

    rows: list[dict[str, Any]] = []
    footnotes: list[jasp.Footnote] = []
    desc_rows: list[dict[str, Any]] = []
    computed: list[tuple[jasp.DatasetView, GroupSplit, BayesTTestResult]] = []

    def _nan_row(disp_v: str) -> dict[str, Any]:
        if opts.test_type == "mann_whitney":
            return {"var": disp_v, "bf": float("nan"), "W": float("nan"), "r_hat": float("nan")}
        return {"var": disp_v, "bf": float("nan"), "error_pct": None}

    ci_lvl = opts.descriptives_plot_ci_level
    ci_pct = int(round(ci_lvl * 100))

    for var, disp_var, var_sub, split, var_err in checked_splits:

        if var_err is not None or split is None:
            ridx = len(rows)
            rows.append(_nan_row(disp_var))
            footnotes.append(
                jasp.Footnote(
                    id=f"fn_err_{var}",
                    text=var_err or f"Unable to run analysis for '{disp_var}'.",
                    target=jasp.FootnoteTarget(row=ridx, col="bf"),
                )
            )
            if opts.descriptives:
                raw_df = var_sub.to_polars().select([var, opts.group]).drop_nulls()
                for raw_lvl, lvl_lbl in ((raw_l1, g1_lbl), (raw_l2, g2_lbl)):
                    vals = (
                        raw_df.filter(pl.col(opts.group) == raw_lvl)
                        .filter(pl.col(var).cast(pl.Float64).is_finite())
                        .get_column(var)
                        .cast(pl.Float64)
                        .to_numpy()
                    )
                    n_g = len(vals)
                    ps = posterior_summary_group_mean(vals, ci_lvl)
                    sd_g = float(np.std(vals, ddof=1)) if n_g >= 2 else float("nan")
                    se_g = sd_g / math.sqrt(n_g) if (n_g >= 2 and math.isfinite(sd_g)) else float("nan")
                    m_g = float(np.mean(vals)) if n_g >= 1 else float("nan")
                    cv_g = sd_g / m_g if (math.isfinite(sd_g) and m_g != 0.0) else float("nan")
                    desc_rows.append(
                        {
                            "var": disp_var,
                            "group": lvl_lbl,
                            "n": n_g,
                            "mean": m_g,
                            "sd": sd_g,
                            "se": se_g,
                            "cv": cv_g,
                            "ci_lo": ps["ci_lower"],
                            "ci_hi": ps["ci_upper"],
                        }
                    )
            continue

        try:
            if opts.test_type == "mann_whitney":
                res = compute_bayesian_wilcoxon(
                    var_sub,
                    split,
                    opts.prior_scale,
                    opts.alternative,
                    opts.wilcoxon_samples,
                    opts.wilcoxon_chains,
                    opts.seed,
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
                res = compute_bayesian_student(
                    split,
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
            rows.append(_nan_row(disp_var))
            footnotes.append(
                jasp.Footnote(
                    id=f"fn_err_{var}",
                    text=str(exc),
                    target=jasp.FootnoteTarget(row=ridx, col="bf"),
                )
            )
            continue

        computed.append((var_sub, split, res))

        if opts.descriptives:
            _, x_vals, y_vals = extract_two_groups(var_sub, var, opts.group, listwise_vars=listwise_vars)
            ps1 = posterior_summary_group_mean(x_vals, ci_lvl)
            ps2 = posterior_summary_group_mean(y_vals, ci_lvl)
            desc_rows.extend(
                [
                    {
                        "var": disp_var,
                        "group": split.level1,
                        "n": split.n1,
                        "mean": split.mean1,
                        "sd": split.sd1,
                        "se": split.se1,
                        "cv": (split.sd1 / split.mean1) if split.mean1 != 0.0 else float("nan"),
                        "ci_lo": ps1["ci_lower"],
                        "ci_hi": ps1["ci_upper"],
                    },
                    {
                        "var": disp_var,
                        "group": split.level2,
                        "n": split.n2,
                        "mean": split.mean2,
                        "sd": split.sd2,
                        "se": split.se2,
                        "cv": (split.sd2 / split.mean2) if split.mean2 != 0.0 else float("nan"),
                        "ci_lo": ps2["ci_lower"],
                        "ci_hi": ps2["ci_upper"],
                    },
                ]
            )

    if opts.test_type == "mann_whitney":
        footnotes.append(
            jasp.Footnote(
                id="fn_mw",
                text=f"Result based on data augmentation algorithm with 5 chains of {opts.wilcoxon_samples} iterations.",
            )
        )
    if opts.alternative == "greater":
        footnotes.append(
            jasp.Footnote(
                id="fn_alt",
                text=f"For all tests, the alternative hypothesis specifies that group {g1_lbl} is greater than group {g2_lbl}.",
            )
        )
    elif opts.alternative == "less":
        footnotes.append(
            jasp.Footnote(
                id="fn_alt",
                text=f"For all tests, the alternative hypothesis specifies that group {g1_lbl} is less than group {g2_lbl}.",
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
            "Group Descriptives",
            columns=[
                jasp.TableColumn(key="var", label="", type="string", combineAbove=True),
                jasp.TableColumn(key="group", label="Group", type="string"),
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
        for _, split, res in computed:
            disp_var = data.display_name(split.var)
            if opts.test_type == "mann_whitney":
                if res.median is None or res.ci_lower is None or res.ci_upper is None:
                    continue
                post = build_wilcoxon_posterior_curve(
                    median_raw=res.median,
                    ci_lower_95=res.ci_lower,
                    ci_upper_95=res.ci_upper,
                    bf10=res.bf10,
                    n1=split.n1,
                    n2=split.n2,
                    rscale=opts.prior_scale,
                    alternative=opts.alternative,
                    ci_level=opts.prior_and_posterior_plot_ci_level,
                )
            else:
                post = compute_posterior_curve(
                    res.stat,
                    split.n1,
                    split.n2,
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
                f"plots/prior_posterior/{split.var}",
                f"Prior and Posterior — {disp_var}",
                chart,
                width=480,
                height=380,
            )

    if supports_default_plots and opts.bf_robustness_plot:
        for _, split, res in computed:
            disp_var = data.display_name(split.var)
            curve = compute_robustness_curve(
                res.stat, split.n1, split.n2, opts.alternative, opts.prior_scale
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
                f"plots/robustness/{split.var}",
                f"Bayes Factor Robustness Check — {disp_var}",
                chart,
                width=480,
                height=400,
            )

    if supports_default_plots and opts.bf_sequential_plot:
        for var_sub, split, _ in computed:
            disp_var = data.display_name(split.var)
            seq = compute_sequential_curve(
                var_sub,
                split.var,
                opts.group,
                split.level1,
                split.level2,
                opts.prior_scale,
                opts.alternative,
                listwise_vars,
            )
            if seq.height == 0:
                continue
            if opts.bf_sequential_plot_robustness:
                seq_wide = compute_sequential_curve(
                    var_sub,
                    split.var,
                    opts.group,
                    split.level1,
                    split.level2,
                    1.0,
                    opts.alternative,
                    listwise_vars,
                )
                seq_ultra = compute_sequential_curve(
                    var_sub,
                    split.var,
                    opts.group,
                    split.level1,
                    split.level2,
                    math.sqrt(2.0),
                    opts.alternative,
                    listwise_vars,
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
                f"plots/sequential/{split.var}",
                f"Sequential Analysis — {disp_var}",
                chart,
                width=480,
                height=400,
            )

    if opts.descriptives_plot:
        for var_sub, split, _ in computed:
            disp_var = data.display_name(split.var)
            _, x_vals, y_vals = extract_two_groups(var_sub, split.var, opts.group, listwise_vars=listwise_vars)
            s1 = posterior_summary_group_mean(x_vals, opts.descriptives_plot_ci_level)
            s2 = posterior_summary_group_mean(y_vals, opts.descriptives_plot_ci_level)
            chart, caption = build_bayesian_group_descriptives_chart(
                [split.level1, split.level2],
                [s1, s2],
                group_label=disp_group,
                value_label=disp_var,
                ci_level=opts.descriptives_plot_ci_level,
                connect_groups=True,
                width=420,
                height=300,
            )
            report.plot(
                f"plots/descriptives/{split.var}",
                f"Descriptives Plot — {disp_var}",
                chart,
                caption=caption,
                width=420,
                height=300,
            )

    if opts.bar_plot:
        for var_sub, split, _ in computed:
            disp_var = data.display_name(split.var)
            _, x_vals, y_vals = extract_two_groups(var_sub, split.var, opts.group, listwise_vars=listwise_vars)
            s1 = posterior_summary_group_mean(x_vals, opts.bar_plot_ci_level)
            s2 = posterior_summary_group_mean(y_vals, opts.bar_plot_ci_level)
            chart, caption = build_bayesian_group_bar_chart(
                [split.level1, split.level2],
                [s1, s2],
                group_label=disp_group,
                value_label=disp_var,
                error_type=opts.bar_plot_error_type,
                ci_level=opts.bar_plot_ci_level,
                fix_zero=opts.bar_plot_y_axis_fixed_to_zero,
                width=420,
                height=300,
            )
            report.plot(
                f"plots/bar/{split.var}",
                f"Bar Plot — {disp_var}",
                chart,
                caption=caption,
                width=420,
                height=300,
            )

    if opts.raincloud_plot:
        sub = full_sub if full_sub is not None else data.select([*opts.dependent, opts.group])
        lw_cols = list(opts.dependent) if use_listwise else None
        raw_rc: pl.DataFrame | None = None
        for _, split, _ in computed:
            disp_var = data.display_name(split.var)
            with report.optional(f"plots/raincloud/{split.var}", title=f"Raincloud Plot — {disp_var}"):
                if raw_rc is None:
                    raw_rc = load_raincloud_indexed_frame(sub, lw_cols)
                pts_df = (
                    raw_rc.select(["_row_id", split.group_col, split.var])
                    .drop_nulls()
                    .filter(pl.col(split.var).cast(pl.Float64).is_finite())
                )
                report.plot(
                    f"plots/raincloud/{split.var}",
                    f"Raincloud Plot — {disp_var}",
                    jg.raincloud(
                        [str(g) for g in pts_df.get_column(split.group_col).to_list()],
                        pts_df.get_column(split.var).cast(pl.Float64).to_numpy(),
                        row_ids=pts_df.get_column("_row_id").to_list(),
                        group_label=disp_group,
                        value_label=disp_var,
                        horizontal=opts.raincloud_horizontal,
                        width=480,
                        height=320,
                    ),
                    width=480,
                    height=320,
                )

    return report
