"""Classical Independent Samples T-Test implemented with jasp-sdk + jasp-graphs + Polars + SciPy."""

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
    EffectSizeType,
    EqualityTestType,
    NaAction,
    apply_aliases,
    coerce_single_str,
    coerce_str_list,
    cohen_d_se_approx,
    hedges_j,
    hodges_lehmann_two_sample,
    load_qq_indexed_frame,
    load_raincloud_indexed_frame,
    mann_whitney_u_test,
    noncentral_t_ci_for_d,
    normalize_alternative,
    normalize_ci_level,
    ordered_group_levels,
    rank_biserial_se_and_ci,
    shapiro_wilk_safe,
    t_ci,
    unwrap_qml,
    vovk_sellke_mpr,
)

# Back-compat export for existing imports
_unwrap_qml_var = unwrap_qml
_normalize_ci_level = normalize_ci_level


class TTestIndependentOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    dependent: list[str] = jasp.Vars()
    group: str = jasp.Var(min_levels=2, max_levels=2)
    student: bool = False
    welch: bool = True
    mann_whitney: bool = Field(default=False, alias="mannWhitneyU")
    alternative: Alternative = "two-sided"
    mean_difference: bool = Field(default=False, alias="meanDifference")
    mean_difference_ci: bool = Field(default=False, alias="meanDifferenceCi")
    mean_difference_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="meanDifferenceCiLevel")
    effect_size: bool = Field(default=False, alias="effectSize")
    effect_size_type: EffectSizeType = Field(default="cohen", alias="effectSizeType")
    effect_size_ci: bool = Field(default=False, alias="effectSizeCi")
    effect_size_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="effectSizeCiLevel")
    vovk_sellke: bool = Field(default=False, alias="vovkSellke")
    normality_test: bool = Field(default=False, alias="normalityTest")
    equality_of_variances: bool = Field(default=False, alias="equalityOfVariancesTest")
    equality_of_variances_type: EqualityTestType = Field(default="brownForsythe", alias="equalityOfVariancesTestType")
    qq_plot: bool = Field(default=False, alias="qqPlot")
    qq_plot_ci: bool = Field(default=False, alias="qqPlotCi")
    qq_plot_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="qqPlotCiLevel")
    descriptives: bool = False
    descriptives_plot: bool = Field(default=False, alias="descriptivesPlot")
    descriptives_plot_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="descriptivesPlotCiLevel")
    bar_plot: bool = Field(default=False, alias="barPlot")
    bar_plot_error_type: Literal["ci", "se"] = Field(default="ci", alias="barPlotErrorType")
    bar_plot_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="barPlotCiLevel")
    bar_plot_y_axis_fixed_to_zero: bool = Field(default=True, alias="barPlotYAxisFixedToZero")
    raincloud_plot: bool = Field(default=False, alias="raincloudPlot")
    raincloud_horizontal: bool = Field(default=False, alias="raincloudPlotHorizontal")
    na_action: NaAction = Field(default="perDependent", alias="naAction")

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml_options(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = apply_aliases(
            data,
            {
                "mannWhitneyU": "mann_whitney",
                "meanDifference": "mean_difference",
                "meanDifferenceCi": "mean_difference_ci",
                "meanDifferenceCiLevel": "mean_difference_ci_level",
                "effectSize": "effect_size",
                "effectSizeType": "effect_size_type",
                "effectSizeCi": "effect_size_ci",
                "effectSizeCiLevel": "effect_size_ci_level",
                "vovkSellke": "vovk_sellke",
                "normalityTest": "normality_test",
                "equalityOfVariancesTest": "equality_of_variances",
                "equalityOfVariancesTestType": "equality_of_variances_type",
                "qqPlot": "qq_plot",
                "qqPlotCi": "qq_plot_ci",
                "qqPlotCiLevel": "qq_plot_ci_level",
                "descriptivesPlot": "descriptives_plot",
                "descriptivesPlotCiLevel": "descriptives_plot_ci_level",
                "barPlot": "bar_plot",
                "barPlotErrorType": "bar_plot_error_type",
                "barPlotCiLevel": "bar_plot_ci_level",
                "barPlotYAxisFixedToZero": "bar_plot_y_axis_fixed_to_zero",
                "raincloudPlot": "raincloud_plot",
                "raincloudPlotHorizontal": "raincloud_horizontal",
                "naAction": "na_action",
            },
        )
        if "dependent" in out:
            out["dependent"] = coerce_str_list(out["dependent"])
        if "group" in out:
            out["group"] = coerce_single_str(out["group"])
        if "alternative" in out:
            out["alternative"] = normalize_alternative(out["alternative"])
        for ci_key in (
            "mean_difference_ci_level",
            "effect_size_ci_level",
            "descriptives_plot_ci_level",
            "bar_plot_ci_level",
            "qq_plot_ci_level",
        ):
            if ci_key in out:
                out[ci_key] = normalize_ci_level(out[ci_key])
        return out


class GroupSplit(BaseModel):
    var: str
    group_col: str
    level1: str
    level2: str
    n1: int
    n2: int
    mean1: float
    mean2: float
    sd1: float
    sd2: float
    se1: float
    se2: float


class TTestStat(BaseModel):
    test: str
    stat: float
    df: float | None
    p: float
    mean_diff: float
    se_diff: float
    ci_lo: float | None = None
    ci_hi: float | None = None
    cohen_d: float | None = None
    se_effect: float | None = None
    es_ci_lo: float | None = None
    es_ci_hi: float | None = None


def _listwise_filter_df(
    df: pl.DataFrame, all_vars: list[str], group: str
) -> pl.DataFrame:
    out = df.select([*all_vars, group]).drop_nulls()
    for v in all_vars:
        if out.filter(pl.col(v).cast(pl.Float64).is_infinite()).height > 0:
            raise ValueError(f"Infinity found in '{v}'.")
    return out


def _check_group_levels(raw: pl.DataFrame, group: str) -> list[tuple[Any, str]]:
    levels = ordered_group_levels(raw, group)
    if len(levels) != 2:
        labels = [lbl for _, lbl in levels]
        raise jasp.OptionValidationError(
            f"Grouping variable '{group}' must have exactly 2 levels (found {len(levels)}: {labels})",
            option="group",
            variable=group,
            code="min_levels" if len(levels) < 2 else "max_levels",
        )
    return levels


def extract_two_groups(
    sub: jasp.DatasetView,
    var: str,
    group: str,
    *,
    listwise_vars: list[str] | None = None,
) -> tuple[GroupSplit, np.ndarray, np.ndarray]:
    """Plain helper (NOT a @jasp.step) extracting clean finite arrays for the two grouping levels."""
    raw = sub.to_polars()
    # Determine R-compatible sorted factor levels BEFORE per-variable NA filtering
    levels = _check_group_levels(raw, group)
    (raw_l1, l1), (raw_l2, l2) = levels

    if listwise_vars:
        df = _listwise_filter_df(raw, listwise_vars, group).select([var, group])
    else:
        df = raw.select([var, group]).drop_nulls()

    if df.filter(pl.col(var).cast(pl.Float64).is_infinite()).height > 0:
        raise ValueError(f"Infinity found in '{var}'.")

    x = df.filter(pl.col(group) == raw_l1).get_column(var).cast(pl.Float64).to_numpy()
    y = df.filter(pl.col(group) == raw_l2).get_column(var).cast(pl.Float64).to_numpy()
    if len(x) < 2 or len(y) < 2:
        raise ValueError(f"Variable '{var}' requires at least 2 finite observations per group.")

    sd1 = float(np.std(x, ddof=1))
    sd2 = float(np.std(y, ddof=1))
    split = GroupSplit(
        var=var,
        group_col=group,
        level1=l1,
        level2=l2,
        n1=len(x),
        n2=len(y),
        mean1=float(np.mean(x)),
        mean2=float(np.mean(y)),
        sd1=sd1,
        sd2=sd2,
        se1=sd1 / math.sqrt(len(x)),
        se2=sd2 / math.sqrt(len(y)),
    )
    return split, x, y


@jasp.step
def extract_group_summary(
    sub: jasp.DatasetView,
    var: str,
    group: str,
    listwise_vars: list[str] | None = None,
) -> GroupSplit:
    """Compute compact 2-group summary statistics directly in multithreaded Polars (~200 B in CAS)."""
    raw = sub.to_polars()
    levels = _check_group_levels(raw, group)
    (raw_l1, l1), (raw_l2, l2) = levels

    if listwise_vars:
        df = _listwise_filter_df(raw, listwise_vars, group).select([var, group])
    else:
        df = raw.select([var, group]).drop_nulls()

    val_col = pl.col(var).cast(pl.Float64)
    if df.filter(val_col.is_infinite()).height > 0:
        raise ValueError(f"Infinity found in '{var}'.")

    agg = (
        df.filter(val_col.is_finite())
        .group_by(group)
        .agg(
            n=val_col.len(),
            mean=val_col.mean(),
            sd=val_col.std(ddof=1),
        )
    )
    by_level = {row[group]: row for row in agg.iter_rows(named=True)}
    r1 = by_level.get(raw_l1)
    r2 = by_level.get(raw_l2)
    n1 = int(r1["n"]) if r1 is not None else 0
    n2 = int(r2["n"]) if r2 is not None else 0
    if n1 < 2 or n2 < 2:
        raise ValueError(f"Variable '{var}' requires at least 2 finite observations per group.")

    assert r1 is not None and r2 is not None
    sd1 = float(r1["sd"])
    sd2 = float(r2["sd"])
    return GroupSplit(
        var=var,
        group_col=group,
        level1=l1,
        level2=l2,
        n1=n1,
        n2=n2,
        mean1=float(r1["mean"]),
        mean2=float(r2["mean"]),
        sd1=sd1,
        sd2=sd2,
        se1=sd1 / math.sqrt(n1),
        se2=sd2 / math.sqrt(n2),
    )


def _compute_parametric_effect_size(
    split: GroupSplit,
    mean_diff: float,
    df: float,
    t_stat: float,
    *,
    welch: bool,
    es_type: EffectSizeType,
    ci_level: float,
    alternative: Alternative,
) -> tuple[float, float, float | None, float | None]:
    scale = math.sqrt(1.0 / split.n1 + 1.0 / split.n2)
    if es_type == "glass":
        sd_denom = split.sd2
        d = mean_diff / sd_denom if sd_denom > 0 else float("nan")
        se = (
            math.sqrt((split.n1 + split.n2) / (split.n1 * split.n2) + (d * d) / (2.0 * split.n2))
            if math.isfinite(d)
            else float("nan")
        )
        t_eff = d / scale if math.isfinite(d) else float("nan")
        lo, hi = noncentral_t_ci_for_d(t_eff, float(split.n2 - 1), scale, ci_level, alternative)
        return (d, se, lo, hi)

    df_pool = float(split.n1 + split.n2 - 2)
    if welch:
        sd_denom = math.sqrt((split.sd1**2 + split.sd2**2) / 2.0)
    else:
        sp2 = ((split.n1 - 1) * split.sd1**2 + (split.n2 - 1) * split.sd2**2) / df_pool
        sd_denom = math.sqrt(max(sp2, 0.0))

    d_raw = mean_diff / sd_denom if sd_denom > 0 else float("nan")
    # Classic jaspTTests uses a = n1 + n2 - 2 for Hedges' g gamma correction on both Student & Welch
    j = hedges_j(df_pool) if es_type == "hedges" else 1.0
    es = d_raw * j
    # Borenstein et al. (2009), Ch. 4, Eq. 4.20 / 4.24
    se = j * cohen_d_se_approx(es, split.n1, split.n2) if math.isfinite(es) else float("nan")
    ncp_eff = es / scale if math.isfinite(es) else float("nan")
    lo, hi = noncentral_t_ci_for_d(ncp_eff, df, scale, ci_level, alternative)
    return (es, se, lo, hi)


@jasp.step
def fit_student_ttest(
    split: GroupSplit,
    alternative: Alternative,
    es_type: EffectSizeType = "cohen",
    mean_ci_level: float = 0.95,
    es_ci_level: float = 0.95,
) -> TTestStat:
    res = stats.ttest_ind_from_stats(
        split.mean1,
        split.sd1,
        split.n1,
        split.mean2,
        split.sd2,
        split.n2,
        equal_var=True,
        alternative=alternative,
    )
    df = float(split.n1 + split.n2 - 2)
    sp2 = ((split.n1 - 1) * split.sd1**2 + (split.n2 - 1) * split.sd2**2) / df
    sp = math.sqrt(max(sp2, 0.0))
    mean_diff = split.mean1 - split.mean2
    se_diff = sp * math.sqrt(1.0 / split.n1 + 1.0 / split.n2)
    t_val = float(res.statistic)
    ci_lo, ci_hi = t_ci(mean_diff, se_diff, df, mean_ci_level, alternative)
    es, se_es, es_lo, es_hi = _compute_parametric_effect_size(
        split, mean_diff, df, t_val, welch=False, es_type=es_type, ci_level=es_ci_level, alternative=alternative
    )
    return TTestStat(
        test="Student",
        stat=t_val,
        df=df,
        p=float(res.pvalue),
        mean_diff=mean_diff,
        se_diff=se_diff,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        cohen_d=es,
        se_effect=se_es,
        es_ci_lo=es_lo,
        es_ci_hi=es_hi,
    )


@jasp.step
def fit_welch_ttest(
    split: GroupSplit,
    alternative: Alternative,
    es_type: EffectSizeType = "cohen",
    mean_ci_level: float = 0.95,
    es_ci_level: float = 0.95,
) -> TTestStat:
    res = stats.ttest_ind_from_stats(
        split.mean1,
        split.sd1,
        split.n1,
        split.mean2,
        split.sd2,
        split.n2,
        equal_var=False,
        alternative=alternative,
    )
    v1 = split.sd1**2 / split.n1
    v2 = split.sd2**2 / split.n2
    se_diff = math.sqrt(v1 + v2)
    denom = v1**2 / (split.n1 - 1) + v2**2 / (split.n2 - 1)
    df = float((v1 + v2) ** 2 / denom) if denom > 0 else float("nan")
    mean_diff = split.mean1 - split.mean2
    t_val = float(res.statistic)
    ci_lo, ci_hi = t_ci(mean_diff, se_diff, df, mean_ci_level, alternative)
    es, se_es, es_lo, es_hi = _compute_parametric_effect_size(
        split, mean_diff, df, t_val, welch=True, es_type=es_type, ci_level=es_ci_level, alternative=alternative
    )
    return TTestStat(
        test="Welch",
        stat=t_val,
        df=df,
        p=float(res.pvalue),
        mean_diff=mean_diff,
        se_diff=se_diff,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        cohen_d=es,
        se_effect=se_es,
        es_ci_lo=es_lo,
        es_ci_hi=es_hi,
    )


@jasp.step
def fit_mann_whitney(
    sub: jasp.DatasetView,
    var: str,
    group: str,
    alternative: Alternative,
    mean_ci_level: float = 0.95,
    listwise_vars: list[str] | None = None,
) -> TTestStat:
    _, x, y = extract_two_groups(sub, var, group, listwise_vars=listwise_vars)
    mw = mann_whitney_u_test(x, y, mean_ci_level, alternative)
    return TTestStat(
        test="Mann-Whitney",
        stat=float(mw["u_stat"]),
        df=None,
        p=float(mw["p"]),
        mean_diff=float(mw["hl"]),
        se_diff=float("nan"),
        ci_lo=mw["ci_lo"],
        ci_hi=mw["ci_hi"],
        cohen_d=float(mw["r_rb"]),
        se_effect=float(mw["effect_size_se"]),
        es_ci_lo=None,
        es_ci_hi=None,
    )


@jasp.step
def fit_equality_of_variances(
    sub: jasp.DatasetView,
    var: str,
    group: str,
    test_type: EqualityTestType = "brownForsythe",
    listwise_vars: list[str] | None = None,
) -> dict[str, float]:
    _, x, y = extract_two_groups(sub, var, group, listwise_vars=listwise_vars)
    center = "mean" if test_type == "levene" else "median"
    res = stats.levene(x, y, center=center)
    return {
        "F": float(res.statistic),
        "df1": 1.0,
        "df2": float(len(x) + len(y) - 2),
        "p": float(res.pvalue),
    }


# Keep alias for existing direct callers
fit_brown_forsythe = fit_equality_of_variances


@jasp.step
def fit_normality_two_groups(
    sub: jasp.DatasetView,
    var: str,
    group: str,
    listwise_vars: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Shapiro-Wilk test on group-centered residuals (1 row per variable, matching Classic jaspTTests)."""
    _, x, y = extract_two_groups(sub, var, group, listwise_vars=listwise_vars)
    residuals = np.concatenate([x - float(np.mean(x)), y - float(np.mean(y))])
    w, p = shapiro_wilk_safe(residuals)
    return [{"var": var, "W": w, "p": p}]


@jasp.step
def compute_group_ranks(
    sub: jasp.DatasetView,
    var: str,
    group: str,
    listwise_vars: list[str] | None = None,
) -> dict[str, float]:
    """Compute Mean Rank and Sum Rank per group for Group Descriptives when Mann-Whitney U is enabled."""
    _, x, y = extract_two_groups(sub, var, group, listwise_vars=listwise_vars)
    ranks = stats.rankdata(np.concatenate([x, y]))
    n1 = len(x)
    r1 = ranks[:n1]
    r2 = ranks[n1:]
    return {
        "mean_rank1": float(np.mean(r1)),
        "sum_rank1": float(np.sum(r1)),
        "mean_rank2": float(np.mean(r2)),
        "sum_rank2": float(np.sum(r2)),
    }


def _descriptives_chart(
    split: GroupSplit,
    ci_level: float,
    *,
    group_label: str | None = None,
    value_label: str | None = None,
) -> Any:
    alpha = 1.0 - ci_level
    t1 = float(stats.t.ppf(1.0 - alpha / 2.0, df=split.n1 - 1))
    t2 = float(stats.t.ppf(1.0 - alpha / 2.0, df=split.n2 - 1))
    ci_pct = int(round(ci_level * 100))
    return jg.descriptives_interval(
        groups=[split.level1, split.level2],
        estimates=[split.mean1, split.mean2],
        ci_lower=[split.mean1 - t1 * split.se1, split.mean2 - t2 * split.se2],
        ci_upper=[split.mean1 + t1 * split.se1, split.mean2 + t2 * split.se2],
        group_label=group_label or split.group_col,
        value_label=value_label or split.var,
        interval_label=f"{ci_pct}% CI",
        width=420,
        height=300,
    )


def _bar_chart(
    split: GroupSplit,
    error_type: Literal["ci", "se"],
    ci_level: float,
    fix_zero: bool,
    *,
    group_label: str | None = None,
    value_label: str | None = None,
) -> Any:
    if error_type == "ci":
        alpha = 1.0 - ci_level
        h1 = float(stats.t.ppf(1.0 - alpha / 2.0, df=split.n1 - 1)) * split.se1
        h2 = float(stats.t.ppf(1.0 - alpha / 2.0, df=split.n2 - 1)) * split.se2
        lbl = f"{int(round(ci_level * 100))}% CI"
    else:
        h1, h2 = split.se1, split.se2
        lbl = "SE"
    return jg.bar_plot(
        groups=[split.level1, split.level2],
        estimates=[split.mean1, split.mean2],
        ci_lower=[split.mean1 - h1, split.mean2 - h2],
        ci_upper=[split.mean1 + h1, split.mean2 + h2],
        group_label=group_label or split.group_col,
        value_label=value_label or split.var,
        interval_label=lbl,
        fix_zero=fix_zero,
        width=420,
        height=300,
    )


def _effect_size_label(es_type: EffectSizeType, has_mann_whitney: bool) -> str:
    if has_mann_whitney:
        return "Effect Size"
    if es_type == "glass":
        return "Glass' delta"
    if es_type == "hedges":
        return "Hedges' g"
    return "Cohen's d"


@jasp.analysis("TTestIndependentSamples")
def ttest_independent(data: jasp.Dataset, opts: TTestIndependentOptions) -> jasp.Report:
    """Classical Independent Samples T-Test emitting a pure neo-v2 ResultDocument."""
    report = jasp.Report()

    multiple_tests = (int(opts.student) + int(opts.welch) + int(opts.mann_whitney)) > 1
    stat_sym = None if (opts.mann_whitney and (opts.student or opts.welch)) else ("W" if opts.mann_whitney else "t")
    loc_label = "Location Parameter" if opts.mann_whitney else "Mean Difference"

    main_cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="var", label="", type="string", combineAbove=True),
        jasp.TableColumn(key="test", label="Test", type="string"),
        jasp.TableColumn(key="stat", label="Statistic" if multiple_tests else (stat_sym or "t"), type="number", symbol=stat_sym),
        jasp.TableColumn(key="df", label="df", type="number", symbol="df"),
        jasp.TableColumn(key="p", label="p", type="pvalue", symbol="p"),
    ]
    if opts.vovk_sellke:
        main_cols.append(jasp.TableColumn(key="vsmpr", label="VS-MPR", type="number"))
    if opts.mean_difference:
        main_cols.extend(
            [
                jasp.TableColumn(key="mean_diff", label=loc_label, type="number"),
                jasp.TableColumn(key="se_diff", label="SE Difference", type="number"),
            ]
        )
    if opts.mean_difference and opts.mean_difference_ci:
        ci_label = f"{int(round(opts.mean_difference_ci_level * 100))}% CI for {loc_label}"
        main_cols.extend(
            [
                jasp.TableColumn(key="ci_lo", label="Lower", overtitle=ci_label, type="number"),
                jasp.TableColumn(key="ci_hi", label="Upper", overtitle=ci_label, type="number"),
            ]
        )
    if opts.effect_size:
        es_lbl = _effect_size_label(opts.effect_size_type, opts.mann_whitney)
        main_cols.extend(
            [
                jasp.TableColumn(key="effect_size", label=es_lbl, type="number"),
                jasp.TableColumn(key="se_effect", label="SE Effect Size", type="number"),
            ]
        )
        if opts.effect_size_ci:
            es_ci_lbl = f"{int(round(opts.effect_size_ci_level * 100))}% CI for {es_lbl}"
            main_cols.extend(
                [
                    jasp.TableColumn(key="es_ci_lo", label="Lower", overtitle=es_ci_lbl, type="number"),
                    jasp.TableColumn(key="es_ci_hi", label="Upper", overtitle=es_ci_lbl, type="number"),
                ]
            )

    if not opts.dependent or not opts.group:
        report.table(
            "ttest_main",
            "Independent Samples T-Test",
            columns=main_cols,
            rows=[],
        )
        report.callout(
            "setup_hint",
            "Select at least one dependent variable and a grouping variable with 2 levels to run the analysis.",
            level="info",
            title="Waiting for variables",
        )
        return report

    use_listwise = opts.na_action == "listwise" and len(opts.dependent) > 1
    listwise_vars = sorted(set(opts.dependent)) if use_listwise else None
    full_sub = data.select([*opts.dependent, opts.group]) if use_listwise else None

    disp_group = data.display_name(opts.group)
    raw_full = data.select([opts.group]).to_polars()
    group_levels = ordered_group_levels(raw_full, opts.group)
    if len(group_levels) != 2:
        labels = [lbl for _, lbl in group_levels]
        raise jasp.OptionValidationError(
            f"Grouping variable '{disp_group}' must have exactly 2 levels (found {len(group_levels)}: {labels})",
            option="group",
            variable=disp_group,
            code="min_levels" if len(group_levels) < 2 else "max_levels",
        )
    (raw_l1, g1_lbl), (raw_l2, g2_lbl) = group_levels

    requested_test_names: list[str] = []
    if opts.student:
        requested_test_names.append("Student")
    if opts.welch:
        requested_test_names.append("Welch")
    if opts.mann_whitney:
        requested_test_names.append("Mann-Whitney")
    if not requested_test_names:
        requested_test_names.append("Welch")

    main_rows: list[dict[str, Any]] = []
    main_footnotes: list[jasp.Footnote] = []
    norm_rows: list[dict[str, Any]] = []
    norm_footnotes: list[jasp.Footnote] = [
        jasp.Footnote(
            id="fn_sw",
            text="Significant results suggest a deviation from normality.",
        )
    ]
    eq_rows: list[dict[str, Any]] = []
    eq_footnotes: list[jasp.Footnote] = []
    desc_rows: list[dict[str, Any]] = []
    splits: list[GroupSplit] = []

    def _nan_main_row(disp_v: str, t_name: str) -> dict[str, Any]:
        r: dict[str, Any] = {
            "var": disp_v,
            "test": t_name,
            "stat": float("nan"),
            "df": None if t_name == "Mann-Whitney" else float("nan"),
            "p": float("nan"),
        }
        if opts.vovk_sellke:
            r["vsmpr"] = float("nan")
        if opts.mean_difference:
            r["mean_diff"] = float("nan")
            r["se_diff"] = float("nan")
            if opts.mean_difference_ci:
                r["ci_lo"] = None
                r["ci_hi"] = None
        if opts.effect_size:
            r["effect_size"] = float("nan")
            r["se_effect"] = float("nan")
            if opts.effect_size_ci:
                r["es_ci_lo"] = None
                r["es_ci_hi"] = None
        return r

    def _per_var_error(v_sub: jasp.DatasetView, v_name: str, disp_v: str) -> tuple[GroupSplit | None, str | None]:
        raw_v = v_sub.to_polars()
        check_cols = listwise_vars if listwise_vars else [v_name]
        df_non_null_g = raw_v.filter(pl.col(opts.group).is_not_null())
        for chk in check_cols:
            if df_non_null_g.filter(pl.col(chk).cast(pl.Float64).is_infinite()).height > 0:
                bad_disp = data.display_name(chk)
                return None, f"Infinity found in '{bad_disp}'."
        try:
            sp = extract_group_summary(v_sub, v_name, opts.group, listwise_vars)
        except ValueError as exc:
            msg = str(exc)
            if "observations" in msg:
                return None, f"Number of observations is < 2 in '{disp_v}' after grouping on '{disp_group}'."
            return None, msg
        if (opts.student or opts.welch) and sp.sd1 == 0.0 and sp.sd2 == 0.0:
            return None, f"The variance in '{disp_v}' is equal to 0 after grouping on '{disp_group}'."
        return sp, None

    auto_levene_check = opts.student and not opts.welch and not opts.mann_whitney

    for var in opts.dependent:
        disp_var = data.display_name(var)
        var_sub = full_sub if full_sub is not None else data.select([var, opts.group])
        split, var_err = _per_var_error(var_sub, var, disp_var)

        if var_err is not None or split is None:
            for t_name in requested_test_names:
                row_idx = len(main_rows)
                main_rows.append(_nan_main_row(disp_var, t_name))
                main_footnotes.append(
                    jasp.Footnote(
                        id=f"fn_err_{var}_{t_name}",
                        text=var_err or f"Unable to run test for '{disp_var}'.",
                        target=jasp.FootnoteTarget(row=row_idx, col="stat"),
                    )
                )
            if opts.normality_test:
                norm_idx = len(norm_rows)
                norm_rows.append({"var": disp_var, "W": float("nan"), "p": float("nan")})
                norm_footnotes.append(
                    jasp.Footnote(
                        id=f"fn_sw_err_{var}",
                        text=var_err or f"Unable to run normality test for '{disp_var}'.",
                        target=jasp.FootnoteTarget(row=norm_idx, col="W"),
                    )
                )
            if opts.equality_of_variances:
                eq_idx = len(eq_rows)
                eq_rows.append(
                    {
                        "var": disp_var,
                        "F": float("nan"),
                        "df1": None,
                        "df2": None,
                        "p": float("nan"),
                    }
                )
                eq_footnotes.append(
                    jasp.Footnote(
                        id=f"fn_eq_err_{var}",
                        text=var_err or f"Unable to test equality of variances for '{disp_var}'.",
                        target=jasp.FootnoteTarget(row=eq_idx, col="F"),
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
                    m_g = float(np.mean(vals)) if n_g > 0 else float("nan")
                    sd_g = float(np.std(vals, ddof=1)) if n_g >= 2 else float("nan")
                    se_g = sd_g / math.sqrt(n_g) if (n_g >= 2 and math.isfinite(sd_g)) else float("nan")
                    cv_g = sd_g / m_g if (math.isfinite(sd_g) and m_g != 0.0) else float("nan")
                    drow: dict[str, Any] = {
                        "var": disp_var,
                        "group": lvl_lbl,
                        "n": n_g,
                        "mean": m_g,
                        "sd": sd_g,
                        "se": se_g,
                        "cv": cv_g,
                    }
                    if opts.mann_whitney:
                        drow["mean_rank"] = float("nan")
                        drow["sum_rank"] = float("nan")
                    desc_rows.append(drow)
            continue

        splits.append(split)

        if opts.normality_test:
            norm_idx = len(norm_rows)
            nrows = fit_normality_two_groups(var_sub, var, opts.group, listwise_vars)
            nr = dict(nrows[0])
            nr["var"] = disp_var
            norm_rows.append(nr)
            if not math.isfinite(nr["W"]):
                n_tot = split.n1 + split.n2
                if n_tot < 3 or n_tot > 5000:
                    sw_msg = f"Number of observations is < 3 or > 5000 in {disp_var}"
                else:
                    sw_msg = f"The variance in {disp_var} is equal to 0 after grouping on {disp_group}"
                norm_footnotes.append(
                    jasp.Footnote(
                        id=f"fn_sw_{var}",
                        text=sw_msg,
                        target=jasp.FootnoteTarget(row=norm_idx, col="W"),
                    )
                )

        eq_res = (
            fit_equality_of_variances(
                var_sub, var, opts.group, opts.equality_of_variances_type, listwise_vars
            )
            if (opts.equality_of_variances or auto_levene_check)
            else None
        )
        if opts.equality_of_variances and eq_res is not None:
            eq_rows.append({"var": disp_var, **eq_res})

        tests_to_run: list[TTestStat] = []
        if opts.student:
            tests_to_run.append(
                fit_student_ttest(
                    split,
                    opts.alternative,
                    opts.effect_size_type,
                    opts.mean_difference_ci_level,
                    opts.effect_size_ci_level,
                )
            )
        if opts.welch:
            tests_to_run.append(
                fit_welch_ttest(
                    split,
                    opts.alternative,
                    opts.effect_size_type,
                    opts.mean_difference_ci_level,
                    opts.effect_size_ci_level,
                )
            )
        if opts.mann_whitney:
            mw_res = fit_mann_whitney(
                var_sub,
                var,
                opts.group,
                opts.alternative,
                opts.mean_difference_ci_level,
                listwise_vars,
            )
            _, rb_lo, rb_hi = rank_biserial_se_and_ci(
                mw_res.cohen_d,
                split.n1,
                split.n2,
                opts.effect_size_ci_level,
                opts.alternative,
            )
            tests_to_run.append(
                mw_res.model_copy(update={"es_ci_lo": rb_lo, "es_ci_hi": rb_hi})
            )

        for t_res in tests_to_run:
            row_idx = len(main_rows)
            row: dict[str, Any] = {
                "var": disp_var,
                "test": t_res.test,
                "stat": t_res.stat,
                "df": t_res.df,
                "p": t_res.p,
            }
            if opts.vovk_sellke:
                row["vsmpr"] = vovk_sellke_mpr(t_res.p)
            if opts.mean_difference:
                row["mean_diff"] = t_res.mean_diff
                row["se_diff"] = t_res.se_diff
                if opts.mean_difference_ci:
                    row["ci_lo"] = t_res.ci_lo
                    row["ci_hi"] = t_res.ci_hi
            if opts.effect_size:
                row["effect_size"] = t_res.cohen_d
                row["se_effect"] = t_res.se_effect
                if opts.effect_size_ci:
                    row["es_ci_lo"] = t_res.es_ci_lo
                    row["es_ci_hi"] = t_res.es_ci_hi
            main_rows.append(row)

            if (
                auto_levene_check
                and t_res.test == "Student"
                and eq_res is not None
                and math.isfinite(eq_res["p"])
                and eq_res["p"] < 0.05
            ):
                eq_name = "Levene's" if opts.equality_of_variances_type == "levene" else "Brown-Forsythe"
                main_footnotes.append(
                    jasp.Footnote(
                        id=f"fn_levene_{var}" if opts.equality_of_variances_type == "levene" else f"fn_bf_{var}",
                        text=f"{eq_name} test is significant (p < .05), suggesting a violation of the equal variance assumption.",
                        target=jasp.FootnoteTarget(row=row_idx, col="p"),
                    )
                )

        if opts.descriptives:
            cv1 = split.sd1 / split.mean1 if split.mean1 != 0 else float("nan")
            cv2 = split.sd2 / split.mean2 if split.mean2 != 0 else float("nan")
            row1: dict[str, Any] = {
                "var": disp_var,
                "group": split.level1,
                "n": split.n1,
                "mean": split.mean1,
                "sd": split.sd1,
                "se": split.se1,
                "cv": cv1,
            }
            row2: dict[str, Any] = {
                "var": disp_var,
                "group": split.level2,
                "n": split.n2,
                "mean": split.mean2,
                "sd": split.sd2,
                "se": split.se2,
                "cv": cv2,
            }
            if opts.mann_whitney:
                rk = compute_group_ranks(var_sub, var, opts.group, listwise_vars)
                row1["mean_rank"] = rk["mean_rank1"]
                row1["sum_rank"] = rk["sum_rank1"]
                row2["mean_rank"] = rk["mean_rank2"]
                row2["sum_rank"] = rk["sum_rank2"]
            desc_rows.extend([row1, row2])

    if opts.alternative == "greater":
        main_footnotes.append(
            jasp.Footnote(
                id="fn_alt",
                text=f"For all tests, the alternative hypothesis specifies that group {g1_lbl} is greater than group {g2_lbl}.",
            )
        )
    elif opts.alternative == "less":
        main_footnotes.append(
            jasp.Footnote(
                id="fn_alt",
                text=f"For all tests, the alternative hypothesis specifies that group {g1_lbl} is less than group {g2_lbl}.",
            )
        )
    else:
        main_footnotes.append(
            jasp.Footnote(
                id="fn_grp",
                text=f"Group 1: {g1_lbl}, Group 2: {g2_lbl}.",
            )
        )
    if opts.effect_size and opts.effect_size_type == "glass" and (opts.student or opts.welch):
        main_footnotes.append(
            jasp.Footnote(
                id="fn_glass",
                text=f"Glass' delta uses the standard deviation of group {g2_lbl} of variable {disp_group}.",
            )
        )
    if opts.mann_whitney and opts.mean_difference:
        main_footnotes.append(
            jasp.Footnote(
                id="fn_hl",
                text="For the Mann-Whitney test, location parameter is given by the Hodges-Lehmann estimate.",
            )
        )
    if opts.mann_whitney and opts.effect_size:
        main_footnotes.append(
            jasp.Footnote(
                id="fn_rb",
                text="For the Mann-Whitney test, effect size is given by the rank biserial correlation.",
            )
        )
    if opts.vovk_sellke:
        main_footnotes.append(
            jasp.Footnote(
                id="fn_vsmpr",
                text="Vovk-Sellke Maximum p-Ratio: Based on the p-value, the maximum possible odds in favor of H₁ over H₀ equals 1/(-e p log(p)) for p ≤ .37 (Sellke, Bayarri, & Berger, 2001).",
            )
        )

    report.table(
        "ttest_main",
        "Independent Samples T-Test",
        columns=main_cols,
        rows=main_rows,
        footnotes=main_footnotes,
    )

    if opts.normality_test:
        report.table(
            "assumptions/normality",
            "Test of Normality (Shapiro-Wilk)",
            columns=[
                jasp.TableColumn(key="var", label="Residuals", type="string"),
                jasp.TableColumn(key="W", label="W", type="number", symbol="W"),
                jasp.TableColumn(key="p", label="p", type="pvalue", symbol="p"),
            ],
            rows=norm_rows,
            footnotes=norm_footnotes,
        )

    if opts.equality_of_variances:
        eq_title = (
            "Test of Equality of Variances (Levene's)"
            if opts.equality_of_variances_type == "levene"
            else "Test of Equality of Variances (Brown-Forsythe)"
        )
        report.table(
            "assumptions/equality_of_variances",
            eq_title,
            columns=[
                jasp.TableColumn(key="var", label="", type="string"),
                jasp.TableColumn(key="F", label="F", type="number", symbol="F"),
                jasp.TableColumn(key="df1", label="df₁", type="int"),
                jasp.TableColumn(key="df2", label="df₂", type="int"),
                jasp.TableColumn(key="p", label="p", type="pvalue", symbol="p"),
            ],
            rows=eq_rows,
            footnotes=eq_footnotes,
        )

    if opts.descriptives:
        desc_cols = [
            jasp.TableColumn(key="var", label="", type="string", combineAbove=True),
            jasp.TableColumn(key="group", label="Group", type="string"),
            jasp.TableColumn(key="n", label="N", type="int"),
            jasp.TableColumn(key="mean", label="Mean", type="number"),
            jasp.TableColumn(key="sd", label="SD", type="number"),
            jasp.TableColumn(key="se", label="SE", type="number"),
            jasp.TableColumn(key="cv", label="Coefficient of variation", type="number"),
        ]
        if opts.mann_whitney:
            desc_cols.extend(
                [
                    jasp.TableColumn(key="mean_rank", label="Mean Rank", type="number"),
                    jasp.TableColumn(key="sum_rank", label="Sum Rank", type="number"),
                ]
            )
        report.table(
            "descriptives",
            "Group Descriptives",
            columns=desc_cols,
            rows=desc_rows,
        )

    if opts.descriptives_plot:
        for split in splits:
            disp_var = data.display_name(split.var)
            chart = _descriptives_chart(
                split,
                opts.descriptives_plot_ci_level,
                group_label=disp_group,
                value_label=disp_var,
            )
            report.plot(
                f"plots/descriptives/{split.var}",
                f"Descriptives Plot — {disp_var}",
                chart,
                width=420,
                height=300,
            )

    if opts.bar_plot:
        for split in splits:
            disp_var = data.display_name(split.var)
            chart = _bar_chart(
                split,
                opts.bar_plot_error_type,
                opts.bar_plot_ci_level,
                opts.bar_plot_y_axis_fixed_to_zero,
                group_label=disp_group,
                value_label=disp_var,
            )
            report.plot(
                f"plots/bar/{split.var}",
                f"Bar Plot — {disp_var}",
                chart,
                width=420,
                height=300,
            )

    if opts.qq_plot:
        sub = full_sub if full_sub is not None else data.select([*opts.dependent, opts.group])
        lw_cols = list(opts.dependent) if use_listwise else None
        raw_qq: pl.DataFrame | None = None
        for split in splits:
            disp_var = data.display_name(split.var)
            with report.optional(f"plots/qq/{split.var}", title=f"Q-Q Plot — {disp_var}"):
                if raw_qq is None:
                    raw_qq = load_qq_indexed_frame(sub, lw_cols)
                pts_df = (
                    raw_qq.select(["_row_id", split.group_col, split.var])
                    .drop_nulls()
                    .filter(pl.col(split.var).cast(pl.Float64).is_finite())
                )
                g_str = pts_df.get_column(split.group_col).cast(pl.String).to_list()
                vals = pts_df.get_column(split.var).cast(pl.Float64).to_numpy()
                rids = pts_df.get_column("_row_id").to_list()
                resid = np.array(
                    [v - (split.mean1 if g == split.level1 else split.mean2) for v, g in zip(vals.tolist(), g_str)],
                    dtype=np.float64,
                )
                report.plot(
                    f"plots/qq/{split.var}",
                    f"Q-Q Plot — {disp_var}",
                    jg.qq_plot(resid, row_ids=rids, ci_level=opts.qq_plot_ci_level if opts.qq_plot_ci else None, width=440, height=320),
                    width=440,
                    height=320,
                )

    if opts.raincloud_plot:
        sub = full_sub if full_sub is not None else data.select([*opts.dependent, opts.group])
        lw_cols = list(opts.dependent) if use_listwise else None
        raw_rc: pl.DataFrame | None = None
        for split in splits:
            disp_var = data.display_name(split.var)
            with report.optional(f"plots/raincloud/{split.var}", title=f"Raincloud Plot — {disp_var}"):
                if raw_rc is None:
                    raw_rc = load_raincloud_indexed_frame(sub, lw_cols)
                pts_df = (
                    raw_rc.select(["_row_id", split.group_col, split.var])
                    .drop_nulls()
                    .filter(pl.col(split.var).cast(pl.Float64).is_finite())
                )
                chart = jg.raincloud(
                    [str(g) for g in pts_df.get_column(split.group_col).to_list()],
                    pts_df.get_column(split.var).cast(pl.Float64).to_numpy(),
                    row_ids=pts_df.get_column("_row_id").to_list(),
                    group_label=disp_group,
                    value_label=disp_var,
                    horizontal=opts.raincloud_horizontal,
                    width=480,
                    height=320,
                )
                report.plot(
                    f"plots/raincloud/{split.var}",
                    f"Raincloud Plot — {disp_var}",
                    chart,
                    width=480,
                    height=320,
                )

    tests_run = [
        name
        for enabled, name in (
            (opts.student, "Student"),
            (opts.welch, "Welch"),
            (opts.mann_whitney, "Mann-Whitney"),
        )
        if enabled
    ]
    summary_data: dict[str, Any] = {
        "dependentVariables": [data.display_name(v) for v in opts.dependent],
        "groupingVariable": disp_group,
        "groupLevels": [g1_lbl, g2_lbl],
        "alternative": opts.alternative,
        "testsRun": tests_run,
    }
    if opts.normality_test:
        norm_p_values = {str(r["var"]): r["p"] for r in norm_rows}
        summary_data["normalityPValues"] = norm_p_values
        summary_data["normalityViolated"] = any(
            isinstance(r["p"], (int, float))
            and math.isfinite(float(r["p"]))
            and float(r["p"]) < 0.05
            for r in norm_rows
        )
    if opts.equality_of_variances:
        eq_p_values = {str(r["var"]): r["p"] for r in eq_rows}
        summary_data["equalityTestType"] = opts.equality_of_variances_type
        summary_data["equalityPValues"] = eq_p_values
        summary_data["equalityViolated"] = any(
            isinstance(r["p"], (int, float))
            and math.isfinite(float(r["p"]))
            and float(r["p"]) < 0.05
            for r in eq_rows
        )
    report.data("summary", summary_data, title="Analysis Summary")

    return report
