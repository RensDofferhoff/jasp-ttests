"""Classical One-Sample T-Test implemented with jasp-sdk + jasp-graphs + Polars + SciPy."""

from __future__ import annotations

import math
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

import jasp
import jasp_graphs as jg

from ._common import (
    Alternative,
    NaAction,
    apply_aliases,
    coerce_str_list,
    cohen_d_se_approx,
    hodges_lehmann_one_sample,
    load_qq_indexed_frame,
    load_raincloud_indexed_frame,
    noncentral_t_ci_for_d,
    normalize_alternative,
    normalize_ci_level,
    rank_biserial_se_and_ci,
    shapiro_wilk_safe,
    t_ci,
    vovk_sellke_mpr,
    wilcoxon_signed_rank_test,
    z_ci,
)


class TTestOneSampleOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    dependent: list[str] = Field(default_factory=list)
    test_value: float = Field(default=0.0, alias="testValue")
    student: bool = True
    wilcoxon: bool = False
    z_test: bool = Field(default=False, alias="zTest")
    z_test_sd: float = Field(default=1.0, gt=0.0, alias="zTestSd")
    alternative: Alternative = "two-sided"
    mean_difference: bool = Field(default=False, alias="meanDifference")
    mean_difference_ci: bool = Field(default=False, alias="meanDifferenceCi")
    mean_difference_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="meanDifferenceCiLevel")
    effect_size: bool = Field(default=False, alias="effectSize")
    effect_size_ci: bool = Field(default=False, alias="effectSizeCi")
    effect_size_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="effectSizeCiLevel")
    vovk_sellke: bool = Field(default=False, alias="vovkSellke")
    normality_test: bool = Field(default=False, alias="normalityTest")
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
    na_action: NaAction = Field(default="perVariable", alias="naAction")

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml_options(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = apply_aliases(
            data,
            {
                "testValue": "test_value",
                "zTest": "z_test",
                "zTestSd": "z_test_sd",
                "meanDifference": "mean_difference",
                "meanDifferenceCi": "mean_difference_ci",
                "meanDifferenceCiLevel": "mean_difference_ci_level",
                "effectSize": "effect_size",
                "effectSizeCi": "effect_size_ci",
                "effectSizeCiLevel": "effect_size_ci_level",
                "vovkSellke": "vovk_sellke",
                "normalityTest": "normality_test",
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
        if "alternative" in out:
            out["alternative"] = normalize_alternative(out["alternative"])
        for ci_key in (
            "mean_difference_ci_level",
            "effect_size_ci_level",
            "qq_plot_ci_level",
            "descriptives_plot_ci_level",
            "bar_plot_ci_level",
        ):
            if ci_key in out:
                out[ci_key] = normalize_ci_level(out[ci_key])
        return out


class OneSampleSummary(BaseModel):
    var: str
    n: int
    mean: float
    sd: float
    se: float


class OneSampleStat(BaseModel):
    test: str
    stat: float
    z: float | None = None
    df: float | None = None
    p: float
    location: float
    se_diff: float
    ci_lo: float | None = None
    ci_hi: float | None = None
    effect_size: float | None = None
    se_effect: float | None = None
    es_ci_lo: float | None = None
    es_ci_hi: float | None = None


class OneSampleNormality(BaseModel):
    var: str
    w: float
    p: float


def extract_one_sample_array(
    sub: jasp.DatasetView,
    var: str,
    *,
    listwise_vars: list[str] | None = None,
) -> tuple[OneSampleSummary, np.ndarray]:
    """Extract clean finite 1D float64 array and summary stats for `var`."""
    raw = sub.to_polars()
    if listwise_vars:
        df = raw.select(listwise_vars).drop_nulls()
        for col in listwise_vars:
            if df.filter(pl.col(col).cast(pl.Float64).is_infinite()).height > 0:
                raise ValueError(f"Infinity found in '{col}'.")
        x = df.get_column(var).cast(pl.Float64).to_numpy()
    else:
        x = raw.get_column(var).drop_nulls().cast(pl.Float64).to_numpy()
        if np.any(np.isinf(x)):
            raise ValueError(f"Infinity found in '{var}'.")

    n = len(x)
    if n < 2:
        raise ValueError(
            f"Variable '{var}' requires at least 2 finite observations (got {n})."
        )
    sd = float(np.std(x, ddof=1))
    summary = OneSampleSummary(
        var=var,
        n=n,
        mean=float(np.mean(x)),
        sd=sd,
        se=sd / math.sqrt(n),
    )
    return summary, x


@jasp.step
def extract_one_sample_summary(
    sub: jasp.DatasetView,
    var: str,
    listwise_vars: list[str] | None = None,
) -> OneSampleSummary:
    summary, _ = extract_one_sample_array(sub, var, listwise_vars=listwise_vars)
    return summary


@jasp.step
def fit_one_sample_student(
    summary: OneSampleSummary,
    test_value: float,
    alternative: Alternative,
    ci_level: float = 0.95,
    effect_size_ci_level: float = 0.95,
) -> OneSampleStat:
    diff = summary.mean - test_value
    df = float(summary.n - 1)
    if summary.se == 0.0:
        t_stat = 0.0 if diff == 0.0 else math.copysign(float("inf"), diff)
        p_val = 1.0 if diff == 0.0 else 0.0
    else:
        t_stat = diff / summary.se
        if alternative == "greater":
            p_val = float(stats.t.sf(t_stat, df))
        elif alternative == "less":
            p_val = float(stats.t.cdf(t_stat, df))
        else:
            p_val = float(2.0 * stats.t.sf(abs(t_stat), df))

    ci_lo, ci_hi = t_ci(diff, summary.se, df, ci_level, alternative)
    d = (diff / summary.sd) if summary.sd > 0.0 else float("nan")
    se_es = cohen_d_se_approx(d, summary.n, None)
    es_lo, es_hi = noncentral_t_ci_for_d(
        t_stat, df, 1.0 / math.sqrt(summary.n), effect_size_ci_level, alternative
    )

    return OneSampleStat(
        test="Student",
        stat=t_stat,
        df=df,
        p=p_val,
        location=diff,
        se_diff=summary.se,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        effect_size=d,
        se_effect=se_es,
        es_ci_lo=es_lo,
        es_ci_hi=es_hi,
    )


@jasp.step
def fit_one_sample_z(
    summary: OneSampleSummary,
    test_value: float,
    z_test_sd: float,
    alternative: Alternative,
    ci_level: float = 0.95,
    effect_size_ci_level: float = 0.95,
) -> OneSampleStat:
    diff = summary.mean - test_value
    se_z = z_test_sd / math.sqrt(summary.n)
    z_stat = diff / se_z
    if alternative == "greater":
        p_val = float(stats.norm.sf(z_stat))
    elif alternative == "less":
        p_val = float(stats.norm.cdf(z_stat))
    else:
        p_val = float(2.0 * stats.norm.sf(abs(z_stat)))

    ci_lo, ci_hi = z_ci(diff, se_z, ci_level, alternative)
    d = diff / z_test_sd
    se_es = math.sqrt(1.0 / summary.n + (d * d) / (2.0 * summary.n))
    es_lo, es_hi = z_ci(d, 1.0 / math.sqrt(summary.n), effect_size_ci_level, alternative)

    return OneSampleStat(
        test="Z",
        stat=z_stat,
        df=None,
        p=p_val,
        location=diff,
        se_diff=se_z,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        effect_size=d,
        se_effect=se_es,
        es_ci_lo=es_lo,
        es_ci_hi=es_hi,
    )


@jasp.step
def fit_one_sample_wilcoxon(
    sub: jasp.DatasetView,
    var: str,
    test_value: float,
    alternative: Alternative,
    ci_level: float = 0.95,
    effect_size_ci_level: float = 0.95,
    listwise_vars: list[str] | None = None,
) -> OneSampleStat:
    _, x = extract_one_sample_array(sub, var, listwise_vars=listwise_vars)
    diff = x - test_value
    wk = wilcoxon_signed_rank_test(
        diff,
        ci_level,
        alternative,
        effect_size_ci_level=effect_size_ci_level,
        mask_degenerate_es_ci=True,
    )
    return OneSampleStat(
        test="Wilcoxon",
        stat=float(wk["v_stat"]),
        z=float(wk["z_stat"]),
        df=None,
        p=float(wk["p"]),
        location=float(wk["hl"]),
        se_diff=float("nan"),
        ci_lo=wk["ci_lo"],
        ci_hi=wk["ci_hi"],
        effect_size=float(wk["r_rb"]),
        se_effect=float(wk["effect_size_se"]),
        es_ci_lo=wk["ci_r_lo"],
        es_ci_hi=wk["ci_r_hi"],
    )


@jasp.step
def test_one_sample_normality(
    sub: jasp.DatasetView,
    var: str,
    listwise_vars: list[str] | None = None,
) -> OneSampleNormality:
    _, x = extract_one_sample_array(sub, var, listwise_vars=listwise_vars)
    w, p = shapiro_wilk_safe(x)
    return OneSampleNormality(var=var, w=w, p=p)


def _one_sample_descriptives_chart(
    summary: OneSampleSummary,
    test_value: float,
    ci_level: float,
    *,
    disp_var: str | None = None,
) -> alt.LayerChart:
    lbl_var = disp_var or summary.var
    crit = float(stats.t.ppf(0.5 + 0.5 * ci_level, df=max(summary.n - 1, 1)))
    half = crit * summary.se
    ci_pct = int(round(ci_level * 100))
    base = jg.descriptives_interval(
        groups=[lbl_var],
        estimates=[summary.mean],
        ci_lower=[summary.mean - half],
        ci_upper=[summary.mean + half],
        group_label="",
        value_label=lbl_var,
        interval_label=f"{ci_pct}% CI",
        connect_groups=False,
        width=400,
        height=300,
    )
    ref_df = pl.DataFrame({"y": [float(test_value)], "label": [f"Test value = {test_value:g}"]})
    ref_rule = (
        alt.Chart(ref_df)
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.5, opacity=0.75)
        .encode(
            y="y:Q",
            tooltip=[alt.Tooltip("label:N", title="Reference")],
        )
    )
    return alt.layer(base, ref_rule).properties(width=400, height=300)


def _one_sample_bar_chart(
    summary: OneSampleSummary,
    error_type: Literal["ci", "se"],
    ci_level: float,
    fix_zero: bool,
    *,
    test_value: float = 0.0,
    disp_var: str | None = None,
) -> Any:
    lbl_var = disp_var or summary.var
    if error_type == "se":
        half = summary.se
        lbl = "± SE"
    else:
        crit = float(stats.t.ppf(0.5 + 0.5 * ci_level, df=max(summary.n - 1, 1)))
        half = crit * summary.se
        lbl = f"{int(round(ci_level * 100))}% CI"
    base = jg.bar_plot(
        groups=[lbl_var],
        estimates=[summary.mean],
        ci_lower=[summary.mean - half],
        ci_upper=[summary.mean + half],
        group_label="",
        value_label=lbl_var,
        interval_label=lbl,
        fix_zero=fix_zero,
        width=400,
        height=300,
    )
    ref_df = pl.DataFrame({"y": [float(test_value)], "label": [f"Test value = {test_value:g}"]})
    ref_rule = (
        alt.Chart(ref_df)
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.5, opacity=0.75)
        .encode(
            y="y:Q",
            tooltip=[alt.Tooltip("label:N", title="Reference")],
        )
    )
    return alt.layer(base, ref_rule).properties(width=400, height=300)


@jasp.analysis("TTestOneSample")
def ttest_one_sample(data: jasp.Dataset, opts: TTestOneSampleOptions) -> jasp.Report:
    """Classical One-Sample T-Test (Student, Wilcoxon signed-rank, Z-test, assumptions, and plots)."""
    report = jasp.Report()

    active_tests = int(opts.student) + int(opts.wilcoxon) + int(opts.z_test)
    multiple_tests = active_tests > 1
    wilcox_only = opts.wilcoxon and not opts.student and not opts.z_test
    z_only = opts.z_test and not opts.student and not opts.wilcoxon

    if multiple_tests:
        stat_label = "Statistic"
        loc_label = "Location Parameter"
        es_label = "Effect Size"
    elif wilcox_only:
        stat_label = "W"
        loc_label = "Hodges-Lehmann Estimate"
        es_label = "Rank-Biserial Correlation"
    elif z_only:
        stat_label = "Z"
        loc_label = "Mean Difference"
        es_label = "Cohen's d"
    else:
        stat_label = "t"
        loc_label = "Mean Difference"
        es_label = "Cohen's d"

    main_cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="var", label="", type="string", combineAbove=True),
    ]
    if multiple_tests:
        main_cols.append(jasp.TableColumn(key="test", label="Test", type="string"))
    main_cols.append(jasp.TableColumn(key="stat", label=stat_label, type="number"))
    if opts.student:
        main_cols.append(jasp.TableColumn(key="df", label="df", type="number", symbol="df"))
    main_cols.append(jasp.TableColumn(key="p", label="p", type="pvalue", symbol="p"))
    if opts.vovk_sellke:
        main_cols.append(jasp.TableColumn(key="vsmpr", label="VS-MPR†", type="number"))
    if opts.mean_difference:
        main_cols.append(jasp.TableColumn(key="location", label=loc_label, type="number"))
        if opts.student or opts.z_test:
            main_cols.append(jasp.TableColumn(key="se_diff", label="SE Difference", type="number"))
        if opts.mean_difference_ci:
            ci_pct = int(round(opts.mean_difference_ci_level * 100))
            over = f"{ci_pct}% CI for {loc_label}"
            main_cols.append(jasp.TableColumn(key="ci_lo", label="Lower", type="number", overtitle=over))
            main_cols.append(jasp.TableColumn(key="ci_hi", label="Upper", type="number", overtitle=over))
    if opts.effect_size:
        main_cols.append(jasp.TableColumn(key="effect_size", label=es_label, type="number"))
        main_cols.append(jasp.TableColumn(key="se_effect", label=f"SE {es_label}", type="number"))
        if opts.effect_size_ci:
            es_pct = int(round(opts.effect_size_ci_level * 100))
            over = f"{es_pct}% CI for {es_label}"
            main_cols.append(jasp.TableColumn(key="es_ci_lo", label="Lower", type="number", overtitle=over))
            main_cols.append(jasp.TableColumn(key="es_ci_hi", label="Upper", type="number", overtitle=over))

    if not opts.dependent or active_tests == 0:
        report.table("ttest_main", "One Sample T-Test", columns=main_cols, rows=[])
        report.callout(
            "setup_hint",
            "Select at least one dependent variable and one test to run the analysis.",
            level="info",
            title="Waiting for variables",
        )
        return report

    use_listwise = opts.na_action == "listwise" and len(opts.dependent) > 1
    listwise_vars = list(opts.dependent) if use_listwise else None
    full_sub = data.select(opts.dependent) if use_listwise else None

    main_rows: list[dict[str, Any]] = []
    footnotes: list[jasp.Footnote] = []
    norm_rows: list[dict[str, Any]] = []
    norm_footnotes: list[jasp.Footnote] = [
        jasp.Footnote(
            id="fn_sw",
            text="Significant results suggest a deviation from normality.",
        )
    ]
    desc_rows: list[dict[str, Any]] = []
    summaries: list[OneSampleSummary] = []

    requested_tests = [
        name
        for flag, name in (
            (opts.student, "Student"),
            (opts.wilcoxon, "Wilcoxon"),
            (opts.z_test, "Z"),
        )
        if flag
    ]

    def _nan_os_row(disp_v: str, t_name: str) -> dict[str, Any]:
        r: dict[str, Any] = {
            "var": disp_v,
            "stat": float("nan"),
            "p": float("nan"),
        }
        if multiple_tests:
            r["test"] = t_name
        if opts.student:
            r["df"] = None if t_name != "Student" else float("nan")
        if opts.vovk_sellke:
            r["vsmpr"] = float("nan")
        if opts.mean_difference:
            r["location"] = float("nan")
            if opts.student or opts.z_test:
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

    for var in opts.dependent:
        disp_var = data.display_name(var)
        var_sub = full_sub if full_sub is not None else data.select([var])

        raw_v = var_sub.to_polars()
        has_inf = False
        if listwise_vars:
            df_nn = raw_v.select(listwise_vars).drop_nulls()
            has_inf = any(
                df_nn.filter(pl.col(c).cast(pl.Float64).is_infinite()).height > 0
                for c in listwise_vars
            )
        else:
            has_inf = raw_v.get_column(var).drop_nulls().cast(pl.Float64).is_infinite().any()

        if has_inf:
            err_msg = f"Infinity found in '{disp_var}'."
            for t_name in requested_tests:
                ridx = len(main_rows)
                main_rows.append(_nan_os_row(disp_var, t_name))
                footnotes.append(
                    jasp.Footnote(
                        id=f"fn_inf_{var}_{t_name}",
                        text=err_msg,
                        target=jasp.FootnoteTarget(row=ridx, col="stat"),
                    )
                )
            if opts.normality_test:
                nidx = len(norm_rows)
                norm_rows.append({"var": disp_var, "W": float("nan"), "p": float("nan")})
                norm_footnotes.append(
                    jasp.Footnote(
                        id=f"fn_sw_inf_{var}",
                        text=err_msg,
                        target=jasp.FootnoteTarget(row=nidx, col="W"),
                    )
                )
            continue

        try:
            summary = extract_one_sample_summary(var_sub, var, listwise_vars)
        except ValueError:
            err_msg = f"Number of observations is < 2 in '{disp_var}'."
            for t_name in requested_tests:
                ridx = len(main_rows)
                main_rows.append(_nan_os_row(disp_var, t_name))
                footnotes.append(
                    jasp.Footnote(
                        id=f"fn_n_{var}_{t_name}",
                        text=err_msg,
                        target=jasp.FootnoteTarget(row=ridx, col="stat"),
                    )
                )
            if opts.normality_test:
                nidx = len(norm_rows)
                norm_rows.append({"var": disp_var, "W": float("nan"), "p": float("nan")})
                norm_footnotes.append(
                    jasp.Footnote(
                        id=f"fn_sw_n_{var}",
                        text=f"Number of observations is < 3 or > 5000 in {disp_var}.",
                        target=jasp.FootnoteTarget(row=nidx, col="W"),
                    )
                )
            if opts.descriptives:
                vals = var_sub.to_polars().get_column(var).drop_nulls().cast(pl.Float64).to_numpy()
                vals = vals[np.isfinite(vals)]
                n_v = len(vals)
                desc_rows.append(
                    {
                        "var": disp_var,
                        "n": n_v,
                        "mean": float(np.mean(vals)) if n_v >= 1 else float("nan"),
                        "sd": float("nan"),
                        "se": float("nan"),
                        "cv": float("nan"),
                    }
                )
            continue

        if (opts.student or opts.wilcoxon) and summary.sd == 0.0:
            err_msg = f"The variance in '{disp_var}' is equal to 0."
            for t_name in requested_tests:
                ridx = len(main_rows)
                main_rows.append(_nan_os_row(disp_var, t_name))
                footnotes.append(
                    jasp.Footnote(
                        id=f"fn_var_{var}_{t_name}",
                        text=err_msg,
                        target=jasp.FootnoteTarget(row=ridx, col="stat"),
                    )
                )
            if opts.normality_test:
                nidx = len(norm_rows)
                norm_rows.append({"var": disp_var, "W": float("nan"), "p": float("nan")})
                norm_footnotes.append(
                    jasp.Footnote(
                        id=f"fn_sw_var_{var}",
                        text=err_msg,
                        target=jasp.FootnoteTarget(row=nidx, col="W"),
                    )
                )
            if opts.descriptives:
                desc_rows.append(
                    {
                        "var": disp_var,
                        "n": summary.n,
                        "mean": summary.mean,
                        "sd": summary.sd,
                        "se": summary.se,
                        "cv": 0.0 if summary.mean != 0.0 else float("nan"),
                    }
                )
            continue

        summaries.append(summary)

        tests_out: list[OneSampleStat] = []
        if opts.student:
            tests_out.append(
                fit_one_sample_student(
                    summary,
                    opts.test_value,
                    opts.alternative,
                    opts.mean_difference_ci_level,
                    opts.effect_size_ci_level,
                )
            )
        if opts.wilcoxon:
            tests_out.append(
                fit_one_sample_wilcoxon(
                    var_sub,
                    var,
                    opts.test_value,
                    opts.alternative,
                    opts.mean_difference_ci_level,
                    opts.effect_size_ci_level,
                    listwise_vars,
                )
            )
        if opts.z_test:
            tests_out.append(
                fit_one_sample_z(
                    summary,
                    opts.test_value,
                    opts.z_test_sd,
                    opts.alternative,
                    opts.mean_difference_ci_level,
                    opts.effect_size_ci_level,
                )
            )

        for res in tests_out:
            row: dict[str, Any] = {
                "var": disp_var,
                "stat": res.stat,
                "p": res.p,
            }
            if multiple_tests:
                row["test"] = res.test
            if opts.student:
                row["df"] = res.df
            if opts.vovk_sellke:
                row["vsmpr"] = vovk_sellke_mpr(res.p)
            if opts.mean_difference:
                row["location"] = res.location
                if opts.student or opts.z_test:
                    row["se_diff"] = res.se_diff
                if opts.mean_difference_ci:
                    row["ci_lo"] = res.ci_lo
                    row["ci_hi"] = res.ci_hi
            if opts.effect_size:
                row["effect_size"] = res.effect_size
                row["se_effect"] = res.se_effect
                if opts.effect_size_ci:
                    row["es_ci_lo"] = res.es_ci_lo
                    row["es_ci_hi"] = res.es_ci_hi
            main_rows.append(row)

        if opts.normality_test:
            nidx = len(norm_rows)
            nr = test_one_sample_normality(var_sub, var, listwise_vars)
            norm_rows.append({"var": disp_var, "W": nr.w, "p": nr.p})
            if not math.isfinite(nr.w):
                sw_msg = (
                    f"Number of observations is < 3 or > 5000 in {disp_var}."
                    if (summary.n < 3 or summary.n > 5000)
                    else f"The variance in '{disp_var}' is equal to 0."
                )
                norm_footnotes.append(
                    jasp.Footnote(
                        id=f"fn_sw_{var}",
                        text=sw_msg,
                        target=jasp.FootnoteTarget(row=nidx, col="W"),
                    )
                )

        if opts.descriptives:
            desc_rows.append(
                {
                    "var": disp_var,
                    "n": summary.n,
                    "mean": summary.mean,
                    "sd": summary.sd,
                    "se": summary.se,
                    "cv": (summary.sd / summary.mean) if summary.mean != 0.0 else float("nan"),
                }
            )
    if opts.alternative == "greater":
        footnotes.append(
            jasp.Footnote(
                id="fn_alt",
                text=f"For all tests, the alternative hypothesis specifies that the mean is greater than {opts.test_value:g}.",
            )
        )
    elif opts.alternative == "less":
        footnotes.append(
            jasp.Footnote(
                id="fn_alt",
                text=f"For all tests, the alternative hypothesis specifies that the mean is less than {opts.test_value:g}.",
            )
        )
    elif opts.test_value != 0.0:
        footnotes.append(
            jasp.Footnote(
                id="fn_tv",
                text=f"For all tests, the alternative hypothesis specifies that the population mean differs from {opts.test_value:g}.",
            )
        )
    if opts.z_test:
        footnotes.append(
            jasp.Footnote(
                id="fn_zsd",
                text=f"For the Z test, the population standard deviation is assumed to be {opts.z_test_sd:g}.",
            )
        )
    if multiple_tests and opts.wilcoxon and opts.mean_difference:
        footnotes.append(
            jasp.Footnote(
                id="fn_hl",
                text="For the Student and Z tests, location parameter is given by mean difference. For the Wilcoxon test, location parameter is given by the Hodges-Lehmann estimate.",
            )
        )
    if multiple_tests and opts.wilcoxon and opts.effect_size:
        footnotes.append(
            jasp.Footnote(
                id="fn_rb",
                text="For the Student and Z tests, effect size is given by Cohen's d. For the Wilcoxon test, effect size is given by the matched rank biserial correlation.",
            )
        )
    if opts.vovk_sellke:
        footnotes.append(
            jasp.Footnote(
                id="fn_vsmpr",
                text="Vovk-Sellke Maximum p-Ratio: Based on the p-value, the maximum possible odds in favor of H₁ over H₀ equals 1/(-e p log(p)) for p ≤ .37 (Sellke, Bayarri, & Berger, 2001).",
            )
        )

    report.table(
        "ttest_main",
        "One Sample T-Test",
        columns=main_cols,
        rows=main_rows,
        footnotes=footnotes,
    )

    if opts.normality_test:
        report.table(
            "assumptions/normality",
            "Test of Normality (Shapiro-Wilk)",
            columns=[
                jasp.TableColumn(key="var", label="", type="string"),
                jasp.TableColumn(key="W", label="W", type="number", symbol="W"),
                jasp.TableColumn(key="p", label="p", type="pvalue", symbol="p"),
            ],
            rows=norm_rows,
            footnotes=norm_footnotes,
        )

    if opts.descriptives:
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
            ],
            rows=desc_rows,
        )

    if opts.descriptives_plot:
        for s in summaries:
            disp_var = data.display_name(s.var)
            report.plot(
                f"plots/descriptives/{s.var}",
                f"Descriptives Plot — {disp_var}",
                _one_sample_descriptives_chart(
                    s, opts.test_value, opts.descriptives_plot_ci_level, disp_var=disp_var
                ),
                width=400,
                height=300,
            )

    if opts.bar_plot:
        for s in summaries:
            disp_var = data.display_name(s.var)
            report.plot(
                f"plots/bar/{s.var}",
                f"Bar Plot — {disp_var}",
                _one_sample_bar_chart(
                    s,
                    opts.bar_plot_error_type,
                    opts.bar_plot_ci_level,
                    opts.bar_plot_y_axis_fixed_to_zero,
                    test_value=opts.test_value,
                    disp_var=disp_var,
                ),
                width=400,
                height=300,
            )

    if opts.qq_plot:
        sub = full_sub if full_sub is not None else data.select(opts.dependent)
        lw_cols = list(opts.dependent) if use_listwise else None
        raw_qq: pl.DataFrame | None = None
        for s in summaries:
            disp_var = data.display_name(s.var)
            with report.optional(f"plots/qq/{s.var}", title=f"Q-Q Plot — {disp_var}"):
                if raw_qq is None:
                    raw_qq = load_qq_indexed_frame(sub, lw_cols)
                pts_df = (
                    raw_qq.select(["_row_id", s.var])
                    .drop_nulls()
                    .filter(pl.col(s.var).cast(pl.Float64).is_finite())
                )
                vals = pts_df.get_column(s.var).cast(pl.Float64).to_numpy()
                rids = pts_df.get_column("_row_id").to_list()
                report.plot(
                    f"plots/qq/{s.var}",
                    f"Q-Q Plot — {disp_var}",
                    jg.qq_plot(
                        vals - s.mean,
                        row_ids=rids,
                        ci_level=opts.qq_plot_ci_level if opts.qq_plot_ci else None,
                        width=420,
                        height=300,
                    ),
                    width=420,
                    height=300,
                )

    if opts.raincloud_plot:
        sub = full_sub if full_sub is not None else data.select(opts.dependent)
        lw_cols = list(opts.dependent) if use_listwise else None
        raw_rc: pl.DataFrame | None = None
        for s in summaries:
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
                        height=300,
                    ),
                    width=480,
                    height=300,
                )

    return report
