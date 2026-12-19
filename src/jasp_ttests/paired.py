"""Classical Paired Samples T-Test implemented with jasp-sdk + jasp-graphs + Polars + SciPy."""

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
    apply_aliases,
    coerce_pairs,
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
)


class TTestPairedOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    pairs: list[tuple[str, str]] = Field(default_factory=list)
    student: bool = True
    wilcoxon: bool = False
    alternative: Alternative = "two-sided"
    mean_difference: bool = Field(default=False, alias="meanDifference")
    mean_difference_ci: bool = Field(default=False, alias="meanDifferenceCi")
    mean_difference_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="meanDifferenceCiLevel")
    effect_size: bool = Field(default=False, alias="effectSize")
    effect_size_correction: bool = Field(default=False, alias="effectSizeCorrection")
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
    difference_raincloud_plot: bool = Field(default=False, alias="differenceRaincloudPlot")
    difference_raincloud_horizontal: bool = Field(default=False, alias="differenceRaincloudPlotHorizontal")
    na_action: NaAction = Field(default="perDependent", alias="naAction")

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml_options(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = apply_aliases(
            data,
            {
                "meanDifference": "mean_difference",
                "meanDifferenceCi": "mean_difference_ci",
                "meanDifferenceCiLevel": "mean_difference_ci_level",
                "effectSize": "effect_size",
                "effectSizeCorrection": "effect_size_correction",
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
                "differenceRaincloudPlot": "difference_raincloud_plot",
                "differenceRaincloudPlotHorizontal": "difference_raincloud_horizontal",
                "naAction": "na_action",
            },
        )
        if "pairs" in out:
            out["pairs"] = coerce_pairs(out["pairs"])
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


class PairSummary(BaseModel):
    v1: str
    v2: str
    n: int
    mean1: float
    sd1: float
    se1: float
    mean2: float
    sd2: float
    se2: float
    mean_diff: float
    sd_diff: float
    se_diff: float
    corr: float
    morey_se1: float
    morey_se2: float


class PairedStat(BaseModel):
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
    nd: int | None = None


class NormalityResult(BaseModel):
    v1: str
    v2: str
    w: float
    p: float


def _unique_pair_cols(pairs: list[tuple[str, str]]) -> list[str]:
    seen: list[str] = []
    for a, b in pairs:
        if a not in seen:
            seen.append(a)
        if b not in seen:
            seen.append(b)
    return seen


def extract_pair_arrays(
    sub: jasp.DatasetView,
    v1: str,
    v2: str,
    *,
    listwise_vars: list[str] | None = None,
    allow_single_pair: bool = False,
) -> tuple[PairSummary, np.ndarray, np.ndarray, np.ndarray]:
    """Extract clean finite paired arrays `(summary, x, y, diff)`."""
    raw = sub.to_polars()
    if listwise_vars:
        df = raw.select(listwise_vars).drop_nulls()
        for col in listwise_vars:
            if df.filter(pl.col(col).cast(pl.Float64).is_infinite()).height > 0:
                raise ValueError(f"Infinity found in '{col}'.")
        df = df.select([v1, v2])
    else:
        df = raw.select([v1, v2]).drop_nulls()
        if (
            df.filter(pl.col(v1).cast(pl.Float64).is_infinite()).height > 0
            or df.filter(pl.col(v2).cast(pl.Float64).is_infinite()).height > 0
        ):
            raise ValueError(f"Infinity found in pair ('{v1}', '{v2}').")

    x = df.get_column(v1).cast(pl.Float64).to_numpy()
    y = df.get_column(v2).cast(pl.Float64).to_numpy()
    n = len(x)
    min_n = 1 if allow_single_pair else 2
    if n < min_n:
        raise ValueError(
            f"Pair ('{v1}', '{v2}') requires at least {min_n} complete finite observations (got {n})."
        )
    diff = x - y
    if n == 1:
        summary = PairSummary(
            v1=v1,
            v2=v2,
            n=n,
            mean1=float(x[0]),
            sd1=float("nan"),
            se1=float("nan"),
            mean2=float(y[0]),
            sd2=float("nan"),
            se2=float("nan"),
            mean_diff=float(diff[0]),
            sd_diff=float("nan"),
            se_diff=float("nan"),
            corr=float("nan"),
            morey_se1=float("nan"),
            morey_se2=float("nan"),
        )
        return summary, x, y, diff

    sd1 = float(np.std(x, ddof=1))
    sd2 = float(np.std(y, ddof=1))
    sd_d = float(np.std(diff, ddof=1))
    # PR #455: correlation with a constant measure is undefined (NaN), never 0.0
    corr = float(np.corrcoef(x, y)[0, 1]) if (sd1 > 0.0 and sd2 > 0.0) else float("nan")

    # Morey (2008) within-subject SE for paired descriptives plot
    subj_mean = 0.5 * (x + y)
    grand_mean = float(np.mean(subj_mean))
    norm_x = x - subj_mean + grand_mean
    norm_y = y - subj_mean + grand_mean
    morey_factor = math.sqrt(2.0)  # sqrt(K / (K - 1)) for K = 2
    morey_se1 = float(np.std(norm_x, ddof=1)) * morey_factor / math.sqrt(n)
    morey_se2 = float(np.std(norm_y, ddof=1)) * morey_factor / math.sqrt(n)

    summary = PairSummary(
        v1=v1,
        v2=v2,
        n=n,
        mean1=float(np.mean(x)),
        sd1=sd1,
        se1=sd1 / math.sqrt(n),
        mean2=float(np.mean(y)),
        sd2=sd2,
        se2=sd2 / math.sqrt(n),
        mean_diff=float(np.mean(diff)),
        sd_diff=sd_d,
        se_diff=sd_d / math.sqrt(n),
        corr=corr,
        morey_se1=morey_se1,
        morey_se2=morey_se2,
    )
    return summary, x, y, diff


@jasp.step
def extract_pair_summary(
    sub: jasp.DatasetView,
    v1: str,
    v2: str,
    listwise_vars: list[str] | None = None,
) -> PairSummary:
    summary, _, _, _ = extract_pair_arrays(sub, v1, v2, listwise_vars=listwise_vars)
    return summary


@jasp.step
def fit_paired_student(
    summary: PairSummary,
    alternative: Alternative,
    ci_level: float = 0.95,
    effect_size_correction: bool = False,
    effect_size_ci_level: float = 0.95,
) -> PairedStat:
    df = float(summary.n - 1)
    if summary.se_diff == 0.0:
        t_stat = 0.0 if summary.mean_diff == 0.0 else math.copysign(float("inf"), summary.mean_diff)
        p_val = 1.0 if summary.mean_diff == 0.0 else 0.0
    else:
        t_stat = summary.mean_diff / summary.se_diff
        if alternative == "greater":
            p_val = float(stats.t.sf(t_stat, df))
        elif alternative == "less":
            p_val = float(stats.t.cdf(t_stat, df))
        else:
            p_val = float(2.0 * stats.t.sf(abs(t_stat), df))

    ci_lo, ci_hi = t_ci(summary.mean_diff, summary.se_diff, df, ci_level, alternative)

    if effect_size_correction:
        if math.isfinite(summary.corr):
            scale_factor = math.sqrt(max(2.0 * (1.0 - summary.corr) / summary.n, 0.0))
            d = scale_factor * t_stat if math.isfinite(t_stat) else float("nan")
        else:
            d = float("nan")
    else:
        d = (summary.mean_diff / summary.sd_diff) if summary.sd_diff > 0.0 else float("nan")

    # Borenstein et al. (2009) Eq. 4.28 (matches legacy JASP jaspTTests)
    if math.isfinite(d) and math.isfinite(summary.corr):
        se_es = math.sqrt(
            ((1.0 / summary.n) + (d * d) / (2.0 * summary.n)) * max(2.0 * (1.0 - summary.corr), 0.0)
        )
    else:
        se_es = float("nan")

    # Classic jaspTTests passes ncp = d * sqrt(n) and divides limits by sqrt(n)
    # for both uncorrected and correlation-corrected Cohen's d.
    inv_sqrt_n = 1.0 / math.sqrt(summary.n)
    ncp_eff = d * math.sqrt(summary.n) if math.isfinite(d) else float("nan")
    es_lo, es_hi = (
        noncentral_t_ci_for_d(ncp_eff, df, inv_sqrt_n, effect_size_ci_level, alternative)
        if math.isfinite(ncp_eff)
        else (None, None)
    )

    return PairedStat(
        test="Student",
        stat=t_stat,
        df=df,
        p=p_val,
        location=summary.mean_diff,
        se_diff=summary.se_diff,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        effect_size=d,
        se_effect=se_es,
        es_ci_lo=es_lo,
        es_ci_hi=es_hi,
    )


@jasp.step
def fit_paired_wilcoxon(
    sub: jasp.DatasetView,
    v1: str,
    v2: str,
    alternative: Alternative,
    ci_level: float = 0.95,
    listwise_vars: list[str] | None = None,
) -> PairedStat:
    _, x, y, diff = extract_pair_arrays(sub, v1, v2, listwise_vars=listwise_vars)
    wk = wilcoxon_signed_rank_test(diff, ci_level, alternative)
    return PairedStat(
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
        es_ci_lo=None,
        es_ci_hi=None,
        nd=int(wk["nd"]),
    )


@jasp.step
def test_paired_normality(
    sub: jasp.DatasetView,
    v1: str,
    v2: str,
    listwise_vars: list[str] | None = None,
) -> NormalityResult:
    _, _, _, diff = extract_pair_arrays(sub, v1, v2, listwise_vars=listwise_vars)
    w, p = shapiro_wilk_safe(diff)
    return NormalityResult(v1=v1, v2=v2, w=w, p=p)


def _pair_descriptives_chart(
    summary: PairSummary,
    ci_level: float,
    *,
    disp_v1: str | None = None,
    disp_v2: str | None = None,
) -> Any:
    l1 = disp_v1 or summary.v1
    l2 = disp_v2 or summary.v2
    ci_pct = int(round(ci_level * 100))
    if summary.n < 2 or not (math.isfinite(summary.morey_se1) and math.isfinite(summary.morey_se2)):
        ci_lo = [float("nan"), float("nan")]
        ci_hi = [float("nan"), float("nan")]
    else:
        df_t = summary.n - 1
        crit = float(stats.t.ppf(0.5 + 0.5 * ci_level, df=df_t))
        ci_lo = [summary.mean1 - crit * summary.morey_se1, summary.mean2 - crit * summary.morey_se2]
        ci_hi = [summary.mean1 + crit * summary.morey_se1, summary.mean2 + crit * summary.morey_se2]
    return jg.descriptives_interval(
        groups=[l1, l2],
        estimates=[summary.mean1, summary.mean2],
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        group_label="Measure",
        value_label="Mean",
        interval_label=f"{ci_pct}% CI",
        connect_groups=True,
        width=420,
        height=300,
    )


def _pair_bar_chart(
    summary: PairSummary,
    error_type: Literal["ci", "se"],
    ci_level: float,
    fix_zero: bool,
    *,
    disp_v1: str | None = None,
    disp_v2: str | None = None,
) -> Any:
    l1 = disp_v1 or summary.v1
    l2 = disp_v2 or summary.v2
    if summary.n < 2 or not (math.isfinite(summary.morey_se1) and math.isfinite(summary.morey_se2)):
        ci_lo = [float("nan"), float("nan")]
        ci_hi = [float("nan"), float("nan")]
        lbl = "SE" if error_type == "se" else f"{int(round(ci_level * 100))}% CI"
    elif error_type == "se":
        half1, half2 = summary.morey_se1, summary.morey_se2
        ci_lo = [summary.mean1 - half1, summary.mean2 - half2]
        ci_hi = [summary.mean1 + half1, summary.mean2 + half2]
        lbl = "SE"
    else:
        crit = float(stats.t.ppf(0.5 + 0.5 * ci_level, df=summary.n - 1))
        half1, half2 = crit * summary.morey_se1, crit * summary.morey_se2
        ci_lo = [summary.mean1 - half1, summary.mean2 - half2]
        ci_hi = [summary.mean1 + half1, summary.mean2 + half2]
        lbl = f"{int(round(ci_level * 100))}% CI"
    return jg.bar_plot(
        groups=[l1, l2],
        estimates=[summary.mean1, summary.mean2],
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        group_label="Measure",
        value_label="Mean",
        interval_label=lbl,
        fix_zero=fix_zero,
        width=420,
        height=300,
    )


@jasp.analysis("TTestPairedSamples")
def ttest_paired(data: jasp.Dataset, opts: TTestPairedOptions) -> jasp.Report:
    """Classical Paired Samples T-Test (Student, Wilcoxon signed-rank, assumptions, and plots)."""
    report = jasp.Report()

    multiple_tests = opts.student and opts.wilcoxon
    wilcox_only = opts.wilcoxon and not opts.student
    stat_label = "W" if wilcox_only else ("Statistic" if multiple_tests else "t")
    loc_label = "Hodges-Lehmann Estimate" if wilcox_only else ("Location Parameter" if multiple_tests else "Mean Difference")
    es_label = "Rank-Biserial Correlation" if wilcox_only else ("Effect Size" if multiple_tests else "Cohen's d")

    main_cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="v1", label="Measure 1", type="string", combineAbove=True),
        jasp.TableColumn(key="v2", label="Measure 2", type="string", combineAbove=True),
    ]
    if multiple_tests:
        main_cols.append(jasp.TableColumn(key="test", label="Test", type="string"))
    main_cols.append(jasp.TableColumn(key="stat", label=stat_label, type="number"))
    if opts.wilcoxon:
        main_cols.append(jasp.TableColumn(key="z", label="z", type="number", symbol="z"))
    if opts.student:
        main_cols.append(jasp.TableColumn(key="df", label="df", type="number", symbol="df"))
    main_cols.append(jasp.TableColumn(key="p", label="p", type="pvalue", symbol="p"))
    if opts.vovk_sellke:
        main_cols.append(jasp.TableColumn(key="vsmpr", label="VS-MPR†", type="number"))
    if opts.mean_difference:
        main_cols.append(jasp.TableColumn(key="location", label=loc_label, type="number"))
        if opts.student:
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

    if not opts.pairs or (not opts.student and not opts.wilcoxon):
        report.table("ttest_main", "Paired Samples T-Test", columns=main_cols, rows=[])
        report.callout(
            "setup_hint",
            "Select at least one variable pair and one test to run the analysis.",
            level="info",
            title="Waiting for variables",
        )
        return report

    all_cols = _unique_pair_cols(opts.pairs)
    use_listwise = opts.na_action == "listwise" and len(opts.pairs) > 1
    listwise_vars = sorted(set(all_cols)) if use_listwise else None
    full_sub = data.select(all_cols) if use_listwise else None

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
    summaries: list[PairSummary] = []
    plot_summaries: list[PairSummary] = []

    def _nan_pair_row(d1: str, d2: str, t_name: str) -> dict[str, Any]:
        r: dict[str, Any] = {
            "v1": d1,
            "v2": d2,
            "stat": float("nan"),
            "p": float("nan"),
        }
        if multiple_tests:
            r["test"] = t_name
        if opts.wilcoxon:
            r["z"] = float("nan")
        if opts.student:
            r["df"] = None if t_name == "Wilcoxon" else float("nan")
        if opts.vovk_sellke:
            r["vsmpr"] = float("nan")
        if opts.mean_difference:
            r["location"] = float("nan")
            if opts.student:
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

    requested_tests = [
        name
        for flag, name in ((opts.student, "Student"), (opts.wilcoxon, "Wilcoxon"))
        if flag
    ]

    for v1, v2 in opts.pairs:
        disp_v1 = data.display_name(v1)
        disp_v2 = data.display_name(v2)
        pair_sub = full_sub if full_sub is not None else data.select([v1, v2])

        raw_p = pair_sub.to_polars()
        has_inf = False
        if listwise_vars:
            df_non_null = raw_p.select(listwise_vars).drop_nulls()
            has_inf = any(
                df_non_null.filter(pl.col(c).cast(pl.Float64).is_infinite()).height > 0
                for c in listwise_vars
            )
        else:
            df_non_null = raw_p.select([v1, v2]).drop_nulls()
            has_inf = (
                df_non_null.filter(pl.col(v1).cast(pl.Float64).is_infinite()).height > 0
                or df_non_null.filter(pl.col(v2).cast(pl.Float64).is_infinite()).height > 0
            )

        if has_inf:
            err_msg = f"Infinity found in '{disp_v1} - {disp_v2}'."
            for t_name in requested_tests:
                row_idx = len(main_rows)
                main_rows.append(_nan_pair_row(disp_v1, disp_v2, t_name))
                footnotes.append(
                    jasp.Footnote(
                        id=f"fn_inf_{v1}_{v2}_{t_name}",
                        text=err_msg,
                        target=jasp.FootnoteTarget(row=row_idx, col="stat"),
                    )
                )
            if opts.normality_test:
                nidx = len(norm_rows)
                norm_rows.append({"v1": disp_v1, "v2": disp_v2, "W": float("nan"), "p": float("nan")})
                norm_footnotes.append(
                    jasp.Footnote(
                        id=f"fn_sw_inf_{v1}_{v2}",
                        text=err_msg,
                        target=jasp.FootnoteTarget(row=nidx, col="W"),
                    )
                )
            continue

        if v1 == v2:
            raise ValueError(f"Variables {disp_v1} and {disp_v2} have zero difference variance (variance is equal to 0).")

        try:
            summary = extract_pair_summary(pair_sub, v1, v2, listwise_vars)
        except ValueError:
            err_msg = f"Number of observations is < 2 in '{disp_v1} - {disp_v2}'."
            for t_name in requested_tests:
                row_idx = len(main_rows)
                main_rows.append(_nan_pair_row(disp_v1, disp_v2, t_name))
                footnotes.append(
                    jasp.Footnote(
                        id=f"fn_n_{v1}_{v2}_{t_name}",
                        text=err_msg,
                        target=jasp.FootnoteTarget(row=row_idx, col="stat"),
                    )
                )
            if opts.normality_test:
                nidx = len(norm_rows)
                norm_rows.append({"v1": disp_v1, "v2": disp_v2, "W": float("nan"), "p": float("nan")})
                norm_footnotes.append(
                    jasp.Footnote(
                        id=f"fn_sw_n_{v1}_{v2}",
                        text="The Shapiro-Wilk test requires between 3 and 5000 complete pairs.",
                        target=jasp.FootnoteTarget(row=nidx, col="W"),
                    )
                )
            if opts.descriptives_plot or opts.bar_plot:
                try:
                    single_s, _, _, _ = extract_pair_arrays(
                        pair_sub, v1, v2, listwise_vars=listwise_vars, allow_single_pair=True
                    )
                    plot_summaries.append(single_s)
                except ValueError:
                    pass
            continue

        if summary.sd_diff == 0.0:
            raise ValueError(f"The variance of the difference between '{disp_v1}' and '{disp_v2}' is equal to 0.")

        summaries.append(summary)
        plot_summaries.append(summary)

        tests_out: list[PairedStat] = []
        if opts.student:
            tests_out.append(
                fit_paired_student(
                    summary,
                    opts.alternative,
                    opts.mean_difference_ci_level,
                    opts.effect_size_correction,
                    opts.effect_size_ci_level,
                )
            )
        if opts.wilcoxon:
            w_res = fit_paired_wilcoxon(
                pair_sub,
                v1,
                v2,
                opts.alternative,
                opts.mean_difference_ci_level,
                listwise_vars,
            )
            if w_res.nd and w_res.effect_size is not None:
                _, ci_r_lo, ci_r_hi = rank_biserial_se_and_ci(
                    w_res.effect_size,
                    w_res.nd,
                    None,
                    opts.effect_size_ci_level,
                    opts.alternative,
                )
                w_res = w_res.model_copy(
                    update={"es_ci_lo": ci_r_lo, "es_ci_hi": ci_r_hi}
                )
            tests_out.append(w_res)

        for res in tests_out:
            row: dict[str, Any] = {
                "v1": disp_v1,
                "v2": disp_v2,
                "stat": res.stat,
                "p": res.p,
            }
            if multiple_tests:
                row["test"] = res.test
            if opts.wilcoxon:
                row["z"] = res.z
            if opts.student:
                row["df"] = res.df
            if opts.vovk_sellke:
                row["vsmpr"] = vovk_sellke_mpr(res.p)
            if opts.mean_difference:
                row["location"] = res.location
                if opts.student:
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
            nr = test_paired_normality(pair_sub, v1, v2, listwise_vars)
            norm_rows.append({"v1": disp_v1, "v2": disp_v2, "W": nr.w, "p": nr.p})
            if not math.isfinite(nr.w):
                norm_footnotes.append(
                    jasp.Footnote(
                        id=f"fn_sw_{v1}_{v2}",
                        text="The Shapiro-Wilk test requires between 3 and 5000 complete pairs.",
                        target=jasp.FootnoteTarget(row=nidx, col="W"),
                    )
                )

    if opts.descriptives:
        # PR #454: descriptives table reports ALL marginal finite observations per unique measure
        # (unless naAction == "listwise" across >1 pair, where listwise complete rows apply).
        src_df = full_sub.to_polars() if full_sub is not None else data.select(all_cols).to_polars()
        if use_listwise:
            src_df = src_df.drop_nulls()
            for col in all_cols:
                src_df = src_df.filter(pl.col(col).cast(pl.Float64).is_finite())
        for m_name in all_cols:
            vals = (
                src_df.get_column(m_name)
                .drop_nulls()
                .cast(pl.Float64)
                .to_numpy()
            )
            vals = vals[np.isfinite(vals)]
            n_m = len(vals)
            mean_m = float(np.mean(vals)) if n_m >= 1 else float("nan")
            sd_m = float(np.std(vals, ddof=1)) if n_m >= 2 else float("nan")
            se_m = (sd_m / math.sqrt(n_m)) if (n_m >= 2 and math.isfinite(sd_m)) else float("nan")
            cv_m = (sd_m / mean_m) if (n_m >= 2 and math.isfinite(sd_m) and mean_m != 0.0) else float("nan")
            desc_rows.append(
                {
                    "var": data.display_name(m_name),
                    "n": n_m,
                    "mean": mean_m,
                    "sd": sd_m,
                    "se": se_m,
                    "cv": cv_m,
                }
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
    if opts.student and opts.effect_size and opts.effect_size_correction:
        footnotes.append(
            jasp.Footnote(
                id="fn_corr_d",
                text="Cohen's d corrected for correlation between observations (Dunlap et al., 1996).",
            )
        )
    if multiple_tests and opts.mean_difference:
        footnotes.append(
            jasp.Footnote(
                id="fn_hl",
                text="For the Student t-test, location parameter is given by mean difference. For the Wilcoxon test, location parameter is given by the Hodges-Lehmann estimate.",
            )
        )
    if multiple_tests and opts.effect_size:
        footnotes.append(
            jasp.Footnote(
                id="fn_rb",
                text="For the Student t-test, effect size is given by Cohen's d. For the Wilcoxon test, effect size is given by the matched rank biserial correlation.",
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
        "Paired Samples T-Test",
        columns=main_cols,
        rows=main_rows,
        footnotes=footnotes,
    )

    if opts.normality_test:
        report.table(
            "assumptions/normality",
            "Test of Normality (Shapiro-Wilk)",
            columns=[
                jasp.TableColumn(key="v1", label="Measure 1", type="string"),
                jasp.TableColumn(key="v2", label="Measure 2", type="string"),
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
        for s in plot_summaries:
            pair_id = f"{s.v1}_{s.v2}"
            d1 = data.display_name(s.v1)
            d2 = data.display_name(s.v2)
            report.plot(
                f"plots/descriptives/{pair_id}",
                f"Descriptives Plot — {d1} - {d2}",
                _pair_descriptives_chart(
                    s, opts.descriptives_plot_ci_level, disp_v1=d1, disp_v2=d2
                ),
                width=420,
                height=300,
            )

    if opts.bar_plot:
        for s in plot_summaries:
            pair_id = f"{s.v1}_{s.v2}"
            d1 = data.display_name(s.v1)
            d2 = data.display_name(s.v2)
            report.plot(
                f"plots/bar/{pair_id}",
                f"Bar Plot — {d1} - {d2}",
                _pair_bar_chart(
                    s,
                    opts.bar_plot_error_type,
                    opts.bar_plot_ci_level,
                    opts.bar_plot_y_axis_fixed_to_zero,
                    disp_v1=d1,
                    disp_v2=d2,
                ),
                width=420,
                height=300,
            )

    if opts.qq_plot:
        sub = full_sub if full_sub is not None else data.select(all_cols)
        lw_cols = list(all_cols) if use_listwise else None
        raw_qq: pl.DataFrame | None = None
        for s in summaries:
            pair_id = f"{s.v1}_{s.v2}"
            d1 = data.display_name(s.v1)
            d2 = data.display_name(s.v2)
            with report.optional(f"plots/qq/{pair_id}", title=f"Q-Q Plot — {d1} - {d2}"):
                if raw_qq is None:
                    raw_qq = load_qq_indexed_frame(sub, lw_cols)
                pts_df = (
                    raw_qq.select(["_row_id", s.v1, s.v2])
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
                    f"plots/qq/{pair_id}",
                    f"Q-Q Plot — {d1} - {d2}",
                    jg.qq_plot(
                        x_arr - y_arr,
                        row_ids=rids,
                        ci_level=opts.qq_plot_ci_level if opts.qq_plot_ci else None,
                        width=440,
                        height=320,
                    ),
                    width=440,
                    height=320,
                )

    if opts.raincloud_plot or opts.difference_raincloud_plot:
        sub = full_sub if full_sub is not None else data.select(all_cols)
        lw_cols = list(all_cols) if use_listwise else None
        raw_rc: pl.DataFrame | None = None
        for s in summaries:
            pair_id = f"{s.v1}_{s.v2}"
            d1 = data.display_name(s.v1)
            d2 = data.display_name(s.v2)
            lbl = f"{d1} - {d2}"
            if opts.raincloud_plot:
                with report.optional(f"plots/raincloud/{pair_id}", title=f"Raincloud Plot — {lbl}"):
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
                        f"plots/raincloud/{pair_id}",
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
                    f"plots/raincloud_diff/{pair_id}",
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
                        f"plots/raincloud_diff/{pair_id}",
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
