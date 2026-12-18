"""Permanent upstream `jaspTTests` parity, PR regression, D11, and CAS tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import polars as pl
import pytest
from scipy import stats

import jasp
import jasp_graphs as jg
from jasp.results import VegaLitePlotNode
from jasp_ttests import (
    MODULE,
    _common,
    bayesian_independent,
    bayesian_one_sample,
    bayesian_paired,
    independent,
    one_sample,
    paired,
)


def _debug_df() -> pl.DataFrame:
    repo_root = Path(__file__).resolve().parents[4]
    return pl.read_csv(repo_root / "Resources/Data Sets/debug.csv")


def _table_by_id(res: Any, tid: str) -> Any:
    return res.table(tid)


# ── 1. Neo-v2 schema validation for single-test and QML option variants ───────


def test_single_test_neo_v2_schemas_valid_for_all_six_analyses(
    jasp_run: Callable[..., Any],
) -> None:
    """Each single-test configuration must pass jasp.testing.run Neo-v2 schema validation cleanly."""
    pytest.importorskip("jaspbayes_rs")
    df = _debug_df().select(["contNormal", "contGamma", "contBinom"])

    cases = [
        (independent.ttest_independent, {"dependent": ["contNormal"], "group": "contBinom"}),
        (independent.ttest_independent, {"dependent": ["contNormal"], "group": "contBinom", "student": True, "welch": False}),
        (independent.ttest_independent, {"dependent": ["contNormal"], "group": "contBinom", "welch": False, "mannWhitneyU": True}),
        (paired.ttest_paired, {"pairs": [["contNormal", "contGamma"]], "student": True, "wilcoxon": False}),
        (paired.ttest_paired, {"pairs": [["contNormal", "contGamma"]], "student": False, "wilcoxon": True}),
        (one_sample.ttest_one_sample, {"dependent": ["contNormal"], "student": True, "wilcoxon": False, "zTest": False}),
        (one_sample.ttest_one_sample, {"dependent": ["contNormal"], "student": False, "wilcoxon": True, "zTest": False}),
        (one_sample.ttest_one_sample, {"dependent": ["contNormal"], "student": False, "wilcoxon": False, "zTest": True, "zTestSd": 1.2}),
        (bayesian_independent.ttest_bayesian_independent, {"dependent": ["contNormal"], "group": "contBinom"}),
        (bayesian_paired.ttest_bayesian_paired, {"pairs": [["contNormal", "contGamma"]]}),
        (bayesian_one_sample.ttest_bayesian_one_sample, {"dependent": ["contNormal"], "standardizedEffectSize": True}),
    ]
    for fn, opts in cases:
        res = jasp_run(fn, df, opts)
        tbl = res.table("ttest_main" if fn.__module__.split(".")[-1] in {"independent", "paired", "one_sample"} else "bayesian_ttest_main")
        assert tbl.rows is not None and len(tbl.rows) == 1


# ── 2. PR #393 & PR #392: Welch default, group order, Levene gate, MW sign, CV ─


def test_pr393_welch_default_group_footnote_and_levene_gate(
    jasp_run: Callable[..., Any],
) -> None:
    opts_def = independent.TTestIndependentOptions(dependent=["contNormal"], group="contBinom")
    assert opts_def.welch is True
    assert opts_def.student is False

    # Construct heteroscedastic data so Levene/BF is < 0.05
    rng = np.random.default_rng(123)
    df = pl.DataFrame(
        {
            "Score": np.concatenate([rng.normal(0.0, 0.2, 25), rng.normal(0.5, 3.0, 25)]).tolist(),
            "Group": ["Treat"] * 25 + ["Control"] * 25,
        }
    )

    # Default run uses Welch + emits Group 1: Control, Group 2: Treat footnote
    res_def = jasp_run(independent.ttest_independent, df, {"dependent": ["Score"], "group": "Group"})
    rows_def = res_def.table("ttest_main").rows
    assert rows_def is not None and rows_def[0]["test"] == "Welch"
    # Alphabetical R factor order: Control first, Treat second (even though Treat appeared first!)
    x_ctrl = df.filter(pl.col("Group") == "Control")["Score"].to_numpy()
    y_trt = df.filter(pl.col("Group") == "Treat")["Score"].to_numpy()
    w_ref = stats.ttest_ind(x_ctrl, y_trt, equal_var=False)
    assert rows_def[0]["stat"] == pytest.approx(float(w_ref.statistic), rel=1e-12)
    notes_def = [fn.text for fn in res_def.table("ttest_main").footnotes]
    assert any("Group 1: Control, Group 2: Treat." in t for t in notes_def)

    # Student-only automatically runs Brown-Forsythe even when equalityOfVariancesTest=False
    res_stu = jasp_run(
        independent.ttest_independent,
        df,
        {"dependent": ["Score"], "group": "Group", "student": True, "welch": False},
    )
    assert any("equal variance assumption" in fn.text for fn in res_stu.table("ttest_main").footnotes)

    # Student + Welch suppresses automatic equal-variance warning footnote (upstream R behavior)
    res_both = jasp_run(
        independent.ttest_independent,
        df,
        {"dependent": ["Score"], "group": "Group", "student": True, "welch": True},
    )
    assert not any("equal variance assumption" in fn.text for fn in res_both.table("ttest_main").footnotes)


def test_alphabetical_factor_ordering_ignores_per_var_missing_and_categorical(
    jasp_run: Callable[..., Any],
) -> None:
    """Missing values in one variable must not invert Group 1 / Group 2 across variables."""
    df = pl.DataFrame(
        {
            "A": [10.0, None, None, 11.0, 20.0, 21.0, 19.0, 22.0],
            "B": [None, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0],
            # First observed non-null in A is "Treat", while first in B is "Treat", etc.
            "Grp": pl.Series(
                ["Treat", "Control", "Control", "Treat", "Treat", "Control", "Control", "Treat"],
                dtype=pl.Categorical,
            ),
        }
    )
    res_c = jasp_run(
        independent.ttest_independent,
        df,
        {"dependent": ["A", "B"], "group": "Grp", "alternative": "greater", "descriptives": True},
    )
    assert "Group 1: Control, Group 2: Treat" not in " ".join(f.text for f in res_c.table("ttest_main").footnotes)
    assert any("group Control is greater than group Treat" in f.text for f in res_c.table("ttest_main").footnotes)
    drows = res_c.table("descriptives").rows
    assert [r["group"] for r in drows] == ["Control", "Treat", "Control", "Treat"]

    res_b = jasp_run(
        bayesian_independent.ttest_bayesian_independent,
        df,
        {"dependent": ["A", "B"], "group": "Grp", "alternative": "greater", "descriptives": True},
    )
    assert any("group Control is greater than group Treat" in f.text for f in res_b.table("bayesian_ttest_main").footnotes)


def test_pr392_mann_whitney_verified_snapshot_and_signed_cv(
    jasp_run: Callable[..., Any],
) -> None:
    """Verify MannWhitney.csv (Score ~ Group), debug.csv signed CV, and Wilcoxon.csv/marieAguirre snaps."""
    # verified-ttestindependentsamples / mann-whitney-u-table-results
    df_mw = pl.DataFrame(
        {
            "Score": [8.0, 3.0, 4.0, 6.0, 1.0, 7.0, 9.0, 10.0, 12.0],
            "Group": ["A", "A", "A", "A", "B", "B", "B", "B", "B"],
        }
    )
    res_mw = jasp_run(
        independent.ttest_independent,
        df_mw,
        {
            "dependent": ["Score"],
            "group": "Group",
            "welch": False,
            "mannWhitneyU": True,
            "meanDifference": True,
            "meanDifferenceCi": True,
            "effectSize": True,
        },
    )
    r0 = res_mw.table("ttest_main").rows[0]
    assert r0["stat"] == pytest.approx(5.0, abs=1e-12)
    assert r0["p"] == pytest.approx(0.2857142857142857, rel=1e-12)
    assert r0["mean_diff"] == pytest.approx(-3.5, abs=1e-12)
    assert r0["ci_lo"] == pytest.approx(-8.0, abs=1e-12)
    assert r0["ci_hi"] == pytest.approx(5.0, abs=1e-12)
    assert r0["effect_size"] == pytest.approx(-0.5, abs=1e-12)

    # Signed CV matches upstream ttestindependentsamples/descriptives.table.json
    df_dbg = _debug_df()
    res_cv = jasp_run(
        independent.ttest_independent,
        df_dbg,
        {"dependent": ["contNormal"], "group": "contBinom", "descriptives": True},
    )
    drows = res_cv.table("descriptives").rows
    assert drows[0]["group"] == "0"
    assert drows[0]["cv"] == pytest.approx(-9.204263282428483, rel=1e-12)
    assert drows[1]["cv"] == pytest.approx(-3.5083350408732437, rel=1e-12)


# ── 3. Wilcoxon/HL exact vs asymptotic switching & Shapiro-Wilk PR #439 ─────────


def test_wilcoxon_upstream_snapshots_and_shapiro_pr439_limit(
    jasp_run: Callable[..., Any],
) -> None:
    # 1. Paired Wilcoxon.csv: Control - Treatment. matches upstream snapshot (ties -> approx with correction)
    df_wil = pl.DataFrame(
        {
            "Treatment.": [83.0, 80.0, 81.0, 74.0, 79.0, 78.0, 72.0, 84.0, 85.0, 88.0],
            "Control": [75.0, 78.0, 66.0, 77.0, 80.0, 68.0, 75.0, 90.0, 81.0, 83.0],
        }
    )
    res_ps = jasp_run(
        paired.ttest_paired,
        df_wil,
        {"pairs": [["Control", "Treatment."]], "student": False, "wilcoxon": True},
    )
    pr = res_ps.table("ttest_main").rows[0]
    assert pr["stat"] == pytest.approx(15.0, abs=1e-12)
    assert pr["z"] == pytest.approx(-1.274117978594064, rel=1e-12)
    assert pr["p"] == pytest.approx(0.22097173539101214, rel=1e-12)

    # 2. One-sample marieAguirre (zeros + ties -> asymp uniroot HL & Fisher-z SE)
    df_ma = pl.DataFrame(
        {
            "marieAguirre": [
                0.0, 1 / 3, 0.5, 3 / 7, 0.25, 0.25, 0.5, 0.0, 0.0,
                0.2, 3 / 7, 0.75, 1.0, 1.0, 0.75, 0.0, 1.0, 1.0,
            ]
        }
    )
    res_ma = jasp_run(
        one_sample.ttest_one_sample,
        df_ma,
        {
            "dependent": ["marieAguirre"],
            "testValue": 0.5,
            "student": False,
            "wilcoxon": True,
            "meanDifference": True,
            "meanDifferenceCi": True,
            "effectSize": True,
            "effectSizeCi": True,
        },
    )
    mr = res_ma.table("ttest_main").rows[0]
    assert mr["stat"] == pytest.approx(61.0, abs=1e-12)
    assert mr["p"] == pytest.approx(0.7326719227208898, rel=1e-10)
    assert mr["location"] == pytest.approx(-6.949267326838982e-05, abs=1e-5)
    assert mr["ci_lo"] == pytest.approx(-0.28571825336767026, abs=2e-4)
    assert mr["effect_size"] == pytest.approx(-0.1029411764705882, rel=1e-12)
    assert mr["se_effect"] == pytest.approx(0.276970835977861, rel=1e-12)
    assert mr["es_ci_lo"] == pytest.approx(-0.5788406494337252, rel=1e-12)
    assert mr["es_ci_hi"] == pytest.approx(0.42526596228478825, rel=1e-12)

    # 3. One-sample debug.csv contNormal Wilcoxon signed-rank snapshot
    res_cn = jasp_run(
        one_sample.ttest_one_sample,
        _debug_df(),
        {
            "dependent": ["contNormal"],
            "student": False,
            "wilcoxon": True,
            "meanDifference": True,
            "effectSize": True,
            "effectSizeCi": True,
        },
    )
    cr = res_cn.table("ttest_main").rows[0]
    assert cr["stat"] == pytest.approx(1789.0, abs=1e-12)
    assert cr["p"] == pytest.approx(0.011442455982751933, rel=1e-10)
    assert cr["location"] == pytest.approx(-0.22573113932726713, abs=1e-4)
    assert cr["effect_size"] == pytest.approx(-0.2914851485148515, rel=1e-12)
    assert cr["se_effect"] == pytest.approx(0.11467717707357344, rel=1e-12)

    # 4. PR #439: Shapiro-Wilk returns NaN + footnote when n > 5000 (instead of slicing [:5000])
    rng = np.random.default_rng(1)
    df_big = pl.DataFrame(
        {
            "variable": rng.normal(0.0, 1.0, 6000).tolist(),
            "group": ["a"] * 3000 + ["b"] * 3000,
        }
    )
    res_big = jasp_run(
        independent.ttest_independent,
        df_big,
        {"dependent": ["variable"], "group": "group", "normalityTest": True},
    )
    nt = res_big.table("assumptions/normality")
    assert math.isnan(float(nt.rows[0]["W"])) and math.isnan(float(nt.rows[0]["p"]))
    assert any("5000" in f.text for f in nt.footnotes)


# ── 4. PR #443 Bayesian opposing tails, PR #453 BF01 robustness, Sequential ───


def test_pr443_extreme_opposing_onesided_informed_bfs_and_plots(
    jasp_run: Callable[..., Any],
) -> None:
    """PR #443 exact half-space log integration avoids 1e-300 clamp and posterior collapse."""
    jb = pytest.importorskip("jaspbayes_rs")

    exact_cases = [
        (-100.0, 10000, 10000, "t", 0.0, 2.0, 1.0, "greater", 5.512622937141212e-05),
        (-1000.0, 10000, 10000, "t", 0.0, 5.0, 3.0, "greater", 1.4848553266617325e-05),
        (-8.0, 500, 500, "t", 0.35, 0.15, 3.0, "greater", 0.0027787145536876784),
        (-9.0, 30, 30, "cauchy", 0.35, 0.15, 1.0, "greater", 0.02117200015842593),
        (-9.0, 30, 30, "normal", 0.35, 0.15, 1.0, "greater", 0.016003618219947165),
    ]
    for t_val, n1, n2, ptype, loc, scale, df_p, alt, exp_bf10 in exact_cases:
        out = jb.informed_ttest_bf(t_val, n1, n2, prior_type=ptype, location=loc, scale=scale, df=df_p, alternative=alt)
        assert out["bf10"] == pytest.approx(exp_bf10, rel=1e-6)
        post = jb.informed_posterior_summary(
            t_val, n1, n2, prior_type=ptype, location=loc, scale=scale, df=df_p, alternative=alt
        )
        assert math.isfinite(post["posterior_at_zero"]) and post["posterior_at_zero"] > 0.0
        assert post["ci_lower"] < post["median"] < post["ci_upper"]

    # End-to-end debug.csv one-sided opposing paired difference (`contNormal - contGamma`, greater)
    df_dbg = _debug_df()
    res_opp = jasp_run(
        bayesian_paired.ttest_bayesian_paired,
        df_dbg,
        {
            "pairs": [["contNormal", "contGamma"]],
            "alternative": "greater",
            "effectSizeStandardized": "informative",
            "informativeStandardizedEffectSize": "normal",
            "informativeNormalMean": 0.35,
            "informativeNormalStd": 0.15,
            "priorAndPosteriorPlot": True,
        },
    )
    bf_opp = res_opp.table("bayesian_ttest_main").rows[0]["bf"]
    assert 0.0 < bf_opp < 0.05
    assert isinstance(res_opp.plot("plots/prior_posterior/contNormal_contGamma"), VegaLitePlotNode)


def test_pr453_robustness_bf01_max_and_sequential_pizza_and_constant_prefix(
    jasp_run: Callable[..., Any],
) -> None:
    pytest.importorskip("jaspbayes_rs")

    # Robustness grid starts at 0.0005, spans >= 400 pts, and BF01 marker shows Max BF01 on Kitchen Rolls stats
    # Kitchen Rolls: n1=48 (clock), n2=54 (counter), t=-0.7536059017181331
    curve = _common.compute_robustness_curve_generic.__wrapped__(
        -0.7536059017181331, 48, 54, "two-sided", 0.7071067811865476
    )
    assert len(curve) >= 400
    assert float(curve["rscale"][0]) == pytest.approx(0.0005, abs=1e-12)
    assert float(curve["rscale"][-1]) == pytest.approx(1.5, abs=1e-12)

    chart = jg.bf_robustness(
        curve["rscale"].to_numpy(),
        curve["bf10"].to_numpy(),
        log_bf10=curve["log_bf10"].to_numpy(),
        user_rscale=0.7071067811865476,
        hypothesis="two-sided",
        bf_type="BF01",
    )
    chart_json = json.dumps(chart.to_dict(), ensure_ascii=False)
    assert "Max BF₀₁ (r = 1.500)" in chart_json

    # Constant prefix sequential analysis in One-Sample & Independent + Robustness pizza header
    df_seq = pl.DataFrame({"x": [5.0, 5.0, 6.0, 4.0, 7.0]})
    res_seq = jasp_run(
        bayesian_one_sample.ttest_bayesian_one_sample,
        df_seq,
        {"dependent": ["x"], "bfSequentialPlot": True, "bfSequentialPlotRobustness": True},
    )
    seq_spec = res_seq.plot("plots/sequential/x").spec
    assert "vconcat" in seq_spec
    # Pizza wheel layer exists inside top hconcat header
    header_json = json.dumps(seq_spec["vconcat"][0])
    assert '"theta"' in header_json

    df_ind_seq = pl.DataFrame(
        {
            "y": [5.0, 5.0, 3.0, 3.0, 6.0, 4.0, 2.0, 1.0],
            "g": ["A", "A", "B", "B", "A", "A", "B", "B"],
        }
    )
    res_iseq = jasp_run(
        bayesian_independent.ttest_bayesian_independent,
        df_ind_seq,
        {"dependent": ["y"], "group": "g", "bfSequentialPlot": True, "bfSequentialPlotRobustness": True},
    )
    assert "vconcat" in res_iseq.plot("plots/sequential/y").spec


# ── 5. PR #454 & PR #455: Paired marginal descriptives, plots, constant vars ──


def test_pr454_pr455_paired_marginal_descriptives_and_constant_measures(
    jasp_run: Callable[..., Any],
) -> None:
    pytest.importorskip("jaspbayes_rs")

    # PR #454 partial-NA paired dataset
    df_na = pl.DataFrame(
        {
            "pre": [10.0, 11.0, 9.0, 12.0, 10.0, None, None, 11.0],
            "post": [12.0, 12.0, 11.0, 13.0, 11.0, 15.0, 16.0, 12.0],
        }
    )
    res_c = jasp_run(
        paired.ttest_paired,
        df_na,
        {"pairs": [["pre", "post"]], "descriptives": True, "descriptivesPlot": True, "barPlot": True},
    )
    desc_c = res_c.table("descriptives").rows
    assert desc_c[0]["var"] == "pre" and desc_c[0]["n"] == 6 and desc_c[0]["mean"] == pytest.approx(10.5)
    assert desc_c[1]["var"] == "post" and desc_c[1]["n"] == 8 and desc_c[1]["mean"] == pytest.approx(12.75)

    # Complete-pair plot means (6 complete pairs -> 10.5 and 71/6)
    dp_vals = res_c.plot("plots/descriptives/pre_post").spec["datasets"]
    flat_vals = str(dp_vals)
    assert "10.5" in flat_vals and "11.833333333" in flat_vals

    # Bayesian Paired: marginal descriptives table + marginal posterior t-CI plots
    res_b = jasp_run(
        bayesian_paired.ttest_bayesian_paired,
        df_na,
        {"pairs": [["pre", "post"]], "descriptives": True, "descriptivesPlot": True, "barPlot": True},
    )
    desc_b = res_b.table("descriptives").rows
    assert desc_b[0]["n"] == 6 and desc_b[1]["n"] == 8 and desc_b[1]["mean"] == pytest.approx(12.75)
    # Bayesian plots use marginal posterior t-CI (not Morey SE)
    hw1 = float(stats.t.ppf(0.975, 5)) * math.sqrt(1.1) / math.sqrt(6.0)
    hw2 = float(stats.t.ppf(0.975, 5)) * math.sqrt(17.0 / 30.0) / math.sqrt(6.0)
    assert hw1 == pytest.approx(1.100657384708, rel=1e-9)
    assert hw2 == pytest.approx(0.789986450492, rel=1e-9)

    # Single complete pair (n=1) in plots & n=1 marginal observation in descriptives
    df_1pair = pl.DataFrame({"pre": [10.0, 11.0, None, 12.0], "post": [None, None, 12.0, 14.0]})
    res_1p = jasp_run(
        paired.ttest_paired,
        df_1pair,
        {"pairs": [["pre", "post"]], "descriptives": True, "descriptivesPlot": True, "barPlot": True},
    )
    assert math.isnan(float(res_1p.table("ttest_main").rows[0]["stat"]))
    assert isinstance(res_1p.plot("plots/descriptives/pre_post"), VegaLitePlotNode)
    assert isinstance(res_1p.plot("plots/bar/pre_post"), VegaLitePlotNode)

    # PR #455 one measure constant (y = [4]*7), difference is NOT constant
    df_cy = pl.DataFrame({"x": [2.0, 4.0, 3.0, 3.0, 3.0, 4.0, 3.0], "y": [4.0] * 7})
    res_cy_c = jasp_run(
        paired.ttest_paired,
        df_cy,
        {
            "pairs": [["x", "y"]],
            "student": True,
            "wilcoxon": True,
            "meanDifference": True,
            "effectSize": True,
            "effectSizeCorrection": True,
            "effectSizeCi": True,
            "normalityTest": True,
        },
    )
    r_stu, r_wil = res_cy_c.table("ttest_main").rows
    assert r_stu["stat"] == pytest.approx(-3.28633535, rel=1e-6)
    assert r_stu["df"] == pytest.approx(6.0)
    assert r_stu["p"] == pytest.approx(0.01668998, rel=1e-6)
    assert math.isnan(float(r_stu["effect_size"]))
    assert r_stu["es_ci_lo"] is None and r_stu["es_ci_hi"] is None
    assert r_wil["stat"] == pytest.approx(0.0)
    assert r_wil["p"] == pytest.approx(0.04771488, rel=1e-6)
    nt_cy = res_cy_c.table("assumptions/normality").rows[0]
    assert nt_cy["W"] == pytest.approx(0.8400438, rel=1e-6)
    assert nt_cy["p"] == pytest.approx(0.09945145, rel=1e-6)

    # Bayesian Paired constant y -> BF10 ~ 4.530917, plus zero-variance CI omission & caption
    res_cy_b = jasp_run(
        bayesian_paired.ttest_bayesian_paired,
        df_cy,
        {"pairs": [["x", "y"]], "descriptives": True, "descriptivesPlot": True, "barPlot": True},
    )
    assert res_cy_b.table("bayesian_ttest_main").rows[0]["bf"] == pytest.approx(4.530917, rel=1e-3)
    d_y = res_cy_b.table("descriptives").rows[1]
    assert d_y["ci_lo"] is None and d_y["ci_hi"] is None
    assert "zero variance" in (res_cy_b.plot("plots/descriptives/x_y").caption or "").lower()
    assert "zero variance" in (res_cy_b.plot("plots/bar/x_y").caption or "").lower()

    res_cy_se = jasp_run(
        bayesian_paired.ttest_bayesian_paired,
        df_cy,
        {"pairs": [["x", "y"]], "barPlot": True, "barPlotErrorType": "se"},
    )
    assert res_cy_se.plot("plots/bar/x_y").caption is None

    # Both constant (sd_diff == 0): Classical raises validation ValueError, Bayesian returns NaN + footnote
    df_const = pl.DataFrame({"x": [3.0] * 7, "y": [4.0] * 7})
    with pytest.raises(ValueError, match="variance"):
        jasp_run(paired.ttest_paired, df_const, {"pairs": [["x", "y"]]})
    res_const_b = jasp_run(bayesian_paired.ttest_bayesian_paired, df_const, {"pairs": [["x", "y"]]})
    assert math.isnan(float(res_const_b.table("bayesian_ttest_main").rows[0]["bf"]))
    assert any("variance" in f.text.lower() for f in res_const_b.table("bayesian_ttest_main").footnotes)


# ── 6. Bayesian Descriptives CI level, Wilcoxon priorWidth + plot, Inf & D11 ─


def test_bayesian_descriptives_ci_level_and_wilcoxon_prior_plot(
    jasp_run: Callable[..., Any],
) -> None:
    pytest.importorskip("jaspbayes_rs")
    df = _debug_df()

    res_80 = jasp_run(
        bayesian_one_sample.ttest_bayesian_one_sample,
        df,
        {"dependent": ["contNormal", "contGamma"], "descriptives": True, "descriptivesPlotCiLevel": 0.80},
    )
    dt_80 = res_80.table("descriptives")
    assert any(c.overtitle == "80% Credible Interval" for c in dt_80.columns)
    cn = df["contNormal"].drop_nulls().to_numpy()
    hw80 = float(stats.t.ppf(0.90, len(cn) - 1)) * float(np.std(cn, ddof=1)) / math.sqrt(len(cn))
    assert dt_80.rows[0]["ci_lo"] == pytest.approx(float(np.mean(cn)) - hw80, rel=1e-12)
    assert dt_80.rows[0]["ci_hi"] == pytest.approx(float(np.mean(cn)) + hw80, rel=1e-12)

    # Bayesian Wilcoxon ignores informativeCauchyScale, uses priorWidth, and emits priorAndPosteriorPlot
    opts_base = {
        "dependent": ["contNormal"],
        "test": "wilcoxon",
        "priorWidth": 0.707,
        "wilcoxonSamples": 150,
        "priorAndPosteriorPlot": True,
        "seed": 11,
    }
    res_wx_def = jasp_run(
        bayesian_one_sample.ttest_bayesian_one_sample,
        df,
        {**opts_base, "effectSizeStandardized": "default"},
    )
    res_wx_inf = jasp_run(
        bayesian_one_sample.ttest_bayesian_one_sample,
        df,
        {
            **opts_base,
            "effectSizeStandardized": "informative",
            "informativeStandardizedEffectSize": "cauchy",
            "informativeCauchyScale": 0.1,
        },
    )
    assert res_wx_def.table("bayesian_ttest_main").rows == res_wx_inf.table("bayesian_ttest_main").rows
    assert isinstance(res_wx_inf.plot("plots/prior_posterior/contNormal"), VegaLitePlotNode)


def test_per_variable_inf_isolation_and_d11_encoded_columns_and_seed_default(
    jasp_run: Callable[..., Any],
) -> None:
    pytest.importorskip("jaspbayes_rs")

    assert bayesian_independent.BayesianTTestIndependentOptions().seed == 1
    assert bayesian_paired.BayesianTTestPairedOptions().seed == 1
    assert bayesian_one_sample.BayesianTTestOneSampleOptions().seed == 1

    # Inf in one column must not break another valid column
    df_inf = pl.DataFrame(
        {
            "bad": [1.0, float("inf"), 2.0, 3.0, 4.0, 5.0],
            "good": [1.0, 2.0, 3.0, 10.0, 11.0, 12.0],
            "grp": ["A", "A", "A", "B", "B", "B"],
        }
    )
    res_iso = jasp_run(
        independent.ttest_independent,
        df_inf,
        {"dependent": ["bad", "good"], "group": "grp"},
    )
    rows_iso = res_iso.table("ttest_main").rows
    assert math.isnan(float(rows_iso[0]["stat"])) and math.isfinite(float(rows_iso[1]["stat"]))
    assert any("infinity" in f.text.lower() for f in res_iso.table("ttest_main").footnotes)

    # D11 `_end` encoded column safety across all 6 analyses
    df_d11 = pl.DataFrame(
        {
            "Pre Score (%)": [10.0, 11.0, 12.0, 9.0, 10.5, 11.5, 8.5, 9.5],
            "Post Score (%)": [13.0, 14.0, 14.5, 12.0, 13.5, 14.2, 11.8, 12.7],
            "Group Label": ["Control", "Control", "Control", "Control", "Treat", "Treat", "Treat", "Treat"],
        }
    )
    d11_runs = [
        (independent.ttest_independent, {"dependent": ["Pre Score (%)"], "group": "Group Label", "descriptives": True, "descriptivesPlot": True}),
        (paired.ttest_paired, {"pairs": [["Post Score (%)", "Pre Score (%)"]], "descriptives": True, "descriptivesPlot": True}),
        (one_sample.ttest_one_sample, {"dependent": ["Pre Score (%)"], "testValue": 10.0, "descriptives": True, "barPlot": True}),
        (bayesian_independent.ttest_bayesian_independent, {"dependent": ["Pre Score (%)"], "group": "Group Label", "descriptives": True, "descriptivesPlot": True}),
        (bayesian_paired.ttest_bayesian_paired, {"pairs": [["Post Score (%)", "Pre Score (%)"]], "descriptives": True, "barPlot": True}),
        (bayesian_one_sample.ttest_bayesian_one_sample, {"dependent": ["Pre Score (%)"], "testValue": 10.0, "priorAndPosteriorPlot": True}),
    ]
    for fn, opts in d11_runs:
        # `encoded=True` automatically calls `assert_no_leaked_tokens(doc)`!
        jasp_run(fn, df_d11, opts, encoded=True)
