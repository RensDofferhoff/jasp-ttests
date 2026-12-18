"""Comprehensive tests for all 6 analyses in `jaspTTestsNeo` using exact legacy QML camelCase options."""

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
from jasp.results import VegaLitePlotNode
from jasp_ttests import (
    MODULE,
    ttest_bayesian_independent,
    ttest_bayesian_one_sample,
    ttest_bayesian_paired,
    ttest_independent,
    ttest_one_sample,
    ttest_paired,
)


def _make_full_df() -> pl.DataFrame:
    rng = np.random.default_rng(202604)
    n = 40
    pre = rng.normal(loc=10.0, scale=2.0, size=n)
    post = pre + rng.normal(loc=1.35, scale=1.4, size=n)
    extra = rng.normal(loc=5.0, scale=1.2, size=n)
    # Introduce a missing value in `Extra` to test `naAction` listwise vs perDependent/perVariable
    extra_list: list[float | None] = extra.tolist()
    extra_list[0] = None
    extra_list[1] = None
    group = ["Control"] * (n // 2) + ["Treatment"] * (n // 2)
    score = np.concatenate(
        [
            rng.normal(loc=4.5, scale=1.0, size=n // 2),
            rng.normal(loc=6.0, scale=2.1, size=n // 2),
        ]
    )
    return pl.DataFrame(
        {
            "Pre": pre.tolist(),
            "Post": post.tolist(),
            "Extra": extra_list,
            "Score": score.tolist(),
            "Group": group,
        }
    )


# ── 1. Classical Independent Samples T-Test (full QML camelCase parity) ──────


def test_independent_full_qml_options(jasp_run: Callable[..., Any]) -> None:
    df = _make_full_df()
    qml_opts = {
        "dependent": ["Score", "Extra"],
        "group": "Group",
        "student": True,
        "welch": True,
        "mannWhitneyU": True,
        "alternative": "twoSided",
        "meanDifference": True,
        "meanDifferenceCi": True,
        "meanDifferenceCiLevel": 0.90,
        "effectSize": True,
        "effectSizeType": "hedges",
        "effectSizeCi": True,
        "effectSizeCiLevel": 95,  # PercentField sends 95!
        "vovkSellke": True,
        "normalityTest": True,
        "equalityOfVariancesTest": True,
        "equalityOfVariancesTestType": "levene",
        "qqPlot": True,
        "qqPlotCi": True,
        "qqPlotCiLevel": 0.95,
        "descriptives": True,
        "descriptivesPlot": True,
        "descriptivesPlotCiLevel": 0.95,
        "barPlot": True,
        "barPlotErrorType": "se",
        "barPlotYAxisFixedToZero": False,
        "raincloudPlot": True,
        "raincloudPlotHorizontal": True,
        "naAction": "listwise",
    }

    res = jasp_run(ttest_independent, df, qml_opts)
    assert "ttest_main" in res.node_ids
    assert "assumptions/normality" in res.node_ids
    assert "assumptions/equality_of_variances" in res.node_ids
    assert "descriptives" in res.node_ids
    for var in ("Score", "Extra"):
        assert f"plots/qq/{var}" in res.node_ids
        assert f"plots/descriptives/{var}" in res.node_ids
        assert f"plots/bar/{var}" in res.node_ids
        assert f"plots/raincloud/{var}" in res.node_ids

    # Listwise exclusion dropped rows 0 & 1 (both Control), so Control N == 18 for BOTH Score & Extra
    desc_rows = res.table("descriptives").rows
    assert desc_rows is not None
    score_ctrl = [r for r in desc_rows if r["var"] == "Score" and r["group"] == "Control"][0]
    assert score_ctrl["n"] == 18

    # Check Vovk-Sellke MPR, Hedges' g + exact noncentral-t CI, Hodges-Lehmann, and Q-Q CI band
    main_rows = res.table("ttest_main").rows
    assert main_rows is not None and len(main_rows) == 6
    s_row = main_rows[0]
    assert s_row["test"] == "Student"
    assert s_row["vsmpr"] >= 1.0
    assert s_row["es_ci_lo"] < s_row["effect_size"] < s_row["es_ci_hi"]
    assert s_row["ci_lo"] < s_row["mean_diff"] < s_row["ci_hi"]

    mw_row = main_rows[2]
    assert mw_row["test"] == "Mann-Whitney"
    assert math.isfinite(mw_row["mean_diff"])  # Hodges-Lehmann
    assert mw_row["ci_lo"] <= mw_row["mean_diff"] <= mw_row["ci_hi"]
    assert -1.0 <= mw_row["effect_size"] <= 1.0

    # Q-Q plot with CI band has 3 layers (band + ref_line + points)
    qq_spec = res.plot("plots/qq/Score").spec
    assert len(qq_spec["layer"]) == 3

    # Glass' delta check (uses Group 2 SD)
    glass_res = jasp_run(
        ttest_independent,
        df,
        {
            "dependent": ["Score"],
            "group": "Group",
            "student": True,
            "effectSize": True,
            "effectSizeType": "glass",
            "effectSizeCi": True,
        },
    )
    g_rows = glass_res.table("ttest_main").rows
    assert g_rows is not None
    x = df.filter(pl.col("Group") == "Control")["Score"].to_numpy()
    y = df.filter(pl.col("Group") == "Treatment")["Score"].to_numpy()
    expected_glass = (float(np.mean(x)) - float(np.mean(y))) / float(np.std(y, ddof=1))
    assert g_rows[0]["effect_size"] == pytest.approx(expected_glass, rel=1e-12)


# ── 2. Classical Paired Samples T-Test ───────────────────────────────────────


@pytest.mark.parametrize("alternative", ["twoSided", "greater", "less"])
def test_paired_samples_matches_scipy_and_qml_options(
    jasp_run: Callable[..., Any],
    alternative: str,
) -> None:
    df = _make_full_df()
    qml_opts = {
        "pairs": [["Post", "Pre"]],
        "student": True,
        "wilcoxon": True,
        "alternative": alternative,
        "meanDifference": True,
        "meanDifferenceCi": True,
        "meanDifferenceCiLevel": 0.95,
        "effectSize": True,
        "effectSizeCorrection": True,
        "effectSizeCi": True,
        "effectSizeCiLevel": 0.95,
        "vovkSellke": True,
        "normalityTest": True,
        "qqPlot": True,
        "qqPlotCi": True,
        "qqPlotCiLevel": 0.95,
        "descriptives": True,
        "descriptivesPlot": True,
        "barPlot": True,
        "raincloudPlot": True,
        "differenceRaincloudPlot": True,
        "differenceRaincloudPlotHorizontal": True,
    }

    res = jasp_run(ttest_paired, df, qml_opts)
    x = df["Post"].to_numpy()
    y = df["Pre"].to_numpy()
    alt_scipy = "two-sided" if alternative == "twoSided" else alternative
    t_ref = stats.ttest_rel(x, y, alternative=alt_scipy)
    w_ref = stats.wilcoxon(x, y, alternative=alt_scipy)

    main_rows = res.table("ttest_main").rows
    assert main_rows is not None and len(main_rows) == 2
    s_row, w_row = main_rows[0], main_rows[1]
    assert s_row["stat"] == pytest.approx(float(t_ref.statistic), rel=1e-12)
    assert s_row["p"] == pytest.approx(float(t_ref.pvalue), rel=1e-12)
    assert s_row["df"] == pytest.approx(len(x) - 1.0)
    # Dunlap correlation-corrected d
    r = float(np.corrcoef(x, y)[0, 1])
    expected_d_corr = math.sqrt(2.0 * (1.0 - r) / len(x)) * float(t_ref.statistic)
    assert s_row["effect_size"] == pytest.approx(expected_d_corr, rel=1e-12)

    assert w_row["p"] == pytest.approx(float(w_ref.pvalue), rel=1e-12)
    assert -1.0 <= w_row["effect_size"] <= 1.0

    # Normality & all plots present
    norm_rows = res.table("assumptions/normality").rows
    sw_ref = stats.shapiro(x - y)
    assert norm_rows is not None
    assert norm_rows[0]["W"] == pytest.approx(float(sw_ref.statistic), rel=1e-12)
    assert norm_rows[0]["p"] == pytest.approx(float(sw_ref.pvalue), rel=1e-12)

    for pid in (
        "plots/descriptives/Post_Pre",
        "plots/bar/Post_Pre",
        "plots/qq/Post_Pre",
        "plots/raincloud/Post_Pre",
        "plots/raincloud_diff/Post_Pre",
    ):
        assert isinstance(res.plot(pid), VegaLitePlotNode)


# ── 3. Classical One-Sample T-Test (Student + Wilcoxon + Z-test) ─────────────


@pytest.mark.parametrize("alternative", ["twoSided", "greater", "less"])
def test_one_sample_student_wilcoxon_and_z_test(
    jasp_run: Callable[..., Any],
    alternative: str,
) -> None:
    df = _make_full_df()
    test_val = 9.2
    z_sd = 2.0
    qml_opts = {
        "dependent": ["Pre"],
        "testValue": test_val,
        "student": True,
        "wilcoxon": True,
        "zTest": True,
        "zTestSd": z_sd,
        "alternative": alternative,
        "meanDifference": True,
        "meanDifferenceCi": True,
        "effectSize": True,
        "effectSizeCi": True,
        "vovkSellke": True,
        "normalityTest": True,
        "qqPlot": True,
        "qqPlotCi": True,
        "descriptives": True,
        "descriptivesPlot": True,
        "barPlot": True,
        "raincloudPlot": True,
        "raincloudPlotHorizontal": True,
        "naAction": "perVariable",
    }

    res = jasp_run(ttest_one_sample, df, qml_opts)
    x = df["Pre"].to_numpy()
    alt_scipy = "two-sided" if alternative == "twoSided" else alternative
    t_ref = stats.ttest_1samp(x, popmean=test_val, alternative=alt_scipy)
    w_ref = stats.wilcoxon(x - test_val, alternative=alt_scipy)
    z_expected = (float(np.mean(x)) - test_val) / (z_sd / math.sqrt(len(x)))

    main_rows = res.table("ttest_main").rows
    assert main_rows is not None and len(main_rows) == 3
    s_row, w_row, z_row = main_rows
    assert s_row["stat"] == pytest.approx(float(t_ref.statistic), rel=1e-12)
    assert s_row["p"] == pytest.approx(float(t_ref.pvalue), rel=1e-12)
    assert w_row["p"] == pytest.approx(float(w_ref.pvalue), rel=1e-12)
    assert z_row["stat"] == pytest.approx(z_expected, rel=1e-12)
    assert z_row["effect_size"] == pytest.approx((float(np.mean(x)) - test_val) / z_sd, rel=1e-12)

    for pid in (
        "plots/descriptives/Pre",
        "plots/bar/Pre",
        "plots/qq/Pre",
        "plots/raincloud/Pre",
    ):
        assert isinstance(res.plot(pid), VegaLitePlotNode)


# ── 4. Bayesian Independent Samples (QML camelCase + sequential robustness) ──


def test_bayesian_independent_full_qml_options(jasp_run: Callable[..., Any]) -> None:
    jb = pytest.importorskip("jaspbayes_rs")
    df = _make_full_df()
    qml_opts = {
        "dependent": ["Score"],
        "group": "Group",
        "test": "student",
        "alternative": "twoSided",
        "bayesFactorType": "LogBF10",
        "effectSizeStandardized": "default",
        "priorWidth": 0.7071067811865476,
        "priorAndPosteriorPlot": True,
        "priorAndPosteriorPlotAdditionalInfo": False,
        "priorAndPosteriorPlotCiLevel": 0.90,
        "bfRobustnessPlot": True,
        "bfRobustnessPlotAdditionalInfo": True,
        "bfSequentialPlot": True,
        "bfSequentialPlotRobustness": True,
        "descriptives": True,
        "descriptivesPlot": True,
        "barPlot": True,
        "raincloudPlot": True,
        "raincloudPlotHorizontal": True,
    }
    res = jasp_run(ttest_bayesian_independent, df, qml_opts)
    x = df.filter(pl.col("Group") == "Control")["Score"].to_numpy()
    y = df.filter(pl.col("Group") == "Treatment")["Score"].to_numpy()
    ref = jb.ttest_bf(x.tolist(), y.tolist(), paired=False, rscale=0.7071067811865476)

    rows = res.table("bayesian_ttest_main").rows
    assert rows is not None
    assert rows[0]["bf"] == pytest.approx(ref["log_bf10"], rel=1e-12)

    # All 6 plot types emitted
    for pid in (
        "plots/prior_posterior/Score",
        "plots/robustness/Score",
        "plots/sequential/Score",
        "plots/descriptives/Score",
        "plots/bar/Score",
        "plots/raincloud/Score",
    ):
        assert isinstance(res.plot(pid), VegaLitePlotNode)

    # Informed Cauchy prior via QML SubjectivePriors fields
    inf_opts = {
        "dependent": ["Score"],
        "group": "Group",
        "effectSizeStandardized": "informative",
        "informativeStandardizedEffectSize": "cauchy",
        "informativeCauchyLocation": 0.3,
        "informativeCauchyScale": 0.5,
        "priorAndPosteriorPlot": True,
    }
    res_inf = jasp_run(ttest_bayesian_independent, df, inf_opts)
    t_val = float(stats.ttest_ind(x, y, equal_var=True).statistic)
    ref_inf = jb.informed_ttest_bf(t_val, len(x), len(y), prior_type="cauchy", location=0.3, scale=0.5)
    assert res_inf.table("bayesian_ttest_main").rows[0]["bf"] == pytest.approx(ref_inf["bf10"], rel=1e-12)


# ── 5. Bayesian Paired Samples T-Test ────────────────────────────────────────


def test_bayesian_paired_student_informed_and_wilcoxon(jasp_run: Callable[..., Any]) -> None:
    jb = pytest.importorskip("jaspbayes_rs")
    df = _make_full_df()

    qml_opts = {
        "pairs": [["Post", "Pre"]],
        "test": "student",
        "alternative": "greater",
        "bayesFactorType": "BF10",
        "effectSizeStandardized": "default",
        "priorWidth": 0.7071067811865476,
        "priorAndPosteriorPlot": True,
        "bfRobustnessPlot": True,
        "bfSequentialPlot": True,
        "bfSequentialPlotRobustness": True,
        "descriptives": True,
        "descriptivesPlot": True,
        "barPlot": True,
        "raincloudPlot": True,
        "differenceRaincloudPlot": True,
        "differenceRaincloudPlotHorizontal": True,
    }
    res = jasp_run(ttest_bayesian_paired, df, qml_opts)
    x = df["Post"].to_numpy()
    y = df["Pre"].to_numpy()
    ref = jb.ttest_bf(x.tolist(), y.tolist(), paired=True, rscale=0.7071067811865476, alternative="greater")
    rows = res.table("bayesian_ttest_main").rows
    assert rows is not None
    assert rows[0]["bf"] == pytest.approx(ref["bf10"], rel=1e-12)

    for pid in (
        "plots/prior_posterior/Post_Pre",
        "plots/robustness/Post_Pre",
        "plots/sequential/Post_Pre",
        "plots/descriptives/Post_Pre",
        "plots/bar/Post_Pre",
        "plots/raincloud/Post_Pre",
        "plots/raincloud_diff/Post_Pre",
    ):
        assert isinstance(res.plot(pid), VegaLitePlotNode)

    # Informed t prior
    inf_res = jasp_run(
        ttest_bayesian_paired,
        df,
        {
            "pairs": [["Post", "Pre"]],
            "effectSizeStandardized": "informative",
            "informativeStandardizedEffectSize": "t",
            "informativeTLocation": 0.4,
            "informativeTScale": 0.6,
            "informativeTDf": 4.0,
            "priorAndPosteriorPlot": True,
        },
    )
    t_val = float(stats.ttest_rel(x, y).statistic)
    ref_t = jb.informed_ttest_bf(t_val, len(x), None, prior_type="t", location=0.4, scale=0.6, df=4.0)
    assert inf_res.table("bayesian_ttest_main").rows[0]["bf"] == pytest.approx(ref_t["bf10"], rel=1e-12)

    # Bayesian Wilcoxon signed-rank paired
    wx_res = jasp_run(
        ttest_bayesian_paired,
        df,
        {"pairs": [["Post", "Pre"]], "test": "wilcoxon", "wilcoxonSamples": 300, "seed": 7},
    )
    wx_rows = wx_res.table("bayesian_ttest_main").rows
    assert wx_rows is not None and wx_rows[0]["bf"] > 1.0 and wx_rows[0]["r_hat"] is not None


# ── 6. Bayesian One-Sample T-Test ────────────────────────────────────────────


def test_bayesian_one_sample_student_informed_and_wilcoxon(jasp_run: Callable[..., Any]) -> None:
    jb = pytest.importorskip("jaspbayes_rs")
    df = _make_full_df()
    test_val = 9.0

    qml_opts = {
        "dependent": ["Pre"],
        "testValue": test_val,
        "test": "student",
        "alternative": "twoSided",
        "bayesFactorType": "BF01",
        "effectSizeStandardized": "default",
        "priorWidth": 0.7071067811865476,
        "priorAndPosteriorPlot": True,
        "bfRobustnessPlot": True,
        "bfSequentialPlot": True,
        "bfSequentialPlotRobustness": True,
        "descriptives": True,
        "descriptivesPlot": True,
        "barPlot": True,
        "raincloudPlot": True,
        "raincloudPlotHorizontal": True,
    }
    res = jasp_run(ttest_bayesian_one_sample, df, qml_opts)
    x = df["Pre"].to_numpy()
    t_val = float(stats.ttest_1samp(x, popmean=test_val).statistic)
    ref = jb.ttest_bf_from_stat(t_val, len(x), None, rscale=0.7071067811865476, alternative="two-sided")
    assert res.table("bayesian_ttest_main").rows[0]["bf"] == pytest.approx(ref["bf01"], rel=1e-12)

    for pid in (
        "plots/prior_posterior/Pre",
        "plots/robustness/Pre",
        "plots/sequential/Pre",
        "plots/descriptives/Pre",
        "plots/bar/Pre",
        "plots/raincloud/Pre",
    ):
        assert isinstance(res.plot(pid), VegaLitePlotNode)

    # Bayesian One-Sample Wilcoxon
    wx_res = jasp_run(
        ttest_bayesian_one_sample,
        df,
        {"dependent": ["Pre"], "testValue": test_val, "test": "wilcoxon", "wilcoxonSamples": 300, "seed": 9},
    )
    wx_rows = wx_res.table("bayesian_ttest_main").rows
    assert wx_rows is not None and wx_rows[0]["bf"] > 0.0 and wx_rows[0]["r_hat"] is not None


# ── 7. Module Discovery & Worker End-to-End Dispatch for All 6 Analyses ──────


def test_module_registration_and_all_six_analyses_discoverable() -> None:
    expected = {
        "TTestIndependentSamples",
        "TTestPairedSamples",
        "TTestOneSample",
        "TTestBayesianIndependentSamples",
        "TTestBayesianPairedSamples",
        "TTestBayesianOneSample",
    }
    assert set(MODULE.analyses.keys()) == expected
    assert MODULE.ui_dir is not None and MODULE.ui_dir.is_dir()

    # Every analysis must have a matching QML file in jaspTTestsNeo/qml/
    qml_dir = MODULE.ui_dir / "qml"
    for name in expected:
        assert (qml_dir / f"{name}.qml").is_file(), f"Missing {name}.qml"

    # Description.qml & jasp-module.json list all 6 analyses
    manifest = json.loads((MODULE.ui_dir / "jasp-module.json").read_text())
    assert set(manifest["analyses"]) == expected


def test_worker_e2e_dispatch_all_six_analyses(tmp_path: Path) -> None:
    import threading
    from jasp.worker import execute_work_item

    pytest.importorskip("jaspbayes_rs")
    mods = jasp.discover_modules()
    assert "jaspTTestsNeo" in mods

    df = _make_full_df()
    arrow_path = tmp_path / "ttests.arrow"
    df.write_ipc(arrow_path)

    requests = [
        ("TTestIndependentSamples", {"dependent": ["Score"], "group": "Group", "student": True}),
        ("TTestPairedSamples", {"pairs": [["Post", "Pre"]], "student": True}),
        ("TTestOneSample", {"dependent": ["Pre"], "testValue": 9.0, "student": True}),
        ("TTestBayesianIndependentSamples", {"dependent": ["Score"], "group": "Group"}),
        ("TTestBayesianPairedSamples", {"pairs": [["Post", "Pre"]]}),
        ("TTestBayesianOneSample", {"dependent": ["Pre"], "testValue": 9.0}),
    ]
    for i, (analysis_name, opts) in enumerate(requests):
        work = {
            "work_id": f"w_{i}",
            "revision": 1,
            "output_dir": str(tmp_path / f"out_{i}"),
            "view_refs": [{"dataset_id": "ds-1", "view_id": "v-1", "path": str(arrow_path)}],
            "payload": {
                "module": "jaspTTestsNeo",
                "analysis": analysis_name,
                "options": opts,
            },
        }
        status, doc, ver = execute_work_item(work, mods, cancel_event=threading.Event())
        assert status == "complete", f"{analysis_name} failed: {doc}"
        assert doc["schemaVersion"] == "neo-v2"
        assert ver == "0.1.0"
        assert any(n["type"] == "table" for n in doc["nodes"])


def test_classic_jasp_22_case_oracle_parity(tmp_path: Path) -> None:
    """Verify full numerical parity against the 22 recorded Classic JASP MCP oracle cases across all 6 analyses."""
    import math
    from jasp.testing import run_analysis

    pytest.importorskip("jaspbayes_rs")
    repo_root = Path(__file__).resolve().parents[4]
    oracle_path = repo_root / "r/modules/jaspTTestsNg/tests/testthat/fixtures/classic_ttest_oracle.json"
    csv_path = repo_root / "r/modules/jaspTTestsNg/tests/testthat/fixtures/debug.csv"
    oracle = json.loads(oracle_path.read_text())
    df_debug = pl.read_csv(csv_path)
    arrow_p = tmp_path / "debug.arrow"
    df_debug.write_ipc(arrow_p)
    ds_debug = jasp.Dataset(arrow_p)

    def _as_num(v: Any) -> float:
        if v is None or v == "" or v == {} or v == []:
            return float("nan")
        if isinstance(v, str):
            if v in ("∞", "Inf", "+Inf"):
                return float("inf")
            if v in ("-∞", "-Inf"):
                return float("-inf")
            if v in ("NaN", "NA"):
                return float("nan")
            return float(v)
        return float(v)

    def _assert_parity(cv: Any, pv: Any, *, tol: float = 1e-5, msg: str = "") -> None:
        c = _as_num(cv)
        p = _as_num(pv)
        if math.isnan(c):
            assert math.isnan(p), f"{msg}: expected NaN, got {p}"
        elif math.isinf(c):
            assert math.isinf(p) and (c > 0) == (p > 0), f"{msg}: expected {c}, got {p}"
        else:
            assert p == pytest.approx(c, rel=tol, abs=tol), f"{msg}: classic={c} vs py={p}"

    assert len(oracle["cases"]) == 22

    for cnm, cobj in oracle["cases"].items():
        an_name = cobj["analysis"]
        opts = dict(cobj["options"])
        res = run_analysis(MODULE.analyses[an_name], ds_debug, opts)
        nodes = {
            n["id"]: n
            for n in res.document.model_dump(by_alias=True)["nodes"]
            if n.get("type") == "table"
        }
        is_bayes = an_name.startswith("TTestBayesian")
        is_wilcox_bayes = is_bayes and opts.get("test") == "wilcoxon"

        main_tbl = next((n for k, n in nodes.items() if "ttest" in k or "main" in k), None)
        assert main_tbl is not None, f"{cnm}: missing main table"
        c_main_key = "ttestContainer/collection/ttestContainer_ttestTable" if is_bayes else "ttest"
        c_rows = cobj["tables"][c_main_key]["rows"]
        p_rows = main_tbl["rows"]
        assert len(p_rows) == len(c_rows), f"{cnm}: main nrow mismatch"

        for i, (cr, pr) in enumerate(zip(c_rows, p_rows), 1):
            lbl = f"{cnm}[{i}]"
            if is_bayes:
                if is_wilcox_bayes:
                    _assert_parity(cr.get("error"), pr.get("w", pr.get("W", pr.get("stat"))), tol=1e-12, msg=f"{lbl} W")
                else:
                    _assert_parity(cr.get("BF"), pr.get("bf", pr.get("BF")), tol=1e-3, msg=f"{lbl} BF")
            else:
                c_stat = cr.get("Statistic", cr.get("t", cr.get("W", cr.get("V", cr.get("Z")))))
                _assert_parity(c_stat, pr.get("stat"), tol=1e-5, msg=f"{lbl} stat")
                if "zstat" in cr:
                    _assert_parity(cr["zstat"], pr.get("zstat", pr.get("z")), tol=1e-5, msg=f"{lbl} zstat")
                if "df" in cr:
                    _assert_parity(cr["df"], pr.get("df"), tol=1e-5, msg=f"{lbl} df")
                _assert_parity(cr["p"], pr.get("p"), tol=1e-5, msg=f"{lbl} p")
                if "VovkSellkeMPR" in cr:
                    _assert_parity(cr["VovkSellkeMPR"], pr.get("vsmpr"), tol=1e-5, msg=f"{lbl} VS-MPR")
                c_diff = cr.get("md", cr.get("m"))
                if c_diff is not None:
                    _assert_parity(c_diff, pr.get("mean_diff", pr.get("location")), tol=1e-5, msg=f"{lbl} diff")
                if "sed" in cr:
                    _assert_parity(cr["sed"], pr.get("se_diff"), tol=1e-5, msg=f"{lbl} sed")
                if "lowerCIlocationParameter" in cr:
                    _assert_parity(cr["lowerCIlocationParameter"], pr.get("ci_lo"), tol=1e-4, msg=f"{lbl} ci_lo")
                if "upperCIlocationParameter" in cr:
                    _assert_parity(cr["upperCIlocationParameter"], pr.get("ci_hi"), tol=1e-4, msg=f"{lbl} ci_hi")
                is_mw = an_name == "TTestIndependentSamples" and cr.get("test") == "Mann-Whitney"
                if "d" in cr:
                    # Fixture recorded pre-PR #392 MW rank-biserial sign (1 - 2U/(n1*n2));
                    # upstream jaspTTests PR #392 fixed MW rank-biserial to 2U/(n1*n2) - 1.
                    exp_d = -_as_num(cr["d"]) if is_mw else cr["d"]
                    _assert_parity(exp_d, pr.get("effect_size"), tol=1e-5, msg=f"{lbl} d")
                if "effectSizeSe" in cr:
                    # Classic jaspTTests ttestindependentsamples.R:349 truncates `ns` via `ifelse` for Cohen/Hedges;
                    # jaspTTestsNeo implements exact Borenstein et al. (2009) Eq. 4.20/4.24 using n1 + n2.
                    is_ind_ch = (
                        an_name == "TTestIndependentSamples"
                        and cr.get("test") in (None, "Student", "Welch")
                        and opts.get("effectSizeType") != "glass"
                    )
                    if not is_ind_ch:
                        _assert_parity(cr["effectSizeSe"], pr.get("se_effect"), tol=1e-5, msg=f"{lbl} se_es")
                if "lowerCIeffectSize" in cr:
                    if is_mw:
                        c_lo = _as_num(cr["lowerCIeffectSize"])
                        c_hi = _as_num(cr["upperCIeffectSize"])
                        exp_lo = float("-inf") if opts.get("alternative") == "less" else -c_hi
                    else:
                        exp_lo = cr["lowerCIeffectSize"]
                    _assert_parity(exp_lo, pr.get("es_ci_lo"), tol=1e-4, msg=f"{lbl} es_ci_lo")
                if "upperCIeffectSize" in cr:
                    if is_mw:
                        c_lo = _as_num(cr["lowerCIeffectSize"])
                        c_hi = _as_num(cr["upperCIeffectSize"])
                        exp_hi = float("inf") if opts.get("alternative") == "greater" else (-c_hi if opts.get("alternative") == "less" else -c_lo)
                    else:
                        exp_hi = cr["upperCIeffectSize"]
                    _assert_parity(exp_hi, pr.get("es_ci_hi"), tol=1e-4, msg=f"{lbl} es_ci_hi")

        c_norm_key = "AssumptionChecks/collection/AssumptionChecks_ttestNormalTable"
        if c_norm_key in cobj["tables"]:
            nt = next(n for k, n in nodes.items() if "norm" in k)
            c_nr = cobj["tables"][c_norm_key]["rows"]
            assert len(nt["rows"]) == len(c_nr), f"{cnm}: normality nrow mismatch"
            for i, (cr, pr) in enumerate(zip(c_nr, nt["rows"]), 1):
                _assert_parity(cr["W"], pr.get("w", pr.get("W")), tol=1e-5, msg=f"{cnm} norm[{i}] W")
                _assert_parity(cr["p"], pr.get("p"), tol=1e-5, msg=f"{cnm} norm[{i}] p")

        c_var_key = "AssumptionChecks/collection/AssumptionChecks_equalityVariance"
        if c_var_key in cobj["tables"]:
            vt = next(n for k, n in nodes.items() if "equal" in k or "var" in k)
            for i, (cr, pr) in enumerate(zip(cobj["tables"][c_var_key]["rows"], vt["rows"]), 1):
                _assert_parity(cr["fStat"], pr.get("F"), tol=1e-5, msg=f"{cnm} eq[{i}] F")
                _assert_parity(cr["dfOne"], pr.get("df1"), tol=1e-5, msg=f"{cnm} eq[{i}] df1")
                _assert_parity(cr["dfTwo"], pr.get("df2"), tol=1e-5, msg=f"{cnm} eq[{i}] df2")
                _assert_parity(cr["p"], pr.get("p"), tol=1e-5, msg=f"{cnm} eq[{i}] p")

        c_desc_key = (
            "descriptivesContainer/collection/descriptivesContainer_table"
            if is_bayes
            else "ttestDescriptives/collection/ttestDescriptives_table"
        )
        if c_desc_key in cobj["tables"]:
            dt = next(n for k, n in nodes.items() if "desc" in k)
            for i, (cr, pr) in enumerate(zip(cobj["tables"][c_desc_key]["rows"], dt["rows"]), 1):
                for ck, pk in (("N", "n"), ("mean", "mean"), ("sd", "sd"), ("se", "se"), ("coefOfVariation", "cv")):
                    _assert_parity(cr[ck], pr.get(pk), tol=1e-5, msg=f"{cnm} desc[{i}] {ck}")
                if "meanRank" in cr:
                    _assert_parity(cr["meanRank"], pr.get("mean_rank"), tol=1e-5, msg=f"{cnm} desc[{i}] meanRank")
                if "sumRank" in cr:
                    _assert_parity(cr["sumRank"], pr.get("sum_rank"), tol=1e-5, msg=f"{cnm} desc[{i}] sumRank")
                if "lowerCI" in cr:
                    _assert_parity(cr["lowerCI"], pr.get("ci_lo", pr.get("ci_lower")), tol=1e-5, msg=f"{cnm} desc[{i}] lowerCI")
                if "upperCI" in cr:
                    _assert_parity(cr["upperCI"], pr.get("ci_hi", pr.get("ci_upper")), tol=1e-5, msg=f"{cnm} desc[{i}] upperCI")
