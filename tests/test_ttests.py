"""End-to-end, unit, edge-case, and Hypothesis property-based tests for `jasp-ttests`."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

import jasp
from jasp.results import DataNode, TableNode, VegaLitePlotNode
from jasp_ttests import (
    BayesianTTestIndependentOptions,
    TTestIndependentOptions,
    ttest_bayesian_independent,
    ttest_independent,
)
from jasp_ttests.bayesian_independent import compute_posterior_curve, compute_robustness_curve
from jasp_ttests.independent import GroupSplit, fit_student_ttest, fit_welch_ttest


def _make_sample_df() -> pl.DataFrame:
    rng = np.random.default_rng(2026)
    g1 = rng.normal(loc=5.6, scale=1.1, size=25)
    g2 = rng.normal(loc=4.5, scale=2.4, size=25)  # Unequal variance triggers Brown-Forsythe footnote
    scores = np.concatenate([g1, g2])
    groups = ["Treatment"] * 25 + ["Control"] * 25
    notes = [f"row-{i}" for i in range(50)]
    order = np.empty(50, dtype=int)
    order[0::2] = np.arange(0, 25)
    order[1::2] = np.arange(25, 50)
    return pl.DataFrame(
        {
            "Score": scores[order].tolist(),
            "Group": [groups[i] for i in order],
            "Notes": [notes[i] for i in order],
        }
    )


# ── Layer 1: Direct sub-millisecond unit tests on @jasp.step functions ────────


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_student_step_alternatives_match_scipy(alternative: str) -> None:
    x = np.array([10.2, 11.4, 9.8, 12.1, 10.9])
    y = np.array([8.1, 9.0, 8.7, 7.9, 9.3])
    split = GroupSplit(
        var="x",
        group_col="g",
        level1="A",
        level2="B",
        n1=len(x),
        n2=len(y),
        mean1=float(np.mean(x)),
        mean2=float(np.mean(y)),
        sd1=float(np.std(x, ddof=1)),
        sd2=float(np.std(y, ddof=1)),
        se1=float(np.std(x, ddof=1) / math.sqrt(len(x))),
        se2=float(np.std(y, ddof=1) / math.sqrt(len(y))),
    )
    res = fit_student_ttest(split, alternative)  # type: ignore[arg-type]
    ref = stats.ttest_ind(x, y, equal_var=True, alternative=alternative)
    assert res.stat == pytest.approx(float(ref.statistic), rel=1e-12)
    assert res.p == pytest.approx(float(ref.pvalue), rel=1e-12)
    assert res.df == pytest.approx(8.0)

    w_res = fit_welch_ttest(split, alternative)  # type: ignore[arg-type]
    w_ref = stats.ttest_ind(x, y, equal_var=False, alternative=alternative)
    assert w_res.stat == pytest.approx(float(w_ref.statistic), rel=1e-12)
    assert w_res.p == pytest.approx(float(w_ref.pvalue), rel=1e-12)
    assert w_res.df == pytest.approx(float(w_ref.df), rel=1e-12)


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
@pytest.mark.parametrize(
    "prior_type,loc,scale,df",
    [
        ("default", 0.0, math.sqrt(2.0) / 2.0, 1.0),
        ("cauchy", 0.4, 0.6, 1.0),
        ("t", 0.3, 0.5, 3.0),
        ("normal", 0.5, 0.5, 1.0),
    ],
)
def test_posterior_curve_matches_jaspbayes_savage_dickey(
    alternative: str,
    prior_type: str,
    loc: float,
    scale: float,
    df: float,
) -> None:
    """Savage–Dickey ratio prior(0)/posterior(0) matches jaspbayes_rs BF10 across priors & alternatives."""
    jb = pytest.importorskip("jaspbayes_rs")
    t_val, n1, n2 = 2.35, 25, 25
    if prior_type == "default":
        ref = jb.ttest_bf_from_stat(t_val, n1, n2, rscale=scale, alternative=alternative)
    else:
        ref = jb.informed_ttest_bf(
            t_val, n1, n2, prior_type=prior_type, location=loc, scale=scale, df=df, alternative=alternative
        )
    post = compute_posterior_curve(
        t_val, n1, n2, prior_type, loc, scale, df, alternative  # type: ignore[arg-type]
    )
    sd_bf10 = post.prior_at_zero / post.posterior_at_zero
    tol = 1e-6 if hasattr(jb, "ttest_posterior_summary") else 1e-3
    assert sd_bf10 == pytest.approx(ref["bf10"], rel=tol)
    assert post.ci_lower < post.median < post.ci_upper


def test_robustness_curve_includes_user_rscale() -> None:
    jb = pytest.importorskip("jaspbayes_rs")
    user_r = 0.42
    curve = compute_robustness_curve(2.35, 25, 25, "two-sided", user_r)
    assert len(curve) >= 50
    rscales = curve["rscale"].to_numpy()
    idx = int(np.argmin(np.abs(rscales - user_r)))
    assert rscales[idx] == pytest.approx(user_r, abs=1e-12)
    ref = jb.ttest_bf_from_stat(2.35, 25, 25, rscale=user_r, alternative="two-sided")
    assert curve["bf10"][idx] == pytest.approx(ref["bf10"], rel=1e-12)


# ── Layer 2: Analysis contract, CAS caching, jasp-graphs plots, and edge cases ─


def test_classical_independent_ttest_matches_scipy_and_caches_per_column(
    jasp_run: Callable[..., Any],
) -> None:
    df = _make_sample_df()
    opts = TTestIndependentOptions(
        dependent=["Score"],
        group="Group",
        student=True,
        welch=True,
        mann_whitney=True,
        mean_difference=True,
        mean_difference_ci=True,
        effect_size=True,
        equality_of_variances=True,
        descriptives=True,
        descriptives_plot=True,
        raincloud_plot=True,
    )

    res = jasp_run(ttest_independent, df, opts, cas_threshold_ms=0.0)
    assert set(res.node_ids) == {
        "ttest_main",
        "assumptions/equality_of_variances",
        "descriptives",
        "plots/descriptives/Score",
        "plots/raincloud/Score",
        "summary",
    }

    x = df.filter(pl.col("Group") == "Control")["Score"].to_numpy()
    y = df.filter(pl.col("Group") == "Treatment")["Score"].to_numpy()
    student_ref = stats.ttest_ind(x, y, equal_var=True)
    welch_ref = stats.ttest_ind(x, y, equal_var=False)
    mw_ref = stats.mannwhitneyu(x, y, use_continuity=True, method="asymptotic")

    main_tbl = res.table("ttest_main")
    jasp.testing.assert_table_close(
        main_tbl,
        [
            {"var": "Score", "test": "Student", "stat": float(student_ref.statistic), "df": 48.0, "p": float(student_ref.pvalue)},
            {"var": "Score", "test": "Welch", "stat": float(welch_ref.statistic), "p": float(welch_ref.pvalue)},
            {"var": "Score", "test": "Mann-Whitney", "stat": float(mw_ref.statistic), "df": None, "se_diff": "NaN"},
        ],
        rel=1e-12,
    )

    eq_tbl = res.table("assumptions/equality_of_variances")
    assert eq_tbl.rows is not None and eq_tbl.rows[0]["p"] < 0.05
    # PR #393: Student equality-of-variances warning footnote is suppressed when Welch or Mann-Whitney is also checked,
    # and automatically emitted (even when equality_of_variances=False) when Student alone is checked.
    assert not any(fn.id == "fn_bf_Score" for fn in main_tbl.footnotes)
    res_stu_only = jasp_run(
        ttest_independent,
        df,
        TTestIndependentOptions(dependent=["Score"], group="Group", student=True, welch=False),
    )
    assert any(fn.id == "fn_bf_Score" for fn in res_stu_only.table("ttest_main").footnotes)

    # Descriptives & Raincloud plots built by jasp-graphs
    desc_plot = res.plot("plots/descriptives/Score")
    assert isinstance(desc_plot, VegaLitePlotNode)
    assert len(desc_plot.spec["layer"]) == 3

    rain_plot = res.plot("plots/raincloud/Score")
    assert isinstance(rain_plot, VegaLitePlotNode)
    assert len(rain_plot.spec["layer"]) == 5

    # Column-granular CAS test: edit unrelated `Notes` column -> 100% CAS hits!
    # (6 cached steps: group summary, eq_var, student, welch, mann_whitney, group_ranks)
    df_notes_edited = df.with_columns(pl.lit("updated").alias("Notes"))
    res2 = jasp_run(ttest_independent, df_notes_edited, opts, cas_threshold_ms=0.0)
    assert res2.stats.hits == 6
    assert res2.stats.misses_persisted == 0

    # Edit `Score` -> all steps invalidate and recompute!
    df_score_edited = df.with_columns((pl.col("Score") + 0.5).alias("Score"))
    res3 = jasp_run(ttest_independent, df_score_edited, opts, cas_threshold_ms=0.0)
    assert res3.stats.hits == 0
    assert res3.stats.misses_persisted == 6


def test_classical_ttest_rejects_invalid_group_shapes(
    jasp_run: Callable[..., Any],
) -> None:
    # Wrong number of grouping levels (e.g. 3 levels) rejects declaratively with OptionValidationError
    with pytest.raises(jasp.OptionValidationError) as exc_info:
        jasp_run(
            ttest_independent,
            {"Score": [1.0, 2.0, 3.0], "Group": ["A", "B", "C"]},
            {"dependent": ["Score"], "group": "Group"},
        )
    assert exc_info.value.errors[0].option == "group"
    assert exc_info.value.errors[0].code == "max_levels"

    # Per-variable < 2 observations per group isolates into NaN row + footnote (matching R upstream)
    for bad_data in (
        {"Score": [1.0, 2.0, 3.0], "Group": ["A", "B", "B"]},
        {"Score": [1.0, float("nan"), 2.0, 3.0], "Group": ["A", "A", "B", "B"]},
    ):
        res = jasp_run(ttest_independent, bad_data, {"dependent": ["Score"], "group": "Group"})
        tbl = res.table("ttest_main")
        assert tbl.rows is not None and math.isnan(float(tbl.rows[0]["stat"]))
        assert any("observations" in fn.text.lower() for fn in tbl.footnotes)


def test_bayesian_independent_student_with_jaspbayes_rs_and_jasp_graphs_plots(
    jasp_run: Callable[..., Any],
) -> None:
    jb = pytest.importorskip("jaspbayes_rs")
    df = _make_sample_df()
    opts = BayesianTTestIndependentOptions(
        dependent=["Score"],
        group="Group",
        test_type="student",
        prior_type="default",
        prior_scale=math.sqrt(2.0) / 2.0,
        prior_and_posterior_plot=True,
        bf_robustness_plot=True,
        bf_sequential_plot=True,
        descriptives=True,
    )

    res = jasp_run(ttest_bayesian_independent, df, opts, cas_threshold_ms=0.0)
    assert res.node_ids == [
        "bayesian_ttest_main",
        "descriptives",
        "plots/prior_posterior/Score",
        "plots/robustness/Score",
        "plots/sequential/Score",
    ]

    x = df.filter(pl.col("Group") == "Control")["Score"].to_numpy()
    y = df.filter(pl.col("Group") == "Treatment")["Score"].to_numpy()
    ref = jb.ttest_bf(x.tolist(), y.tolist(), paired=False, rscale=opts.prior_scale)

    jasp.testing.assert_table_close(
        res.table("bayesian_ttest_main"),
        [{"var": "Score", "bf": ref["bf10"], "error_pct": ref["rel_error"] * 100.0}],
        rel=1e-12,
    )

    # Progressive streaming: main table completed while plots were still pending!
    assert any(
        p.nodes[0].status == "complete" and p.nodes[-1].status == "pending"
        for p in res.partials
        if len(p.nodes) == 5
    )
    assert len(res.progress_events) >= 2

    # All 3 signature jasp-graphs Bayesian plots include vconcat header + pizza wheel + layered body
    for pid in (
        "plots/prior_posterior/Score",
        "plots/robustness/Score",
        "plots/sequential/Score",
    ):
        spec = res.plot(pid).spec
        assert "vconcat" in spec
        assert "layer" in spec["vconcat"][1]

    # Re-run on warm CAS -> 100% cache hits (summary + student_bf + posterior + robustness + sequential)
    res2 = jasp_run(ttest_bayesian_independent, df, opts, cas_threshold_ms=0.0)
    assert res2.stats.hits == 5
    assert res2.stats.misses_persisted == 0


def test_bayesian_informed_prior_and_wilcoxon_always_cached(
    jasp_run: Callable[..., Any],
) -> None:
    jb = pytest.importorskip("jaspbayes_rs")
    df = _make_sample_df()

    # 1. Informed normal prior supports prior_and_posterior_plot, and ignores robustness cleanly
    informed_opts = BayesianTTestIndependentOptions(
        dependent=["Score"],
        group="Group",
        test_type="student",
        bf_type="BF01",
        prior_type="normal",
        prior_location=0.5,
        prior_scale=0.5,
        prior_and_posterior_plot=True,
        bf_robustness_plot=True,
    )
    res_inf = jasp_run(ttest_bayesian_independent, df, informed_opts)
    assert res_inf.node_ids == ["bayesian_ttest_main", "plots/prior_posterior/Score"]
    x = df.filter(pl.col("Group") == "Control")["Score"].to_numpy()
    y = df.filter(pl.col("Group") == "Treatment")["Score"].to_numpy()
    t_val = float(stats.ttest_ind(x, y, equal_var=True).statistic)
    ref_inf = jb.informed_ttest_bf(t_val, len(x), len(y), prior_type="normal", location=0.5, scale=0.5)
    jasp.testing.assert_table_close(
        res_inf.table("bayesian_ttest_main"),
        [{"var": "Score", "bf": ref_inf["bf01"]}],
        rel=1e-12,
    )

    # 2. Bayesian Mann-Whitney (`@jasp.step(cache="always")`) persists even with 10s auto threshold!
    mw_opts = BayesianTTestIndependentOptions(
        dependent=["Score"],
        group="Group",
        test_type="mann_whitney",
        wilcoxon_samples=400,
        wilcoxon_chains=3,
        seed=1234,
    )
    res_mw1 = jasp_run(ttest_bayesian_independent, df, mw_opts, cas_threshold_ms=10_000.0)
    assert res_mw1.stats.misses_persisted == 1
    res_mw2 = jasp_run(ttest_bayesian_independent, df, mw_opts, cas_threshold_ms=10_000.0)
    assert res_mw2.stats.hits == 1
    tbl1 = res_mw1.table("bayesian_ttest_main")
    tbl2 = res_mw2.table("bayesian_ttest_main")
    assert isinstance(tbl1, TableNode) and isinstance(tbl2, TableNode)
    assert tbl1.rows == tbl2.rows
    assert tbl1.rows is not None and tbl1.rows[0]["bf"] > 0.0
    assert tbl1.rows[0]["r_hat"] is not None


# ── Layer 3: Hypothesis property-based mathematical invariance tests ─────────


_well_conditioned_group = st.lists(
    st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
    min_size=3,
    max_size=25,
).filter(lambda xs: (max(xs) - min(xs)) > 1e-3)


@settings(max_examples=40, deadline=None)
@given(
    g1=_well_conditioned_group,
    g2=_well_conditioned_group,
    shift=st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=0.05, max_value=200.0, allow_nan=False, allow_infinity=False),
)
def test_classical_ttest_mathematical_invariants(
    g1: list[float],
    g2: list[float],
    shift: float,
    scale: float,
) -> None:
    """Classical Student t-test must satisfy affine invariance (x -> k*x + c) and group-swap antisymmetry."""
    opts = {
        "dependent": ["Score"],
        "group": "Group",
        "student": True,
        "mean_difference": True,
        "effect_size": True,
    }
    base = jasp.testing.run(
        ttest_independent,
        {"Score": g1 + g2, "Group": ["A"] * len(g1) + ["B"] * len(g2)},
        opts,
        record_stream=False,
    ).table("ttest_main").rows
    assert base is not None
    r0 = base[0]

    transformed = jasp.testing.run(
        ttest_independent,
        {
            "Score": [scale * v + shift for v in (g1 + g2)],
            "Group": ["A"] * len(g1) + ["B"] * len(g2),
        },
        opts,
        record_stream=False,
    ).table("ttest_main").rows
    assert transformed is not None
    r_aff = transformed[0]

    assert r_aff["stat"] == pytest.approx(r0["stat"], rel=1e-7, abs=1e-9)
    assert r_aff["p"] == pytest.approx(r0["p"], rel=1e-7, abs=1e-9)
    assert r_aff["effect_size"] == pytest.approx(r0["effect_size"], rel=1e-7, abs=1e-9)
    assert r_aff["mean_diff"] == pytest.approx(scale * r0["mean_diff"], rel=1e-7, abs=1e-9)
    assert r_aff["se_diff"] == pytest.approx(scale * r0["se_diff"], rel=1e-7, abs=1e-9)

    # Row reordering with identical labels MUST leave Group 1="A", Group 2="B" invariant (R factor order)
    reordered = jasp.testing.run(
        ttest_independent,
        {"Score": g2 + g1, "Group": ["B"] * len(g2) + ["A"] * len(g1)},
        opts,
        record_stream=False,
    ).table("ttest_main").rows
    assert reordered is not None
    r_reord = reordered[0]
    assert r_reord["stat"] == pytest.approx(r0["stat"], rel=1e-9, abs=1e-12)
    assert r_reord["mean_diff"] == pytest.approx(r0["mean_diff"], rel=1e-9, abs=1e-12)
    assert r_reord["effect_size"] == pytest.approx(r0["effect_size"], rel=1e-9, abs=1e-12)
    assert r_reord["p"] == pytest.approx(r0["p"], rel=1e-9, abs=1e-12)

    # Swapping the group label assignment ("A" <-> "B") must negate t, mean_diff, and d
    swapped = jasp.testing.run(
        ttest_independent,
        {"Score": g1 + g2, "Group": ["B"] * len(g1) + ["A"] * len(g2)},
        opts,
        record_stream=False,
    ).table("ttest_main").rows
    assert swapped is not None
    r_swap = swapped[0]

    assert r_swap["stat"] == pytest.approx(-r0["stat"], rel=1e-9, abs=1e-12)
    assert r_swap["mean_diff"] == pytest.approx(-r0["mean_diff"], rel=1e-9, abs=1e-12)
    assert r_swap["effect_size"] == pytest.approx(-r0["effect_size"], rel=1e-9, abs=1e-12)
    assert r_swap["p"] == pytest.approx(r0["p"], rel=1e-9, abs=1e-12)


@settings(max_examples=30, deadline=None)
@given(
    g1=_well_conditioned_group,
    g2=_well_conditioned_group,
    shift=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=0.1, max_value=100.0, allow_nan=False, allow_infinity=False),
)
def test_bayesian_ttest_invariance_and_reciprocity(
    g1: list[float],
    g2: list[float],
    shift: float,
    scale: float,
) -> None:
    """Two-sided JZS BF10 must be invariant to affine transforms and group swaps, with BF10 * BF01 == 1."""
    jb = pytest.importorskip("jaspbayes_rs")
    r0 = jb.ttest_bf(g1, g2, paired=False, alternative="two-sided")
    assert r0["bf10"] > 0.0
    assert r0["bf10"] * r0["bf01"] == pytest.approx(1.0, rel=1e-12)

    r_aff = jb.ttest_bf(
        [scale * v + shift for v in g1],
        [scale * v + shift for v in g2],
        paired=False,
        alternative="two-sided",
    )
    assert r_aff["log_bf10"] == pytest.approx(r0["log_bf10"], rel=1e-6, abs=1e-6)

    r_swap = jb.ttest_bf(g2, g1, paired=False, alternative="two-sided")
    assert r_swap["log_bf10"] == pytest.approx(r0["log_bf10"], rel=1e-9, abs=1e-9)


def test_ttest_raincloud_limit_skips_plot_without_failing_main_table(tmp_path: Path) -> None:
    """On >50k rows, Independent Samples T-Test still computes the table and emits a Run-anyway card for Raincloud."""
    n = 55_000
    rng = np.random.default_rng(3)
    df = pl.DataFrame(
        {
            "Score": rng.normal(0.0, 1.0, n),
            "Group": ["A"] * (n // 2) + ["B"] * (n - n // 2),
        }
    )
    ds = jasp.Dataset.from_polars(df, tmp_path / "tt55k.arrow")
    out = jasp.run_analysis(
        ttest_independent,
        ds,
        {"dependent": ["Score"], "group": "Group", "raincloud_plot": True},
    )
    by_id = {node.id: node for node in out.document.nodes}
    assert by_id["ttest_main"].type == "table"
    rc = by_id["plots/raincloud/Score"]
    assert rc.type == "callout"
    assert rc.level == "warning"
    assert rc.limitInfo is not None
    assert rc.limitInfo.stepId == "ttest_raincloud_plot"
    assert rc.limitInfo.actual == n
    assert rc.limitInfo.limit == 50_000
    assert rc.limitInfo.overridable is True


def test_independent_ttest_filtered_enum_group_and_option_validation_error(
    jasp_run: Callable[..., Any],
) -> None:
    """5-declared-level Enum with 2 observed levels passes; 3 or 1 observed levels raise OptionValidationError."""
    enum5 = pl.Enum(["L1", "L2", "L3", "L4", "L5"])
    df_filtered_2 = pl.DataFrame(
        {
            "Score": [10.0, 11.0, 9.5, 10.5, 14.0, 15.0, 13.5, 14.5],
            "Group": pl.Series(
                "Group",
                ["L4", "L4", "L4", "L4", "L2", "L2", "L2", "L2"],
                dtype=enum5,
            ),
        }
    )

    res_cls = jasp_run(
        ttest_independent,
        df_filtered_2,
        {"dependent": ["Score"], "group": "Group", "descriptives": True},
    )
    assert math.isfinite(float(res_cls.table("ttest_main").rows[0]["stat"]))
    assert [r["group"] for r in res_cls.table("descriptives").rows] == ["L2", "L4"]

    if pytest.importorskip("jaspbayes_rs"):
        res_bayes = jasp_run(
            ttest_bayesian_independent,
            df_filtered_2,
            {"dependent": ["Score"], "group": "Group", "descriptives": True},
        )
        assert math.isfinite(float(res_bayes.table("bayesian_ttest_main").rows[0]["bf"]))
        assert [r["group"] for r in res_bayes.table("descriptives").rows] == ["L2", "L4"]

    # 3 observed levels -> OptionValidationError(option="group", code="max_levels")
    df_3 = pl.DataFrame(
        {
            "Score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "Group": pl.Series("Group", ["L1", "L1", "L2", "L2", "L3", "L3"], dtype=enum5),
        }
    )
    for fn in (ttest_independent, ttest_bayesian_independent):
        with pytest.raises(jasp.OptionValidationError) as exc_max:
            jasp_run(fn, df_3, {"dependent": ["Score"], "group": "Group"})
        assert len(exc_max.value.errors) == 1
        assert exc_max.value.errors[0].option == "group"
        assert exc_max.value.errors[0].code == "max_levels"

    # 1 observed level (even inside a 5-level Enum) -> OptionValidationError(option="group", code="min_levels")
    df_1 = pl.DataFrame(
        {
            "Score": [1.0, 2.0, 3.0, 4.0],
            "Group": pl.Series("Group", ["L2", "L2", "L2", "L2"], dtype=enum5),
        }
    )
    for fn in (ttest_independent, ttest_bayesian_independent):
        with pytest.raises(jasp.OptionValidationError) as exc_min:
            jasp_run(fn, df_1, {"dependent": ["Score"], "group": "Group"})
        assert len(exc_min.value.errors) == 1
        assert exc_min.value.errors[0].option == "group"
        assert exc_min.value.errors[0].code == "min_levels"


def test_bayesian_independent_plot_exports_and_d11_hygiene(
    jasp_run: Callable[..., Any],
) -> None:
    """Bayesian independent plots attach machine-readable `export` summaries with zero D11 leaks."""
    pytest.importorskip("jaspbayes_rs")
    df = _make_sample_df().rename({"Score": "Final Score (%)", "Group": "Study Group"})
    opts = BayesianTTestIndependentOptions(
        dependent=["Final Score (%)"],
        group="Study Group",
        test_type="student",
        bf_type="BF10",
        prior_type="default",
        prior_scale=math.sqrt(2.0) / 2.0,
        prior_and_posterior_plot=True,
        prior_and_posterior_plot_ci_level=0.95,
        bf_robustness_plot=True,
        bf_sequential_plot=True,
        bf_sequential_plot_robustness=True,
    )

    res = jasp_run(ttest_bayesian_independent, df, opts, encoded=True)
    jasp.testing.assert_no_leaked_tokens(res.document, check_ids=True)

    main_bf = float(res.table("bayesian_ttest_main").rows[0]["bf"])

    pp_plot = next(n for n in res.document.nodes if n.id.startswith("plots/prior_posterior/"))
    assert isinstance(pp_plot, VegaLitePlotNode)
    assert pp_plot.export is not None
    assert pp_plot.export["variable"] == "Final Score (%)"
    assert pp_plot.export["bfType"] == "BF10"
    assert pp_plot.export["bf10"] == pytest.approx(main_bf, rel=1e-12)
    assert pp_plot.export["bf01"] == pytest.approx(1.0 / main_bf, rel=1e-12)
    assert pp_plot.export["ciLow"] < pp_plot.export["medianDelta"] < pp_plot.export["ciHigh"]
    assert pp_plot.export["ciLevel"] == pytest.approx(0.95)
    assert pp_plot.export["priorWidth"] == pytest.approx(math.sqrt(2.0) / 2.0)

    rob_plot = next(n for n in res.document.nodes if n.id.startswith("plots/robustness/"))
    assert isinstance(rob_plot, VegaLitePlotNode)
    assert rob_plot.export is not None
    assert rob_plot.export["variable"] == "Final Score (%)"
    assert rob_plot.export["bfType"] == "BF10"
    assert rob_plot.export["userPriorWidth"] == pytest.approx(math.sqrt(2.0) / 2.0)
    assert rob_plot.export["userPriorBF"] == pytest.approx(main_bf, rel=1e-12)
    assert rob_plot.export["mediumPriorBF"] == pytest.approx(main_bf, rel=1e-9)
    assert rob_plot.export["maxBF"] >= rob_plot.export["userPriorBF"] - 1e-12
    assert 0.0005 <= rob_plot.export["maxBFPriorWidth"] <= 1.5
    assert rob_plot.export["widePriorBF"] > 0.0
    assert rob_plot.export["ultrawidePriorBF"] > 0.0

    seq_plot = next(n for n in res.document.nodes if n.id.startswith("plots/sequential/"))
    assert isinstance(seq_plot, VegaLitePlotNode)
    assert seq_plot.export is not None
    assert seq_plot.export["variable"] == "Final Score (%)"
    assert seq_plot.export["bfType"] == "BF10"
    assert seq_plot.export["priorWidth"] == pytest.approx(math.sqrt(2.0) / 2.0)
    assert seq_plot.export["nObs"] == 50
    assert seq_plot.export["finalBF"] == pytest.approx(main_bf, rel=1e-6)
    assert isinstance(seq_plot.export["bf10Sequential"], list)
    assert len(seq_plot.export["bf10Sequential"]) == seq_plot.export["nPoints"]
    assert seq_plot.export["wideFinalBF"] > 0.0
    assert seq_plot.export["ultrawideFinalBF"] > 0.0

    # BF01 mode flips userPriorBF / maxBF consistently
    opts_01 = opts.model_copy(update={"bf_type": "BF01", "bf_sequential_plot": False})
    res_01 = jasp_run(ttest_bayesian_independent, df, opts_01, encoded=True)
    rob_01 = next(n for n in res_01.document.nodes if n.id.startswith("plots/robustness/"))
    assert rob_01.export is not None
    assert rob_01.export["bfType"] == "BF01"
    assert rob_01.export["userPriorBF"] == pytest.approx(1.0 / main_bf, rel=1e-12)
    assert rob_01.export["maxBF"] >= rob_01.export["userPriorBF"] - 1e-12


def test_independent_ttest_summary_data_node_and_d11_hygiene(
    jasp_run: Callable[..., Any],
) -> None:
    """Classical independent t-test emits a clean invisible `summary` DataNode with assumption checks."""
    df = _make_sample_df().rename({"Score": "Outcome (%)", "Group": "Condition Name"})

    # 1. With normality & equality of variances enabled + D11 encoded columns
    res = jasp_run(
        ttest_independent,
        df,
        TTestIndependentOptions(
            dependent=["Outcome (%)"],
            group="Condition Name",
            student=True,
            welch=True,
            normality_test=True,
            equality_of_variances=True,
            equality_of_variances_type="brownForsythe",
        ),
        encoded=True,
    )
    jasp.testing.assert_no_leaked_tokens(res.document, check_ids=True)

    summary = res.data("summary")
    assert isinstance(summary, DataNode)
    assert summary.type == "data"
    assert summary.data["dependentVariables"] == ["Outcome (%)"]
    assert summary.data["groupingVariable"] == "Condition Name"
    # Encoded v3 dictionary preserves exact factor level order (Treatment first in _make_sample_df)
    assert summary.data["groupLevels"] == ["Treatment", "Control"]
    assert summary.data["alternative"] == "two-sided"
    assert summary.data["testsRun"] == ["Student", "Welch"]

    norm_p = float(res.table("assumptions/normality").rows[0]["p"])
    eq_p = float(res.table("assumptions/equality_of_variances").rows[0]["p"])
    assert summary.data["normalityPValues"] == {"Outcome (%)": pytest.approx(norm_p, rel=1e-12)}
    assert summary.data["normalityViolated"] is (norm_p < 0.05)
    assert summary.data["equalityTestType"] == "brownForsythe"
    assert summary.data["equalityPValues"] == {"Outcome (%)": pytest.approx(eq_p, rel=1e-12)}
    assert summary.data["equalityViolated"] is True  # _make_sample_df has unequal variances

    # 2. Without assumptions enabled: assumption keys omitted cleanly
    res_basic = jasp_run(
        ttest_independent,
        df,
        TTestIndependentOptions(dependent=["Outcome (%)"], group="Condition Name"),
        encoded=True,
    )
    basic_summary = res_basic.data("summary")
    assert basic_summary.data["testsRun"] == ["Welch"]
    assert "normalityPValues" not in basic_summary.data
    assert "equalityPValues" not in basic_summary.data
    jasp.testing.assert_no_leaked_tokens(res_basic.document, check_ids=True)

