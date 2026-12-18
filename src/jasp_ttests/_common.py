"""Shared statistical helpers, QML option coercion, and Bayesian curve builders for `jasp_ttests`."""

from __future__ import annotations

import math
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel
from scipy import optimize, stats

import jasp
import jasp_graphs as jg

Alternative = Literal["two-sided", "greater", "less"]
PriorType = Literal["default", "cauchy", "t", "normal"]
EffectSizeType = Literal["cohen", "glass", "hedges"]
EqualityTestType = Literal["brownForsythe", "levene"]
NaAction = Literal["perDependent", "perVariable", "listwise"]


def import_jaspbayes() -> Any:
    try:
        import jaspbayes_rs as jb  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "jaspbayes_rs is required for Bayesian T-Tests."
        ) from exc
    return jb


def unwrap_qml(val: Any) -> Any:
    if isinstance(val, dict) and "value" in val and ("types" in val or "optionKey" in val):
        return val["value"]
    return val


def coerce_str_list(val: Any) -> list[str]:
    v = unwrap_qml(val)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, list):
        out: list[str] = []
        for item in v:
            u = unwrap_qml(item)
            if isinstance(u, str) and u:
                out.append(u)
        return out
    return []


def coerce_single_str(val: Any) -> str:
    v = unwrap_qml(val)
    if v is None:
        return ""
    if isinstance(v, list):
        return str(unwrap_qml(v[0])) if v else ""
    return str(v)


def coerce_pairs(val: Any) -> list[tuple[str, str]]:
    """Coerce JASP QML `pairs` (`[[a, b], ...]` or wrapped `{'value': ...}`) into valid `(v1, v2)` pairs."""
    v = unwrap_qml(val)
    if not isinstance(v, list):
        return []
    pairs: list[tuple[str, str]] = []
    for item in v:
        u = unwrap_qml(item)
        if isinstance(u, (list, tuple)) and len(u) >= 2:
            a = str(unwrap_qml(u[0]) or "")
            b = str(unwrap_qml(u[1]) or "")
            if a and b:
                pairs.append((a, b))
    return pairs


def normalize_alternative(val: Any) -> Any:
    if val == "twoSided":
        return "two-sided"
    return val


def normalize_ci_level(val: Any) -> Any:
    if isinstance(val, (int, float)) and 1.0 < float(val) < 100.0:
        return float(val) / 100.0
    return val


def apply_aliases(data: dict[str, Any], mapping: dict[str, str]) -> dict[str, Any]:
    """Map camelCase (or legacy) QML keys onto canonical Pydantic field names without overriding explicit keys.

    Removes mapped alias keys so transformed values (e.g. PercentField `95` -> `0.95`) are not
    shadowed by unnormalized camelCase keys when Pydantic validates with `Field(alias=...)`.
    """
    out = dict(data)
    for src, dst in mapping.items():
        if src in out:
            val = out.pop(src)
            if dst not in out:
                out[dst] = val
    return out


# ── Classical Statistical Helpers ────────────────────────────────────────────


def vovk_sellke_mpr(p: float) -> float:
    """Vovk-Sellke Maximum p-Ratio: 1 / (-e * p * ln(p)) for p < 1/e, else 1.0."""
    if not math.isfinite(p) or p < 0.0:
        return float("nan")
    if p == 0.0:
        return float("inf")
    inv_e = 1.0 / math.e
    if p >= inv_e:
        return 1.0
    return 1.0 / (-math.e * p * math.log(p))


def hedges_j(df: float) -> float:
    """Exact Hedges' g small-sample bias correction factor J(df)."""
    if not math.isfinite(df) or df <= 1.0:
        return 1.0
    if df > 300.0:
        return 1.0 - 3.0 / (4.0 * df - 1.0)
    return math.exp(
        math.lgamma(df / 2.0) - 0.5 * math.log(df / 2.0) - math.lgamma((df - 1.0) / 2.0)
    )


def noncentral_t_ci_for_d(
    t_stat: float,
    df: float,
    scale_factor: float,
    ci_level: float,
    alternative: Alternative = "two-sided",
) -> tuple[float | None, float | None]:
    """Exact noncentral-t CI for standardized effect size `d = t_stat * scale_factor`.

    For two-sample Student: `scale_factor = sqrt(1/n1 + 1/n2)`.
    For one-sample / paired: `scale_factor = 1 / sqrt(n)`.
    Matches R `MBESS::conf.limits.nct` used in JASP.
    """
    if not (math.isfinite(t_stat) and math.isfinite(df) and df > 0 and scale_factor > 0):
        return (None, None)

    alpha = 1.0 - ci_level
    if alternative == "greater":
        p_lo, p_hi = 1.0 - alpha, None
    elif alternative == "less":
        p_lo, p_hi = None, alpha
    else:
        p_lo, p_hi = 1.0 - alpha / 2.0, alpha / 2.0

    def _solve_ncp(target_cdf: float) -> float | None:
        # nct.cdf(t_stat; df, nc) is monotonically DECREASING in nc, and ~0.5 at nc = t_stat.
        # Step outward geometrically from t_stat in the root direction while guarding against
        # SciPy's nct.cdf NaN overflow zone at extreme noncentralities.
        f0 = float(stats.nct.cdf(t_stat, df=df, nc=t_stat)) - target_cdf
        if not math.isfinite(f0):
            return None
        if abs(f0) < 1e-12:
            return float(t_stat)

        direction = 1.0 if f0 > 0.0 else -1.0
        a = float(t_stat)
        fa = f0
        step = max(0.5, 0.25 * abs(t_stat))
        for _ in range(48):
            cand = a + direction * step
            fc = float(stats.nct.cdf(t_stat, df=df, nc=cand)) - target_cdf
            if not math.isfinite(fc):
                step *= 0.5
                if step < 1e-9:
                    return None
                continue
            if fa * fc <= 0.0:
                lo_b, hi_b = (a, cand) if a < cand else (cand, a)
                try:
                    return float(
                        optimize.brentq(
                            lambda nc: float(stats.nct.cdf(t_stat, df=df, nc=nc)) - target_cdf,
                            lo_b,
                            hi_b,
                            xtol=1e-9,
                            maxiter=200,
                        )
                    )
                except ValueError:
                    return None
            a, fa = cand, fc
            step *= 2.0
        return None

    # Note: nct.cdf(t; df, nc) is monotonically DECREASING in nc!
    # So lower bound on nc solves cdf(t; df, nc_lo) = p_lo (e.g. 0.975),
    # and upper bound on nc solves cdf(t; df, nc_hi) = p_hi (e.g. 0.025).
    nc_lo = _solve_ncp(p_lo) if p_lo is not None else float("-inf")
    nc_hi = _solve_ncp(p_hi) if p_hi is not None else float("inf")
    d_lo = (nc_lo * scale_factor) if nc_lo is not None else None
    d_hi = (nc_hi * scale_factor) if nc_hi is not None else None
    return (d_lo, d_hi)


def cohen_d_se_approx(d: float, n1: int, n2: int | None = None) -> float:
    """Asymptotic standard error of Cohen's d (Hedges & Olkin 1985)."""
    if not math.isfinite(d):
        return float("nan")
    if n2 is None:
        return math.sqrt(1.0 / n1 + (d * d) / (2.0 * n1))
    return math.sqrt((n1 + n2) / (n1 * n2) + (d * d) / (2.0 * (n1 + n2)))


def rank_biserial_se_and_ci(
    r_rb: float,
    n1: int,
    n2: int | None,
    ci_level: float,
    alternative: Alternative = "two-sided",
) -> tuple[float, float | None, float | None]:
    """SE and Fisher-z CI for rank-biserial correlation (matches JASP `jaspTTests`)."""
    if not math.isfinite(r_rb):
        return (float("nan"), None, None)
    if n2 is None:
        # One-sample / paired matched rank-biserial SE (Kerby / JASP)
        se = math.sqrt((2.0 * n1**3 + 3.0 * n1**2 + n1) / 6.0) / (n1 * (n1 + 1.0) / 2.0)
    else:
        se = math.sqrt((n1 + n2 + 1.0) / (3.0 * n1 * n2))

    if r_rb >= 1.0:
        z_r = float("inf")
    elif r_rb <= -1.0:
        z_r = float("-inf")
    else:
        z_r = math.atanh(r_rb)
    alpha = 1.0 - ci_level
    if alternative == "greater":
        z_crit = float(stats.norm.ppf(1.0 - alpha))
        return (se, math.tanh(z_r - z_crit * se), float("inf"))
    if alternative == "less":
        z_crit = float(stats.norm.ppf(1.0 - alpha))
        return (se, float("-inf"), math.tanh(z_r + z_crit * se))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return (se, math.tanh(z_r - z_crit * se), math.tanh(z_r + z_crit * se))


def hodges_lehmann_two_sample(
    x: np.ndarray,
    y: np.ndarray,
    ci_level: float,
    alternative: Alternative = "two-sided",
) -> tuple[float, float | None, float | None]:
    """Hodges-Lehmann location shift estimator (median of x_i - y_j) and CI matching R `stats::wilcox.test`."""
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return (float("nan"), None, None)

    combined = np.concatenate([x, y])
    has_ties = len(np.unique(combined)) < len(combined)
    if n1 >= 50 or n2 >= 50 or has_ties:
        return _hodges_lehmann_two_sample_asymp(x, y, ci_level, alternative)

    diffs = np.sort((x[:, None] - y[None, :]).ravel())
    hl = float(np.median(diffs))
    m = len(diffs)
    alpha = 1.0 - ci_level

    # Exact Mann-Whitney null distribution DP for n1 < 50, n2 < 50, no ties
    # dp[k] = count of subsets of size n1 from {1..n1+n2} yielding U = k
    max_u = n1 * n2
    dp = np.zeros((n1 + 1, max_u + 1), dtype=np.float64)
    dp[0, 0] = 1.0
    for i in range(1, n1 + n2 + 1):
        # Update reverse to avoid overwriting current step
        hi_j = min(i, n1)
        for j in range(hi_j, 0, -1):
            shift = i - j
            if shift <= max_u:
                dp[j, shift:] += dp[j - 1, : max_u + 1 - shift]
    probs = dp[n1] / float(np.sum(dp[n1]))
    cdf = np.cumsum(probs)

    def _qwilcox(p: float) -> int:
        return int(np.searchsorted(cdf, p + 1e-12, side="left"))

    def _ci_idx(p_tail: float) -> tuple[int, int]:
        qu = _qwilcox(p_tail)
        if cdf[min(qu, max_u)] <= p_tail + 10.0 * np.finfo(float).eps:
            qu += 1
        qu = max(qu, 1)
        return qu, max_u - qu

    if alternative == "greater":
        qu, _ = _ci_idx(alpha)
        lo = float(diffs[min(m - 1, qu - 1)])
        return (hl, lo, float("inf"))
    if alternative == "less":
        _, ql = _ci_idx(alpha)
        hi = float(diffs[min(m - 1, ql)])
        return (hl, float("-inf"), hi)

    qu, ql = _ci_idx(alpha / 2.0)
    return (hl, float(diffs[min(m - 1, qu - 1)]), float(diffs[min(m - 1, ql)]))


def _hodges_lehmann_two_sample_asymp(
    x: np.ndarray,
    y: np.ndarray,
    ci_level: float,
    alternative: Alternative,
    correct: bool = True,
    tol_root: float = 1e-4,
) -> tuple[float, float | None, float | None]:
    n1, n2 = len(x), len(y)
    lo_b = float(np.min(x) - np.max(y))
    hi_b = float(np.max(x) - np.min(y))
    if not (math.isfinite(lo_b) and math.isfinite(hi_b)):
        return (float("nan"), None, None)
    if lo_b == hi_b:
        return (lo_b, lo_b, hi_b)

    n_tot = n1 + n2

    def _stat_z(d: float, use_corr: bool) -> float:
        ranks = stats.rankdata(np.concatenate([x - d, y]))
        _, counts = np.unique(ranks, return_counts=True)
        dz = float(np.sum(ranks[:n1])) - n1 * (n1 + 1.0) / 2.0 - n1 * n2 / 2.0
        tie_adj = float(np.sum(counts**3 - counts)) / (n_tot * (n_tot - 1.0)) if n_tot > 1 else 0.0
        sig2 = (n1 * n2 / 12.0) * ((n_tot + 1.0) - tie_adj)
        if sig2 <= 0.0:
            return 0.0
        sigma = math.sqrt(sig2)
        if not use_corr:
            corr = 0.0
        elif alternative == "two-sided":
            corr = math.copysign(0.5, dz) if dz != 0.0 else 0.0
        elif alternative == "greater":
            corr = 0.5
        else:
            corr = -0.5
        return (dz - corr) / sigma

    def _solve(zq: float, use_corr: bool, f_lo: float, f_hi: float) -> float:
        if f_lo <= zq:
            return lo_b
        if f_hi >= zq:
            return hi_b
        return float(
            optimize.brentq(
                lambda d: _stat_z(d, use_corr) - zq,
                lo_b,
                hi_b,
                xtol=tol_root,
                rtol=1e-12,
                maxiter=200,
            )
        )

    f_lo0, f_hi0 = _stat_z(lo_b, False), _stat_z(hi_b, False)
    est = _solve(0.0, False, f_lo0, f_hi0)
    f_lo, f_hi = _stat_z(lo_b, correct), _stat_z(hi_b, correct)
    alpha = 1.0 - ci_level
    if alternative == "greater":
        z_crit = float(stats.norm.isf(alpha))
        return (est, _solve(z_crit, correct, f_lo, f_hi), float("inf"))
    if alternative == "less":
        z_crit = float(stats.norm.ppf(alpha))
        return (est, float("-inf"), _solve(z_crit, correct, f_lo, f_hi))
    z_hi = float(stats.norm.isf(alpha / 2.0))
    z_lo = float(stats.norm.ppf(alpha / 2.0))
    return (est, _solve(z_hi, correct, f_lo, f_hi), _solve(z_lo, correct, f_lo, f_hi))


def hodges_lehmann_one_sample(
    d: np.ndarray,
    ci_level: float,
    alternative: Alternative = "two-sided",
) -> tuple[float, float | None, float | None]:
    """One-sample / paired Hodges-Lehmann pseudomedian and CI matching R `stats::wilcox.test`."""
    d_arr = np.asarray(d, dtype=np.float64)
    if len(d_arr) == 0:
        return (float("nan"), None, None)

    has_zeros = bool(np.any(d_arr == 0.0))
    d_nz = d_arr[d_arr != 0.0]
    nd = len(d_nz)
    if nd == 0:
        return (0.0, None, None)
    has_ties = len(np.unique(np.abs(d_nz))) < nd

    # Match R < 4.4 `stats::wilcox.test`: exact only when nd < 50 without ties or zeros;
    # otherwise drop zeros and use asymptotic continuity-corrected `uniroot` estimator.
    if nd >= 50 or has_ties or has_zeros:
        return _hodges_lehmann_one_sample_asymp(d_nz, ci_level, alternative)

    iu = np.triu_indices(nd)
    walsh = np.sort(0.5 * (d_nz[iu[0]] + d_nz[iu[1]]))
    hl = float(np.median(walsh))
    m = len(walsh)
    alpha = 1.0 - ci_level

    dp = np.zeros(nd * (nd + 1) // 2 + 1, dtype=np.float64)
    dp[0] = 1.0
    for k in range(1, nd + 1):
        dp[k:] += dp[:-k]
        dp *= 0.5
    cdf = np.cumsum(dp)
    toler = 10.0 * np.finfo(float).eps

    def _qsr(p: float) -> int:
        qu = int(np.searchsorted(cdf, p + 1e-12, side="left"))
        if qu < len(cdf) and cdf[qu] <= p + toler:
            qu += 1
        return max(qu, 1)

    if alternative == "greater":
        q = _qsr(alpha)
        lo = float(walsh[min(m - 1, q - 1)])
        return (hl, lo, float("inf"))
    if alternative == "less":
        q = _qsr(alpha)
        ql = nd * (nd + 1) // 2 - q
        hi = float(walsh[min(m - 1, ql)])
        return (hl, float("-inf"), hi)

    q = _qsr(alpha / 2.0)
    ql = nd * (nd + 1) // 2 - q
    return (hl, float(walsh[min(m - 1, q - 1)]), float(walsh[min(m - 1, ql)]))


def _hodges_lehmann_one_sample_asymp(
    x: np.ndarray,
    ci_level: float,
    alternative: Alternative,
    correct: bool = True,
    tol_root: float = 1e-4,
) -> tuple[float, float | None, float | None]:
    n = len(x)
    if n == 0:
        return (float("nan"), None, None)
    lo_b, hi_b = float(np.min(x)), float(np.max(x))
    if not (math.isfinite(lo_b) and math.isfinite(hi_b)):
        return (float("nan"), None, None)
    if lo_b == hi_b:
        return (lo_b, lo_b, hi_b)

    def _stat_z(delta: float, use_corr: bool) -> float:
        xd = x - delta
        xd = xd[xd != 0.0]
        nx = len(xd)
        if nx == 0:
            return 0.0
        dr = stats.rankdata(np.abs(xd))
        zd = float(np.sum(dr[xd > 0.0])) - nx * (nx + 1.0) / 4.0
        _, counts = np.unique(dr, return_counts=True)
        sig2 = nx * (nx + 1.0) * (2.0 * nx + 1.0) / 24.0 - float(np.sum(counts**3 - counts)) / 48.0
        if sig2 <= 0.0:
            return float("nan")
        sigma = math.sqrt(sig2)
        if not use_corr:
            corr = 0.0
        elif alternative == "two-sided":
            corr = math.copysign(0.5, zd) if zd != 0.0 else 0.0
        elif alternative == "greater":
            corr = 0.5
        else:
            corr = -0.5
        return (zd - corr) / sigma

    wmin0, wmax0 = _stat_z(lo_b, False), _stat_z(hi_b, False)
    wmin, wmax = _stat_z(lo_b, correct), _stat_z(hi_b, correct)
    if not (math.isfinite(wmin) and math.isfinite(wmax)):
        mid = 0.5 * (lo_b + hi_b)
        return (mid, float("-inf") if alternative == "less" else float("nan"), float("inf") if alternative == "greater" else float("nan"))

    def _root(zq: float, use_corr: bool, f_lo: float, f_hi: float) -> float:
        if f_lo <= zq:
            return lo_b
        if f_hi >= zq:
            return hi_b
        return float(
            optimize.brentq(
                lambda d: _stat_z(d, use_corr) - zq,
                lo_b,
                hi_b,
                xtol=tol_root,
                rtol=1e-12,
                maxiter=200,
            )
        )

    est = _root(0.0, False, wmin0, wmax0) if (math.isfinite(wmin0) and math.isfinite(wmax0)) else float(np.median(x))
    alpha = 1.0 - ci_level
    if alternative == "greater":
        while (wmin - float(stats.norm.isf(alpha))) < 0.0:
            alpha *= 2.0
            if alpha >= 1.0:
                return (est, float(np.median(x)), float("inf"))
        return (est, _root(float(stats.norm.isf(alpha)), correct, wmin, wmax), float("inf"))
    if alternative == "less":
        while (wmax - float(stats.norm.ppf(alpha))) > 0.0:
            alpha *= 2.0
            if alpha >= 1.0:
                return (est, float("-inf"), float(np.median(x)))
        return (est, float("-inf"), _root(float(stats.norm.ppf(alpha)), correct, wmin, wmax))

    while ((wmin - float(stats.norm.isf(alpha / 2.0))) < 0.0) or ((wmax - float(stats.norm.ppf(alpha / 2.0))) > 0.0):
        alpha *= 2.0
        if alpha >= 1.0:
            m = float(np.median(x))
            return (est, m, m)
    return (
        est,
        _root(float(stats.norm.isf(alpha / 2.0)), correct, wmin, wmax),
        _root(float(stats.norm.ppf(alpha / 2.0)), correct, wmin, wmax),
    )


def wilcoxon_signed_rank_test(
    d: np.ndarray,
    ci_level: float,
    alternative: Alternative = "two-sided",
    *,
    effect_size_ci_level: float | None = None,
    mask_degenerate_es_ci: bool = False,
) -> dict[str, Any]:
    """One-sample / paired Wilcoxon signed-rank test matching R < 4.4 `stats::wilcox.test(..., correct=TRUE, conf.int=TRUE)`."""
    es_ci = ci_level if effect_size_ci_level is None else effect_size_ci_level
    d_arr = np.asarray(d, dtype=np.float64)
    has_zeros = bool(np.any(d_arr == 0.0))
    d_nz = d_arr[d_arr != 0.0]
    nd = len(d_nz)
    if nd == 0:
        return {
            "v_stat": 0.0,
            "z_stat": float("nan"),
            "p": 1.0,
            "hl": 0.0,
            "ci_lo": None,
            "ci_hi": None,
            "r_rb": 0.0,
            "r_se": float("nan"),
            "effect_size_se": float("nan"),
            "ci_r_lo": None,
            "ci_r_hi": None,
        }

    abs_nz = np.abs(d_nz)
    ranks = stats.rankdata(abs_nz)
    v_plus = float(np.sum(ranks[d_nz > 0.0]))
    has_ties = len(np.unique(abs_nz)) < nd
    method = "exact" if (nd < 50 and not has_ties and not has_zeros) else "approx"

    if method == "exact":
        res = stats.wilcoxon(d_nz, alternative=alternative, zero_method="wilcox", method="exact")
    else:
        res = stats.wilcoxon(
            d_nz,
            alternative=alternative,
            zero_method="wilcox",
            correction=True,
            method="approx",
        )
    p_val = float(res.pvalue)

    mean_v = nd * (nd + 1.0) / 4.0
    w_var_raw = (nd * (nd + 1.0) * (2.0 * nd + 1.0)) / 24.0
    z_stat = (v_plus - mean_v) / math.sqrt(w_var_raw)

    maxw = nd * (nd + 1.0) / 2.0
    r_rb = (v_plus / maxw) * 2.0 - 1.0
    r_se, ci_r_lo, ci_r_hi = rank_biserial_se_and_ci(r_rb, nd, None, es_ci, alternative)
    if mask_degenerate_es_ci and ci_r_lo is not None and ci_r_hi is not None and ci_r_lo == ci_r_hi:
        ci_r_lo = None
        ci_r_hi = None

    hl, ci_lo, ci_hi = hodges_lehmann_one_sample(d_arr, ci_level, alternative)
    return {
        "v_stat": v_plus,
        "z_stat": z_stat,
        "p": p_val,
        "hl": hl,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "r_rb": r_rb,
        "r_se": r_se,
        "effect_size_se": math.tanh(r_se) if math.isfinite(r_se) else float("nan"),
        "ci_r_lo": ci_r_lo,
        "ci_r_hi": ci_r_hi,
    }


def mann_whitney_u_test(
    x: np.ndarray,
    y: np.ndarray,
    ci_level: float,
    alternative: Alternative = "two-sided",
    *,
    effect_size_ci_level: float | None = None,
) -> dict[str, Any]:
    """Two-sample Mann-Whitney test matching R < 4.4 `stats::wilcox.test(..., correct=TRUE, conf.int=TRUE)`."""
    es_ci = ci_level if effect_size_ci_level is None else effect_size_ci_level
    n1, n2 = len(x), len(y)
    combined = np.concatenate([x, y])
    has_ties = len(np.unique(combined)) < len(combined)
    method = "exact" if (n1 < 50 and n2 < 50 and not has_ties) else "asymptotic"
    res = stats.mannwhitneyu(x, y, alternative=alternative, use_continuity=True, method=method)
    u_stat = float(res.statistic)
    p_val = float(res.pvalue)
    # Match PR #392 / Kerby (2014): rank-biserial = 2 * U / (n1 * n2) - 1
    r_rb = (2.0 * u_stat) / float(n1 * n2) - 1.0
    r_se, ci_r_lo, ci_r_hi = rank_biserial_se_and_ci(r_rb, n1, n2, es_ci, alternative)
    hl, ci_lo, ci_hi = hodges_lehmann_two_sample(x, y, ci_level, alternative)
    return {
        "u_stat": u_stat,
        "p": p_val,
        "hl": hl,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "r_rb": r_rb,
        "r_se": r_se,
        "effect_size_se": math.tanh(r_se) if math.isfinite(r_se) else float("nan"),
        "ci_r_lo": ci_r_lo,
        "ci_r_hi": ci_r_hi,
    }


def ordered_group_levels(raw: pl.DataFrame, group: str) -> list[tuple[Any, str]]:
    """Return `(raw_value, display_str)` pairs ordered identically to R `factor()`.

    Must be computed on the full grouping column BEFORE per-variable NA filtering so missing
    values in one dependent variable cannot flip group order across tests or variables.
    """
    col = raw.get_column(group).drop_nulls()
    if col.len() == 0:
        return []
    if isinstance(col.dtype, pl.Enum):
        present = set(col.cast(pl.String).unique().to_list())
        return [(c, c) for c in col.dtype.categories.to_list() if c in present]
    if col.dtype.is_numeric():
        vals = sorted(col.unique().to_list())
        return [(v, str(v)) for v in vals]
    uniq = col.unique().to_list()
    paired = sorted(((str(v), v) for v in uniq), key=lambda kv: kv[0])
    return [(v, s) for s, v in paired]


def shapiro_wilk_safe(x: np.ndarray) -> tuple[float, float]:
    """Shapiro-Wilk normality test returning `(W, p)` safely; PR #439 rejects n < 3 or n > 5000."""
    x_fin = x[np.isfinite(x)]
    if len(x_fin) < 3 or len(x_fin) > 5000 or float(np.std(x_fin, ddof=1)) == 0.0:
        return (float("nan"), float("nan"))
    res = stats.shapiro(x_fin)
    return (float(res.statistic), float(res.pvalue))


def t_ci(
    est: float,
    se: float,
    df: float,
    ci_level: float,
    alternative: Alternative = "two-sided",
) -> tuple[float | None, float | None]:
    if not (math.isfinite(est) and math.isfinite(se) and math.isfinite(df) and df > 0):
        return (None, None)
    alpha = 1.0 - ci_level
    if alternative == "greater":
        crit = float(stats.t.ppf(1.0 - alpha, df=df))
        return (est - crit * se, float("inf"))
    if alternative == "less":
        crit = float(stats.t.ppf(1.0 - alpha, df=df))
        return (float("-inf"), est + crit * se)
    crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
    return (est - crit * se, est + crit * se)


def z_ci(
    est: float,
    se: float,
    ci_level: float,
    alternative: Alternative = "two-sided",
) -> tuple[float | None, float | None]:
    if not (math.isfinite(est) and math.isfinite(se)):
        return (None, None)
    alpha = 1.0 - ci_level
    if alternative == "greater":
        crit = float(stats.norm.ppf(1.0 - alpha))
        return (est - crit * se, float("inf"))
    if alternative == "less":
        crit = float(stats.norm.ppf(1.0 - alpha))
        return (float("-inf"), est + crit * se)
    crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return (est - crit * se, est + crit * se)


# ── Shared Bayesian T-Test Helpers ───────────────────────────────────────────


class BayesTTestResult(BaseModel):
    label: str
    bf10: float
    bf01: float
    log_bf10: float
    error_pct: float | None = None
    stat: float
    r_hat: float | None = None
    n1: int
    n2: int | None = None
    median: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None


def posterior_summary_group_mean(
    values: np.ndarray, ci_level: float = 0.95
) -> dict[str, float | None]:
    """Marginal group-mean posterior summary under Jeffreys prior p(mu, sigma) ~ 1/sigma."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {
            "median": float("nan"),
            "ci_lower": None,
            "ci_upper": None,
            "ci_lower_se": None,
            "ci_upper_se": None,
        }
    loc = float(np.mean(arr))
    if n < 2:
        return {
            "median": loc,
            "ci_lower": None,
            "ci_upper": None,
            "ci_lower_se": None,
            "ci_upper_se": None,
        }
    sd = float(np.std(arr, ddof=1))
    scale = sd / math.sqrt(n)
    if not math.isfinite(scale) or scale <= 0.0:
        return {
            "median": loc,
            "ci_lower": None,
            "ci_upper": None,
            "ci_lower_se": loc,
            "ci_upper_se": loc,
        }
    df = n - 1
    alpha = (1.0 - ci_level) / 2.0
    hw = float(stats.t.ppf(1.0 - alpha, df=df)) * scale
    return {
        "median": loc,
        "ci_lower": loc - hw,
        "ci_upper": loc + hw,
        "ci_lower_se": loc - scale,
        "ci_upper_se": loc + scale,
    }


def build_bayesian_group_descriptives_chart(
    groups: list[str],
    summaries: list[dict[str, float | None]],
    *,
    group_label: str,
    value_label: str,
    ci_level: float,
    test_value: float | None = None,
    connect_groups: bool = True,
    width: int = 420,
    height: int = 300,
) -> tuple[Any, str | None]:
    """Build Bayesian descriptives interval chart; returns `(chart, zero_var_caption_or_None)`."""
    estimates = [float(s["median"]) for s in summaries]  # type: ignore[arg-type]
    has_zero_var = any(
        (s["ci_lower"] is None or s["ci_upper"] is None) and math.isfinite(float(s["median"]))  # type: ignore[arg-type]
        for s in summaries
    )
    ci_lo = [float(s["ci_lower"]) if s["ci_lower"] is not None else float("nan") for s in summaries]
    ci_hi = [float(s["ci_upper"]) if s["ci_upper"] is not None else float("nan") for s in summaries]
    ci_pct = int(round(ci_level * 100))
    base = jg.descriptives_interval(
        groups=groups,
        estimates=estimates,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        group_label=group_label,
        value_label=value_label,
        interval_label=f"Mean ± {ci_pct}% CI",
        connect_groups=connect_groups,
        width=width,
        height=height,
    )
    chart: Any = base
    if test_value is not None:
        ref_df = pl.DataFrame({"y": [float(test_value)], "label": [f"Test value = {test_value:g}"]})
        ref_rule = (
            alt.Chart(ref_df)
            .mark_rule(strokeDash=[5, 4], strokeWidth=1.5, opacity=0.75)
            .encode(y="y:Q", tooltip=[alt.Tooltip("label:N", title="Reference")])
        )
        chart = alt.layer(base, ref_rule).properties(width=width, height=height)
    caption = (
        "Credible intervals are unavailable for measures with zero variance."
        if has_zero_var
        else None
    )
    return chart, caption


def build_bayesian_group_bar_chart(
    groups: list[str],
    summaries: list[dict[str, float | None]],
    *,
    group_label: str,
    value_label: str,
    error_type: Literal["ci", "se"],
    ci_level: float,
    fix_zero: bool,
    test_value: float | None = None,
    width: int = 420,
    height: int = 300,
) -> tuple[Any, str | None]:
    """Build Bayesian bar chart using CrI or posterior SE bounds; returns `(chart, caption)`."""
    estimates = [float(s["median"]) for s in summaries]  # type: ignore[arg-type]
    if error_type == "se":
        lo_key, hi_key = "ci_lower_se", "ci_upper_se"
        lbl = "± 1 SE"
        caption: str | None = None
    else:
        lo_key, hi_key = "ci_lower", "ci_upper"
        lbl = f"{int(round(ci_level * 100))}% CI"
        has_zero_var = any(
            (s["ci_lower"] is None or s["ci_upper"] is None) and math.isfinite(float(s["median"]))  # type: ignore[arg-type]
            for s in summaries
        )
        caption = (
            "Credible intervals are unavailable for measures with zero variance."
            if has_zero_var
            else None
        )
    ci_lo = [float(s[lo_key]) if s[lo_key] is not None else float("nan") for s in summaries]
    ci_hi = [float(s[hi_key]) if s[hi_key] is not None else float("nan") for s in summaries]
    base = jg.bar_plot(
        groups=groups,
        estimates=estimates,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        group_label=group_label,
        value_label=value_label,
        interval_label=lbl,
        fix_zero=fix_zero,
        width=width,
        height=height,
    )
    chart: Any = base
    if test_value is not None:
        ref_df = pl.DataFrame({"y": [float(test_value)], "label": [f"Test value = {test_value:g}"]})
        ref_rule = (
            alt.Chart(ref_df)
            .mark_rule(strokeDash=[5, 4], strokeWidth=1.5, opacity=0.75)
            .encode(y="y:Q", tooltip=[alt.Tooltip("label:N", title="Reference")])
        )
        chart = alt.layer(base, ref_rule).properties(width=width, height=height)
    return chart, caption


class PosteriorCurveData(BaseModel):
    x: list[float]
    prior_density: list[float]
    posterior_density: list[float]
    median: float
    ci_lower: float
    ci_upper: float
    prior_at_zero: float
    posterior_at_zero: float


def coerce_bayesian_prior_fields(data: dict[str, Any]) -> dict[str, Any]:
    """Translate JASP QML `SubjectivePriors` camelCase options into `(prior_type, prior_location, prior_scale, prior_df)`."""
    out = dict(data)

    # Support camelCase aliases
    aliases = {
        "bayesFactorType": "bf_type",
        "test": "test_type",
        "wilcoxonSamples": "wilcoxon_samples",
        "priorAndPosteriorPlot": "prior_and_posterior_plot",
        "priorAndPosteriorPlotAdditionalInfo": "prior_and_posterior_plot_additional_info",
        "priorAndPosteriorPlotCiLevel": "prior_and_posterior_plot_ci_level",
        "bfRobustnessPlot": "bf_robustness_plot",
        "bfRobustnessPlotAdditionalInfo": "bf_robustness_plot_additional_info",
        "bfSequentialPlot": "bf_sequential_plot",
        "bfSequentialPlotRobustness": "bf_sequential_plot_robustness",
        "descriptivesPlot": "descriptives_plot",
        "descriptivesPlotCiLevel": "descriptives_plot_ci_level",
        "barPlot": "bar_plot",
        "barPlotErrorType": "bar_plot_error_type",
        "barPlotCiLevel": "bar_plot_ci_level",
        "barPlotYAxisFixedToZero": "bar_plot_y_axis_fixed_to_zero",
        "raincloudPlot": "raincloud_plot",
        "raincloudPlotHorizontal": "raincloud_horizontal",
        "differenceRaincloudPlot": "difference_raincloud_plot",
        "differenceRaincloudPlotHorizontal": "difference_raincloud_horizontal",
        "naAction": "na_action",
        "testValue": "test_value",
        "setSeed": "set_seed",
        "standardizedEffectSize": "standardized_effect_size",
        "effectSizeStandardized": "effect_size_standardized",
        "defaultStandardizedEffectSize": "default_standardized_effect_size",
        "priorWidth": "prior_width",
        "informativeStandardizedEffectSize": "informative_standardized_effect_size",
        "informativeCauchyLocation": "informative_cauchy_location",
        "informativeCauchyScale": "informative_cauchy_scale",
        "informativeTLocation": "informative_t_location",
        "informativeTScale": "informative_t_scale",
        "informativeTDf": "informative_t_df",
        "informativeNormalMean": "informative_normal_mean",
        "informativeNormalStd": "informative_normal_std",
    }
    out = apply_aliases(out, aliases)

    if "alternative" in out:
        out["alternative"] = normalize_alternative(out["alternative"])

    # Normalize QML SubjectivePriors -> prior_type / prior_location / prior_scale / prior_df
    # Wilcoxon / Mann-Whitney always uses the default zero-centered Cauchy priorWidth,
    # ignoring informative prior settings even if present in options.
    if out.get("test_type") in ("wilcoxon", "mann_whitney") or out.get("test") in ("wilcoxon", "mann_whitney"):
        out["prior_type"] = "default"
        if "prior_width" in out and "prior_scale" not in out:
            out["prior_scale"] = float(out["prior_width"])
    elif "effect_size_standardized" in out and "prior_type" not in out:
        mode = str(out["effect_size_standardized"])
        if mode == "default":
            out["prior_type"] = "default"
            if "prior_width" in out and "prior_scale" not in out:
                out["prior_scale"] = float(out["prior_width"])
        else:
            inf_type = str(out.get("informative_standardized_effect_size", "cauchy")).lower()
            if inf_type == "normal":
                out["prior_type"] = "normal"
                out.setdefault("prior_location", float(out.get("informative_normal_mean", 0.0)))
                out.setdefault("prior_scale", float(out.get("informative_normal_std", 0.707)))
            elif inf_type == "t":
                out["prior_type"] = "t"
                out.setdefault("prior_location", float(out.get("informative_t_location", 0.0)))
                out.setdefault("prior_scale", float(out.get("informative_t_scale", 0.707)))
                out.setdefault("prior_df", float(out.get("informative_t_df", 1.0)))
            else:
                out["prior_type"] = "cauchy"
                out.setdefault("prior_location", float(out.get("informative_cauchy_location", 0.0)))
                out.setdefault("prior_scale", float(out.get("informative_cauchy_scale", 0.707)))
    elif "prior_width" in out and "prior_scale" not in out:
        out["prior_scale"] = float(out["prior_width"])

    for ci_key in (
        "prior_and_posterior_plot_ci_level",
        "descriptives_plot_ci_level",
        "bar_plot_ci_level",
    ):
        if ci_key in out:
            out[ci_key] = normalize_ci_level(out[ci_key])

    return out


@jasp.step
def compute_posterior_curve_generic(
    t_stat: float,
    n1: int,
    n2: int | None,
    prior_type: PriorType,
    prior_location: float,
    prior_scale: float,
    prior_df: float,
    alternative: Alternative,
    ci_level: float = 0.95,
) -> PosteriorCurveData:
    """Compute prior & posterior densities + median & CrI for 1-sample, paired (`n2=None`), or 2-sample t-test."""
    jb = import_jaspbayes()
    if prior_type == "default":
        res = jb.ttest_posterior_summary(
            t_stat,
            n1,
            n2,
            rscale=prior_scale,
            alternative=alternative,
            ci_level=ci_level,
            n_points=200,
        )
    else:
        res = jb.informed_posterior_summary(
            t_stat,
            n1,
            n2,
            prior_type=prior_type,
            location=prior_location,
            scale=prior_scale,
            df=prior_df,
            alternative=alternative,
            ci_level=ci_level,
            n_points=200,
        )
    return PosteriorCurveData(
        x=[float(v) for v in res["x"]],
        prior_density=[float(v) for v in res["prior_density"]],
        posterior_density=[float(v) for v in res["posterior_density"]],
        median=float(res["median"]),
        ci_lower=float(res["ci_lower"]),
        ci_upper=float(res["ci_upper"]),
        prior_at_zero=float(res["prior_at_zero"]),
        posterior_at_zero=float(res["posterior_at_zero"]),
    )


def build_wilcoxon_posterior_curve(
    *,
    median_raw: float,
    ci_lower_95: float,
    ci_upper_95: float,
    bf10: float,
    n1: int,
    n2: int | None,
    rscale: float,
    alternative: Alternative,
    ci_level: float = 0.95,
    n_points: int = 200,
) -> PosteriorCurveData:
    """Reconstruct shifted-t posterior & Cauchy prior densities for Wilcoxon / Mann-Whitney priorAndPosteriorPlot."""
    df = float(max(1, (n1 + n2 - 2) if n2 is not None else (n1 - 1)))
    z975 = float(stats.t.ppf(0.975, df=df))
    scale = (ci_upper_95 - ci_lower_95) / (2.0 * z975) if z975 > 0.0 else 0.1
    if not math.isfinite(scale) or scale <= 1e-6:
        scale = max(1e-3, 1.0 / math.sqrt(max(n1, 2)))
    loc = float(median_raw)

    prior_scale = max(float(rscale), 1e-6)
    prior_dist = stats.cauchy(loc=0.0, scale=prior_scale)
    post_dist = stats.t(df=df, loc=loc, scale=scale)

    p_lo_untr = float(post_dist.ppf(0.01))
    p_hi_untr = float(post_dist.ppf(0.99))
    pr0_two = float(prior_dist.pdf(0.0))

    if alternative == "two-sided":
        x_min = min(-2.0, p_lo_untr)
        x_max = max(2.0, p_hi_untr)
        xs = np.linspace(x_min, x_max, n_points)
        prior_y = prior_dist.pdf(xs)
        post_y = post_dist.pdf(xs)
        prior0 = pr0_two
        post0 = float(post_dist.pdf(0.0))
        alpha_half = (1.0 - ci_level) / 2.0
        med = loc
        ci_lo = float(post_dist.ppf(alpha_half))
        ci_hi = float(post_dist.ppf(1.0 - alpha_half))
    elif alternative == "greater":
        cdf0 = float(post_dist.cdf(0.0))
        mass = max(1.0 - cdf0, 1e-12)
        q_lo = cdf0 + mass * ((1.0 - ci_level) / 2.0)
        q_med = cdf0 + mass * 0.5
        q_hi = cdf0 + mass * (1.0 - (1.0 - ci_level) / 2.0)
        x_max = max(2.0, float(post_dist.ppf(min(0.999999, cdf0 + mass * 0.99))))
        xs = np.linspace(0.0, x_max, n_points)
        prior_y = 2.0 * prior_dist.pdf(xs)
        post_y = post_dist.pdf(xs) / mass
        prior0 = 2.0 * pr0_two
        post0 = (prior0 / bf10) if (math.isfinite(bf10) and bf10 > 0.0) else float(post_y[0])
        if not math.isfinite(post0):
            post0 = float(post_y[0])
        med = float(post_dist.ppf(min(0.999999, q_med)))
        ci_lo = float(post_dist.ppf(min(0.999999, q_lo)))
        ci_hi = float(post_dist.ppf(min(0.999999, q_hi)))
    else:
        cdf0 = float(post_dist.cdf(0.0))
        mass = max(cdf0, 1e-12)
        q_lo = mass * ((1.0 - ci_level) / 2.0)
        q_med = mass * 0.5
        q_hi = mass * (1.0 - (1.0 - ci_level) / 2.0)
        x_min = min(-2.0, float(post_dist.ppf(max(1e-6, mass * 0.01))))
        xs = np.linspace(x_min, 0.0, n_points)
        prior_y = 2.0 * prior_dist.pdf(xs)
        post_y = post_dist.pdf(xs) / mass
        prior0 = 2.0 * pr0_two
        post0 = (prior0 / bf10) if (math.isfinite(bf10) and bf10 > 0.0) else float(post_y[-1])
        if not math.isfinite(post0):
            post0 = float(post_y[-1])
        med = float(post_dist.ppf(max(1e-6, q_med)))
        ci_lo = float(post_dist.ppf(max(1e-6, q_lo)))
        ci_hi = float(post_dist.ppf(max(1e-6, q_hi)))

    return PosteriorCurveData(
        x=[float(v) for v in xs],
        prior_density=[float(v) for v in prior_y],
        posterior_density=[float(v) for v in post_y],
        median=float(med),
        ci_lower=float(ci_lo),
        ci_upper=float(ci_hi),
        prior_at_zero=float(prior0),
        posterior_at_zero=float(post0),
    )


@jasp.step
def compute_robustness_curve_generic(
    t_stat: float,
    n1: int,
    n2: int | None,
    alternative: Alternative,
    user_rscale: float,
) -> pl.DataFrame:
    """Sweep Cauchy prior width r in [0.0005, max(1.5, user_rscale)] (400+ pts) using parallel Rust `jaspbayes_rs`."""
    jb = import_jaspbayes()
    grid = np.unique(
        np.concatenate(
            [
                np.linspace(0.0005, max(1.5, user_rscale), 400),
                [user_rscale, math.sqrt(2.0) / 2.0, 1.0, math.sqrt(2.0)],
            ]
        )
    )
    res = jb.robustness_curve(
        t_stat, n1, n2, r_values=grid.tolist(), alternative=alternative
    )
    return pl.DataFrame(
        {
            "rscale": [float(v) for v in res["rscales"]],
            "bf10": [float(v) for v in res["bf10"]],
            "log_bf10": [float(v) for v in res["log_bf10"]],
        }
    )


def build_sequential_robustness_chart(
    n: np.ndarray,
    user_bf10: np.ndarray,
    user_log_bf10: np.ndarray,
    wide_bf10: np.ndarray,
    wide_log_bf10: np.ndarray,
    ultrawide_bf10: np.ndarray,
    ultrawide_log_bf10: np.ndarray,
    *,
    user_rscale: float,
    hypothesis: jg.Hypothesis,
    bf_type: jg.BFType,
    width: int = 480,
    height: int = 320,
) -> alt.LayerChart | alt.VConcatChart:
    """Sequential analysis plot with User, Wide (r=1), Ultrawide (r=sqrt(2)), Jeffreys bands, and pizza wheel."""
    series = [
        (f"User (r = {user_rscale:.3f})", user_bf10, user_log_bf10),
        ("Wide (r = 1)", wide_bf10, wide_log_bf10),
        ("Ultrawide (r = √2)", ultrawide_bf10, ultrawide_log_bf10),
    ]
    plot_bf_type: jg.BFType = bf_type
    all_y: list[float] = []
    for _, bf_a, lbf_a in series:
        for b, lb in zip(bf_a.tolist(), lbf_a.tolist()):
            all_y.append(jg.bf_display_value(float(b), plot_bf_type, log_bf10=float(lb)))
    if plot_bf_type != "LogBF10" and any((not math.isfinite(y)) or y <= 0.0 for y in all_y):
        plot_bf_type = "LogBF10"

    rows: list[dict[str, Any]] = []
    for lbl, bf_a, lbf_a in series:
        for ni, b, lb in zip(n.tolist(), bf_a.tolist(), lbf_a.tolist()):
            yv = jg.bf_display_value(float(b), plot_bf_type, log_bf10=float(lb))
            rows.append({"n": int(ni), "y": float(yv), "prior": lbl})

    df = pl.DataFrame(rows)
    y_title = jg.bf_symbol(plot_bf_type, hypothesis)
    y_scale = alt.Scale(type="linear") if plot_bf_type == "LogBF10" else alt.Scale(type="log")
    lines = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0)
        .encode(
            x=alt.X("n:Q", title="n"),
            y=alt.Y("y:Q", title=y_title, scale=y_scale),
            color=alt.Color("prior:N", title="Prior"),
            strokeDash=alt.StrokeDash("prior:N", title="Prior"),
            tooltip=[
                alt.Tooltip("prior:N", title="Prior"),
                alt.Tooltip("n:Q", title="n"),
                alt.Tooltip("y:Q", format=".3f", title=y_title),
            ],
        )
    )
    null_y = 0.0 if plot_bf_type == "LogBF10" else 1.0
    rules_df, labels_df = jg.jeffreys_thresholds_df(
        min(df["y"].min(), null_y),
        max(df["y"].max(), null_y),
        bf_type=plot_bf_type,
        hypothesis=hypothesis,
    )
    layers: list[alt.Chart] = [lines]
    if rules_df.height > 0:
        null_df = rules_df.filter(pl.col("is_null"))
        other_df = rules_df.filter(~pl.col("is_null"))
        if other_df.height > 0:
            layers.insert(
                0,
                alt.Chart(other_df)
                .mark_rule(strokeDash=[3, 3], opacity=0.35, strokeWidth=1.0)
                .encode(y="y:Q"),
            )
        if null_df.height > 0:
            layers.insert(
                0,
                alt.Chart(null_df)
                .mark_rule(opacity=0.6, strokeWidth=1.2)
                .encode(y="y:Q"),
            )
    if labels_df.height > 0:
        lbl_df = labels_df.with_columns(pl.lit(float(n.max())).alias("x_edge"))
        layers.append(
            alt.Chart(lbl_df)
            .mark_text(align="right", dx=-4, fontSize=9.5, opacity=0.65)
            .encode(x="x_edge:Q", y="y:Q", text="evidence:N")
        )
    main_chart = alt.layer(*layers).properties(width=width, height=height)

    final_bf10 = float(user_bf10[-1])
    final_log_bf10 = float(user_log_bf10[-1])
    hdr_sym = jg.bf_symbol(bf_type, hypothesis)
    summary_lines = [
        f"User (r = {user_rscale:.3f}): {hdr_sym} = {jg.format_bf_text(final_bf10, bf_type, log_bf10=final_log_bf10)}",
        jg.jeffreys_evidence_label(final_bf10, hypothesis),
    ]
    text_df = pl.DataFrame(
        [{"line": line, "row": idx} for idx, line in enumerate(summary_lines)]
    )
    summary = (
        alt.Chart(text_df)
        .mark_text(align="left", baseline="middle", fontSize=11)
        .encode(
            x=alt.value(6),
            y=alt.Y("row:O", axis=None),
            text="line:N",
        )
        .properties(width=max(180, width - 190), height=max(64, len(summary_lines) * 18))
    )
    pizza = jg.bf_pizza(final_bf10, hypothesis=hypothesis, size=76)
    header = alt.hconcat(summary, pizza, spacing=12).resolve_scale(color="independent")
    return alt.vconcat(header, main_chart, spacing=6).resolve_scale(
        color="independent", strokeDash="independent"
    )


def _load_indexed_frame(
    sub: jasp.DatasetView,
    listwise_cols: list[str] | None = None,
) -> pl.DataFrame:
    base_ids = sub.base_row_ids()
    raw_df = sub.to_polars()
    if base_ids is not None and len(base_ids) == raw_df.height:
        raw_indexed = raw_df.with_columns(pl.Series("_row_id", base_ids))
    else:
        raw_indexed = raw_df.with_row_index("_row_id")
    if listwise_cols:
        raw_indexed = raw_indexed.drop_nulls()
        for col in listwise_cols:
            raw_indexed = raw_indexed.filter(pl.col(col).cast(pl.Float64).is_finite())
    return raw_indexed


@jasp.step(
    cache="never",
    max_rows=100_000,
    limit_id="ttest_qq_plot",
    title="Q-Q Plot",
)
def load_qq_indexed_frame(
    sub: jasp.DatasetView,
    listwise_cols: list[str] | None = None,
) -> pl.DataFrame:
    """Load row-level frame for Q-Q plots (guarded to prevent browser/memory overload on large N)."""
    return _load_indexed_frame(sub, listwise_cols)


@jasp.step(
    cache="never",
    max_rows=50_000,
    limit_id="ttest_raincloud_plot",
    title="Raincloud Plot",
)
def load_raincloud_indexed_frame(
    sub: jasp.DatasetView,
    listwise_cols: list[str] | None = None,
) -> pl.DataFrame:
    """Load row-level frame for raincloud plots (guarded to prevent overplotting and OOM on large N)."""
    return _load_indexed_frame(sub, listwise_cols)
