"""NEO JASP Python T-Tests module (`jaspTTestsNeo`)."""

from importlib.resources import files
from pathlib import Path

import jasp

from .bayesian_independent import (
    BayesianTTestIndependentOptions,
    ttest_bayesian_independent,
)
from .bayesian_one_sample import (
    BayesianTTestOneSampleOptions,
    ttest_bayesian_one_sample,
)
from .bayesian_paired import (
    BayesianTTestPairedOptions,
    ttest_bayesian_paired,
)
from .independent import TTestIndependentOptions, ttest_independent
from .one_sample import TTestOneSampleOptions, ttest_one_sample
from .paired import TTestPairedOptions, ttest_paired

_UI_DIR = Path(str(files("jasp_ttests") / "jaspTTestsNeo"))

MODULE = jasp.JaspModule(
    name="jaspTTestsNeo",
    version="0.1.0",
    analyses={
        "TTestIndependentSamples": ttest_independent,
        "TTestPairedSamples": ttest_paired,
        "TTestOneSample": ttest_one_sample,
        "TTestBayesianIndependentSamples": ttest_bayesian_independent,
        "TTestBayesianPairedSamples": ttest_bayesian_paired,
        "TTestBayesianOneSample": ttest_bayesian_one_sample,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "MODULE",
    "BayesianTTestIndependentOptions",
    "BayesianTTestOneSampleOptions",
    "BayesianTTestPairedOptions",
    "TTestIndependentOptions",
    "TTestOneSampleOptions",
    "TTestPairedOptions",
    "ttest_bayesian_independent",
    "ttest_bayesian_one_sample",
    "ttest_bayesian_paired",
    "ttest_independent",
    "ttest_one_sample",
    "ttest_paired",
]
