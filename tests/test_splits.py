"""Leakage and split-rule checks on synthetic data."""
import numpy as np
import pandas as pd

from splits import assign_splits, select_genes


def make_clin() -> pd.DataFrame:
    """One eligible type (A, 100 deaths) and one small type (B, 10 deaths)."""
    return pd.DataFrame({"cancer_type": ["A"] * 200 + ["B"] * 100,
                         "OS": [1] * 100 + [0] * 100 + [1] * 10 + [0] * 90,
                         "OS.time": 100.0}, index=[f"p{i}" for i in range(300)])


def test_split_ratios():
    clin = make_clin()
    split = assign_splits(clin, 0)
    counts = split.groupby(clin["cancer_type"]).value_counts()
    assert counts["A"].to_dict() == {"train": 120, "val": 40, "test": 40}
    assert counts["B"].to_dict() == {"train": 76, "val": 24}  # strata of 10 and 90
    assert split.equals(assign_splits(clin, 0))


def test_gene_stats_come_from_given_rows():
    x = pd.DataFrame(np.random.default_rng(0).normal(size=(40, 5)), columns=list("abcde"))
    types = pd.Series(["A"] * 20 + ["B"] * 20)
    stats = select_genes(x, types, ["A", "B"], "within")
    assert np.allclose(stats["mean"], x[stats.index].mean())
    assert np.allclose(stats["std"], x[stats.index].std())
