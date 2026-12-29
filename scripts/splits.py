"""Helpers for patient splits, gene selection and standardization."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"
SPLITS = DATA / "splits"
MIN_DEATHS = 50
N_GENES = 2000


def os_status(clin: pd.DataFrame) -> pd.Series:
    """Label each patient death, censored or missing (no usable OS time)."""
    usable = clin["OS"].notna() & (clin["OS.time"] > 0)
    return pd.Series(np.where(~usable, "missing", np.where(clin["OS"] == 1, "death", "censored")),
                     index=clin.index)


def eligible_types(clin: pd.DataFrame) -> list[str]:
    """Cancer types with enough observed deaths to be tested."""
    deaths = (os_status(clin) == "death").groupby(clin["cancer_type"]).sum()
    return sorted(deaths[deaths >= MIN_DEATHS].index)


def assign_splits(clin: pd.DataFrame, seed: int) -> pd.Series:
    """Split within cancer type and OS status: 60/20/20 if eligible, else 75/25/0."""
    rng = np.random.default_rng(seed)
    eligible = set(eligible_types(clin))
    split = pd.Series("", index=clin.index, name="split")
    for (cancer, _), group in clin.groupby([clin["cancer_type"], os_status(clin)]):
        ids, n = rng.permutation(group.index), len(group)
        train_end, val_end = (round(0.6 * n), round(0.8 * n)) if cancer in eligible else (round(0.75 * n), n)
        split[ids[:train_end]] = "train"
        split[ids[train_end:val_end]] = "val"
        split[ids[val_end:]] = "test"
    return split


def select_genes(train: pd.DataFrame, types: pd.Series, eligible: list[str], method: str) -> pd.DataFrame:
    """Top genes by variance; return their training mean and std.

    train: training patients x genes; types: their cancer types.
    method: "pooled" (variance over all patients) or "within" (mean of per-type variances).
    """
    x = train.to_numpy()
    if method == "pooled":
        score = x.var(axis=0, ddof=1, dtype=np.float64)
    else:
        score = np.mean([x[(types == t).to_numpy()].var(axis=0, ddof=1, dtype=np.float64)
                         for t in eligible], axis=0)
    top = np.argsort(-score, kind="stable")[:N_GENES]
    return pd.DataFrame({"mean": x[:, top].mean(axis=0, dtype=np.float64),
                         "std": x[:, top].std(axis=0, ddof=1, dtype=np.float64)},
                        index=train.columns[top].rename("gene"))


def load_split(seed: int, method: str) -> tuple[pd.DataFrame, pd.Series]:
    """Standardized expression (all patients x selected genes) and each patient's split."""
    split = pd.read_csv(SPLITS / f"seed{seed}.csv", index_col=0)["split"]
    stats = pd.read_csv(SPLITS / f"genes_{method}_seed{seed}.csv", index_col=0)
    expr = pd.read_parquet(DATA / "expression.parquet", columns=list(stats.index))
    z = (expr - stats["mean"]) / stats["std"]
    return z.astype(np.float32), split.loc[z.index]
