"""Create the split seeds and each split's gene lists with training-set mean and std.

Usage: python scripts/make_splits.py
Output: data/processed/splits/ (seed*.csv, genes_*_seed*.csv, summary.csv)
"""
import pandas as pd

from splits import DATA, SPLITS, assign_splits, eligible_types, os_status, select_genes

SEEDS = range(5)
METHODS = ("pooled", "within")


def summarize(clin: pd.DataFrame, split: pd.Series, seed: int) -> pd.DataFrame:
    """Patients, deaths and median follow-up per cancer type and split."""
    d = clin.assign(split=split, death=os_status(clin) == "death", seed=seed)
    return d.groupby(["seed", "cancer_type", "split"]).agg(
        n=("death", "size"), deaths=("death", "sum"), median_days=("OS.time", "median"))


if __name__ == "__main__":
    SPLITS.mkdir(exist_ok=True)
    clin = pd.read_parquet(DATA / "clinical.parquet")
    expr = pd.read_parquet(DATA / "expression.parquet")
    assert expr.index.equals(clin.index)
    eligible = eligible_types(clin)
    print(len(eligible), "eligible types:", " ".join(eligible))

    genes = {m: [] for m in METHODS}
    summaries = []
    for seed in SEEDS:
        split = assign_splits(clin, seed)
        split.to_csv(SPLITS / f"seed{seed}.csv")
        summaries.append(summarize(clin, split, seed))
        is_train = split == "train"
        train, types = expr[is_train], clin.loc[is_train, "cancer_type"]
        for method in METHODS:
            stats = select_genes(train, types, eligible, method)
            stats.to_csv(SPLITS / f"genes_{method}_seed{seed}.csv")
            genes[method].append(set(stats.index))
            print(f"seed {seed} {method}: {(stats['mean'] < 0.5).sum()} genes with mean log2(TPM+1) < 0.5")
        deaths = (os_status(clin) == "death").groupby(split).sum()
        print(f"seed {seed} patients {split.value_counts().to_dict()} deaths {deaths.to_dict()}")
        print(f"seed {seed} genes shared by pooled and within: {len(genes['pooled'][-1] & genes['within'][-1])}")

    pd.concat(summaries).to_csv(SPLITS / "summary.csv")
    for method in METHODS:
        print(f"{method}: {len(set.intersection(*genes[method]))} genes shared by all seeds")
