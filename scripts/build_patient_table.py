"""Build the patient-level tables from the raw TCGA files.

Keeps one primary tumor per patient (barcode type 01; 03 for LAML) that has both
expression and clinical data. Expression is converted to log2(TPM+1) (a fixed,
per-value transform, so no split leakage). HVG selection and z-scoring come later,
per split.

Usage: python scripts/build_patient_table.py
Output: data/processed/expression.parquet (patients x genes), clinical.parquet (patients)
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
RAW, OUT = DATA / "raw", DATA / "processed"


def select_primary(clin: pd.DataFrame) -> pd.DataFrame:
    """Clinical rows for primary tumors only: type 01, or 03 for LAML (blood cancer)."""
    t = clin["sample"].str[13:15]
    keep = (t == "01") | ((t == "03") & (clin["cancer type abbreviation"] == "LAML"))
    return clin[keep]


def read_expression(samples: list[str]) -> pd.DataFrame:
    """Read the given sample columns of the Toil matrix; return patients-by-genes log2(TPM+1)."""
    x = pd.read_csv(RAW / "tcga_RSEM_gene_tpm.gz", sep="\t", index_col=0,
                    usecols=["sample", *samples], dtype={s: np.float32 for s in samples})
    x = np.log2(2.0 ** x - 0.001 + 1).astype(np.float32)  # log2(TPM+0.001) -> log2(TPM+1)
    return x[samples].T  # usecols keeps file order, so reorder to the requested samples


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    clin = select_primary(pd.read_csv(RAW / "TCGA_CDR_survival.tsv", sep="\t"))
    header = pd.read_csv(RAW / "tcga_RSEM_gene_tpm.gz", sep="\t", nrows=0).columns
    clin = clin[clin["sample"].isin(header)].set_index("_PATIENT")
    assert clin.index.is_unique  # one primary sample per patient

    expr = read_expression(clin["sample"].tolist())
    assert list(expr.index) == list(clin["sample"])  # rows must match before relabeling
    expr.index = clin.index  # patient IDs
    clin = clin.rename(columns={"cancer type abbreviation": "cancer_type",
                                "age_at_initial_pathologic_diagnosis": "age",
                                "ajcc_pathologic_tumor_stage": "stage"})
    clin["stage"] = clin["stage"].where(clin["stage"].str.startswith("Stage", na=False), clin["clinical_stage"])
    clin["site"] = clin["sample"].str[5:7]  # tissue source site, for the confounding check
    cols = ["sample", "cancer_type", "age", "gender", "stage", "site", "OS", "OS.time", "PFI", "PFI.time"]
    clin[cols].to_parquet(OUT / "clinical.parquet")
    expr.to_parquet(OUT / "expression.parquet")

    print("expression", expr.shape, "| min/max", float(expr.values.min()), float(expr.values.max()))
    print(clin.groupby("cancer_type").agg(n=("OS", "size"), OS_events=("OS", "sum"),
                                         PFI_events=("PFI", "sum")).T.to_string())
