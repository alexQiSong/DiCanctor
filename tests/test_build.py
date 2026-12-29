"""Check that expression rows follow the requested sample order."""
import pandas as pd

import build_patient_table as build


def test_expression_rows_follow_requested_order(tmp_path, monkeypatch):
    pd.DataFrame({"sample": ["g1"], "s1": [1.0], "s2": [2.0]}).to_csv(
        tmp_path / "tcga_RSEM_gene_tpm.gz", sep="\t", index=False)
    monkeypatch.setattr(build, "RAW", tmp_path)
    x = build.read_expression(["s2", "s1"])
    assert list(x.index) == ["s2", "s1"]
    assert x.loc["s2", "g1"] > x.loc["s1", "g1"]
