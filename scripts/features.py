"""Clinical covariates encoded for Cox models."""
import pandas as pd


def clinical_features(clin: pd.DataFrame, train: pd.Series) -> pd.DataFrame:
    """Age (training z-score), male indicator and stage I-IV indicators (unknown = all zero)."""
    age = (clin["age"] - clin.loc[train, "age"].mean()) / clin.loc[train, "age"].std()
    stage = clin["stage"].str.extract(r"^(?:Stage )?(IV|III|II|I)", expand=False)
    x = pd.DataFrame({"age": age.fillna(0), "male": clin["gender"] == "MALE"}, index=clin.index)
    for s in ("I", "II", "III", "IV"):
        x[f"stage_{s}"] = stage == s
    return x.astype(float)
