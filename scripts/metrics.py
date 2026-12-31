"""C-index within each cancer type."""
import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored, concordance_index_ipcw
from sksurv.util import Surv


def cindex_by_type(clin: pd.DataFrame, risk: pd.Series, types: list[str]) -> pd.Series:
    """Harrell's C-index of the risk scores in each cancer type."""
    out = {}
    for t in types:
        d = clin[clin["cancer_type"] == t]
        out[t] = concordance_index_censored(d["OS"] == 1, d["OS.time"], risk[d.index])[0]
    return pd.Series(out)


def uno_by_type(train: pd.DataFrame, clin: pd.DataFrame, risk: pd.Series, types: list[str]) -> pd.Series:
    """Uno's C-index per type; censoring weights come from that type's training patients."""
    out = {}
    for t in types:
        tr, d = train[train["cancer_type"] == t], clin[clin["cancer_type"] == t]
        tau = tr["OS.time"].max() - 1  # weights are undefined beyond training follow-up
        time = np.minimum(d["OS.time"], tau)
        event = (d["OS"] == 1) & (d["OS.time"] < tau)
        out[t] = concordance_index_ipcw(Surv.from_arrays(tr["OS"] == 1, tr["OS.time"]),
                                        Surv.from_arrays(event, time), risk[d.index], tau=tau)[0]
    return pd.Series(out)
