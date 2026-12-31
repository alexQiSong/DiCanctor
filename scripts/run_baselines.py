"""Fit survival baselines B1-B3 on each split, tune and score on validation. Test is not used.

B1: clinical Cox. B2: elastic-net Cox on expression. B3: expression (penalized) + clinical (unpenalized).
Usage: python scripts/run_baselines.py [within|pooled]
Output: results/baselines_<method>/ (summary.csv, per_type.csv, risk_seed*.csv)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cox import StratifiedCox, fit_elastic_net
from features import clinical_features
from metrics import cindex_by_type, uno_by_type
from splits import DATA, eligible_types, load_split, os_status

L1_RATIOS = (0.01, 0.1, 0.5, 0.9)
N_ALPHAS, ALPHA_MIN_RATIO = 25, 1e-3


def tensor(values) -> torch.Tensor:
    """Float64 tensor on the GPU."""
    return torch.tensor(np.asarray(values, dtype=np.float64), device="cuda")


def candidates(x, loss_fn, penalty, penalized: bool):
    """Yield (alpha, l1_ratio, beta, converged) along the regularization paths."""
    zero = torch.zeros(x.shape[1], dtype=torch.float64, device="cuda")
    if not penalized:  # clinical only: a tiny ridge keeps rare levels finite
        yield 1e-4, 0.0, *fit_elastic_net(x, loss_fn, 1e-4, 0.0, penalty, zero)
        return
    b = zero.clone().requires_grad_()
    loss_fn(x @ b).backward()
    top = (b.grad.abs() * (penalty > 0)).max().item()
    for l1_ratio in L1_RATIOS:
        beta = zero
        for alpha in np.geomspace(top / l1_ratio, top / l1_ratio * ALPHA_MIN_RATIO, N_ALPHAS):
            beta, converged = fit_elastic_net(x, loss_fn, alpha, l1_ratio, penalty, beta, tol=1e-6)
            yield alpha, l1_ratio, beta, converged


def run_model(name, features, penalty, clin, split, eligible):
    """Fit one baseline on training patients; keep the candidate with the best validation C-index."""
    train, val = clin[split == "train"], clin[split == "val"]
    x_train = tensor(features.loc[train.index])
    x_val = tensor(features.loc[val.index])
    loss_fn = StratifiedCox(tensor(train["OS.time"]), tensor(train["OS"]),
                            tensor(pd.factorize(train["cancer_type"])[0]).long())
    best = None
    for alpha, l1_ratio, beta, converged in candidates(x_train, loss_fn, tensor(penalty), name != "B1"):
        risk = pd.Series((x_val @ beta).cpu().numpy(), index=val.index)
        score = cindex_by_type(val, risk, eligible).mean()
        if best is None or score > best["cindex"]:
            best = {"model": name, "cindex": score, "alpha": alpha, "l1_ratio": l1_ratio,
                    "nonzero": int((beta != 0).sum()), "converged": converged, "risk": risk}
    risk = best.pop("risk")
    best["uno"] = uno_by_type(train, val, risk, eligible).mean()
    return best, cindex_by_type(val, risk, eligible), risk


if __name__ == "__main__":
    method = sys.argv[1] if len(sys.argv) > 1 else "within"
    out = Path(__file__).resolve().parent.parent / "results" / f"baselines_{method}"
    out.mkdir(parents=True, exist_ok=True)
    clin = pd.read_parquet(DATA / "clinical.parquet")
    eligible = eligible_types(clin)
    usable = os_status(clin) != "missing"
    summary, per_type = [], []
    for seed in range(5):
        z, split = load_split(seed, method)
        clinical = clinical_features(clin, split == "train")
        expr = z.loc[clin.index]
        both = pd.concat([expr, clinical], axis=1)
        models = {"B1": (clinical, np.ones(clinical.shape[1])),
                  "B2": (expr, np.ones(expr.shape[1])),
                  "B3": (both, np.r_[np.ones(expr.shape[1]), np.zeros(clinical.shape[1])])}
        risks = {}
        for name, (features, penalty) in models.items():
            row, types, risks[name] = run_model(name, features, penalty, clin[usable], split[usable], eligible)
            summary.append({"seed": seed, **row})
            per_type.append(types.rename_axis("cancer_type").rename("cindex").reset_index()
                            .assign(seed=seed, model=name))
            print(f"seed {seed} {name}: val C {row['cindex']:.3f} (Uno {row['uno']:.3f}) alpha {row['alpha']:.4g} "
                  f"l1 {row['l1_ratio']} nonzero {row['nonzero']} converged {row['converged']}", flush=True)
        pd.DataFrame(risks).to_csv(out / f"risk_seed{seed}.csv")
        pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
        pd.concat(per_type).to_csv(out / "per_type.csv", index=False)

    s = pd.DataFrame(summary).groupby("model")[["cindex", "uno", "nonzero"]].agg(["mean", "std"])
    print(s.round(3).to_string())
    table = pd.concat(per_type).pivot_table(index="cancer_type", columns="model", values="cindex")
    print(table.round(3).to_string())
