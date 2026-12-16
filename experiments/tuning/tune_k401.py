"""
Hyperparameter tuning for Use case 1 (401(k)), as described in Appendix B:
grid search with inner 5-fold cross-validation restricted to the training
partition D_tr; the objective is the inner-fold IPW (Hajek) policy value of
the induced rule pi_M = 1{tau_hat > 0}, computed on the held-out inner fold
with the common propensity model fitted on the inner training folds.

D_ev and D_po are never used, so tuning cannot see the data on which M* is
selected (D_ev) or on which the gate is evaluated (D_po).

Usage (from the repository root):
    python experiments/tuning/tune_k401.py --models S-GBM "Causal Forest"
Results: experiments/tuning/results/k401_<model>.csv (one row per
configuration) and k401_best_<model>.json (best configuration and the
inner-CV value of the current MODEL_PARAMS for comparison).
"""
import argparse
import itertools
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
warnings.filterwarnings("ignore")

from main import (MODEL_PARAMS, CausalEvaluator, build_model, fit_model, induced_policy,  # noqa: E402
                  load_config, make_propensity, policy_value, prepare_data,
                  read_table, split_data, tau_hat)

CONFIG = "examples/k401/config.json"
PROPENSITY_DEPTH = 6   # outcome-blind choice of the common g for Use case 1 (Section 5)
FOLDS, SEED = 5, 42
OUT = os.path.join(ROOT, "experiments", "tuning", "results")


def grid(**axes):
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*axes.values())]


GRIDS = {
    "S-kNN": grid(n_neighbors=[5, 7, 15, 30, 50], metric=["l1", "l2"]),
    # "simple" improvement
    "S-GBM": grid(n_estimators=[100, 200, 400], max_depth=[2, 3, 5],
                  learning_rate=[0.03, 0.05, 0.1], random_state=[42]),
    "Causal Forest": grid(n_estimators=[100, 300], min_samples_leaf=[5, 10, 20],
                          max_depth=[None, 10], random_state=[42]),
    "DR-Learner": grid(model_regression=["auto", "gbf"],
                       min_propensity=[1e-6, 0.01], random_state=[42]),
    # wider search
    "C-XGBoost": grid(n_estimators=[100, 200, 400], max_depth=[3, 4, 6],
                      learning_rate=[0.05, 0.1], min_child_weight=[1, 2, 5],
                      max_leaves=[4, 8], tree_method=["hist"]),
    "C-XGBoost (treg)": grid(n_estimators=[100, 150, 300], max_depth=[3, 5],
                             learning_rate=[0.05, 0.1], min_child_weight=[1, 2],
                             max_leaves=[4, 8], reg_alpha=[1.0, 3.0],
                             tree_method=["hist"], epsilon=[0.001]),
}


def inner_cv_value(name, params, X, T, Y, folds, evaluator):
    """Mean and per-fold IPW policy value of the induced rule over the inner folds."""
    vals, treat = [], []
    for tr, va in folds:
        g_model = make_propensity({"propensity": {"max_depth": PROPENSITY_DEPTH}})
        g_model.fit(X[tr], T[tr])
        g = np.clip(g_model.predict_proba(X[va])[:, 1], *evaluator.propensity_clip)
        model = build_model(name, params,
                            propensity_model=make_propensity(
                                {"propensity": {"max_depth": PROPENSITY_DEPTH}}))
        fit_model(model, name, params, X[tr], T[tr], Y[tr])
        pred = model.predict(X[va])
        pi = induced_policy(pred, evaluator)
        tau = tau_hat(pred)
        if pi.mean() < 0.01 or pi.mean() > 0.99 or np.std(tau) < 1e-9:
            return None, None, float(pi.mean())       # degenerate in some fold
        vals.append(policy_value(Y[va], T[va], g, pi))
        treat.append(float(pi.mean()))
    return float(np.mean(vals)), [float(v) for v in vals], float(np.mean(treat))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(GRIDS))
    args = ap.parse_args()

    cfg = load_config(CONFIG)
    df = read_table(cfg["data"])
    X, T, Y, _ = prepare_data(df, cfg)
    Xtr, Ttr, Ytr = split_data(X.values, T, Y, cfg)["train"]
    evaluator = CausalEvaluator(outcome_type="continuous", outcome_direction="beneficial")
    folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(Xtr, Ttr))
    os.makedirs(OUT, exist_ok=True)

    for name in args.models:
        slug = name.replace(" ", "_").replace("(", "").replace(")", "")
        current = MODEL_PARAMS["k401"][name]
        cur, _, _ = inner_cv_value(name, current, Xtr, Ttr, Ytr, folds, evaluator)
        print(f"{name} current {current} -> {cur}", flush=True)
        rows = []
        t0 = time.time()
        for k, params in enumerate(GRIDS[name]):
            mean, per_fold, treat = inner_cv_value(name, params, Xtr, Ttr, Ytr, folds, evaluator)
            rows.append({**{f"param_{p}": v for p, v in params.items()},
                         "inner_cv_policy_value": mean, "fold_values": per_fold,
                         "treat_rate": treat, "degenerate": mean is None})
            print(f"{name} [{k + 1}/{len(GRIDS[name])}] {params} -> "
                  f"{'degenerate' if mean is None else f'{mean:.1f}'} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(
                os.path.join(OUT, f"k401_{slug}.csv"), index=False)
        ok = [(r, p) for r, p in zip(rows, GRIDS[name]) if not r["degenerate"]]
        r, p = max(ok, key=lambda rp: rp[0]["inner_cv_policy_value"])
        json.dump({"model": name, "params": p,
                   "inner_cv_policy_value": r["inner_cv_policy_value"],
                   "current_params": current, "current_inner_cv_policy_value": cur,
                   "n_configurations": len(rows)},
                  open(os.path.join(OUT, f"k401_best_{slug}.json"), "w"), indent=2)
        print(f"BEST {name}: {p} -> {r['inner_cv_policy_value']:.1f}", flush=True)


if __name__ == "__main__":
    main()
