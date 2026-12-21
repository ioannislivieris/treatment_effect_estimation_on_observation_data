"""
Hyperparameter tuning for Use case 1 (401(k)), as described in Appendix B:
grid search with inner 5-fold cross-validation restricted to the training
partition D_tr; the objective is the inner-fold IPW (Hajek) policy value of
the induced rule pi_M = 1{b_hat > 0}, computed on the held-out inner fold
with the common propensity model fitted on the inner training folds.

D_ev and D_po are never used, so tuning cannot see the data on which M* is
selected (D_ev) or on which the gate is evaluated (D_po).

All ten candidate models are covered. S-LR and T-LR have no hyperparameters:
their single configuration is evaluated only for reference. Dragonnet is the
slowest model and therefore runs last.

The search itself (GRIDS, run) is shared with Use case 2 (tune_rhc.py).

Usage (from the repository root):
    python experiments/tuning/tune_k401.py                      # all models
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

PROPENSITY_DEPTH = 6   # outcome-blind choice of the common g for Use case 1 (Section 5)
FOLDS, SEED = 5, 42
OUT = os.path.join(ROOT, "experiments", "tuning", "results")


def grid(**axes):
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*axes.values())]


# The same grids are used for both use cases.
GRIDS = {
    # no hyperparameters: one configuration each
    "S-LR": [{}],
    "T-LR": [{}],
    "R-Forest": grid(n_estimators=[100, 150, 300], max_depth=[4, 6, 10],
                     min_samples_split=[2, 4, 10], random_state=[42]),
    "S-kNN": grid(n_neighbors=[5, 7, 15, 30, 50], metric=["l1", "l2"]),
    "S-GBM": grid(n_estimators=[100, 200, 400], max_depth=[2, 3, 5],
                  learning_rate=[0.03, 0.05, 0.1], random_state=[42]),
    "Causal Forest": grid(n_estimators=[100, 300], min_samples_leaf=[5, 10, 20],
                          max_depth=[None, 10], random_state=[42]),
    "DR-Learner": grid(model_regression=["auto", "gbf"],
                       min_propensity=[1e-6, 0.01], random_state=[42]),
    "C-XGBoost": grid(n_estimators=[100, 200, 400], max_depth=[3, 4, 6],
                      learning_rate=[0.05, 0.1], min_child_weight=[1, 2, 5],
                      max_leaves=[4, 8], tree_method=["hist"]),
    "C-XGBoost (treg)": grid(n_estimators=[100, 150, 300], max_depth=[3, 5],
                             learning_rate=[0.05, 0.1], min_child_weight=[1, 2],
                             max_leaves=[4, 8], reg_alpha=[1.0, 3.0],
                             tree_method=["hist"], epsilon=[0.001]),
    # small grid around the defaults of models/dragonnet.py (0.01, 1.0, 16)
    "Dragonnet": grid(reg_l2=[0.001, 0.01], loss_ratio=[0.5, 1.0],
                      batch_size=[16, 64]),
}


def inner_cv_value(name, params, X, T, Y, folds, evaluator, propensity_depth):
    """Mean and per-fold IPW policy value of the induced rule over the inner folds."""
    prop_cfg = {"propensity": {"max_depth": propensity_depth}}
    vals, treat = [], []
    for tr, va in folds:
        if name == "Dragonnet":
            import tensorflow as tf
            tf.keras.backend.clear_session()   # free the network of the previous fit
        g_model = make_propensity(prop_cfg)
        g_model.fit(X[tr], T[tr])
        g = np.clip(g_model.predict_proba(X[va])[:, 1], *evaluator.propensity_clip)
        model = build_model(name, params, propensity_model=make_propensity(prop_cfg))
        fit_model(model, name, params, X[tr], T[tr], Y[tr])
        pred = model.predict(X[va])
        pi = induced_policy(pred, evaluator)
        tau = tau_hat(pred)
        if (not np.isfinite(tau).all() or pi.mean() < 0.01 or pi.mean() > 0.99
                or np.std(tau) < 1e-9):
            return None, None, float(pi.mean())       # degenerate in some fold
        vals.append(policy_value(Y[va], T[va], g, pi))
        treat.append(float(pi.mean()))
    return float(np.mean(vals)), [float(v) for v in vals], float(np.mean(treat))


def run(study, propensity_depth, outcome_type, outcome_direction, digits):
    """
    Tune the requested models of one study (folder name under examples/).

    The best configuration has the highest inner-CV policy value when the
    outcome is beneficial and the lowest when it is adverse. `digits` is the
    number of decimals in the printed policy values.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(GRIDS), choices=list(GRIDS))
    args = ap.parse_args()

    def show(v):
        return "degenerate" if v is None else f"{v:.{digits}f}"

    cfg = load_config(f"examples/{study}/config.json")
    df = read_table(cfg["data"])
    X, T, Y, _ = prepare_data(df, cfg)
    Xtr, Ttr, Ytr = split_data(X.values, T, Y, cfg)["train"]
    evaluator = CausalEvaluator(outcome_type=outcome_type,
                                outcome_direction=outcome_direction)
    folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(Xtr, Ttr))
    os.makedirs(OUT, exist_ok=True)

    for name in args.models:
        slug = name.replace(" ", "_").replace("(", "").replace(")", "")
        current = MODEL_PARAMS[study][name]
        cur, _, _ = inner_cv_value(name, current, Xtr, Ttr, Ytr, folds, evaluator,
                                   propensity_depth)
        print(f"{name} current {current} -> {show(cur)}", flush=True)
        rows = []
        t0 = time.time()
        for k, params in enumerate(GRIDS[name]):
            mean, per_fold, treat = inner_cv_value(name, params, Xtr, Ttr, Ytr, folds,
                                                   evaluator, propensity_depth)
            rows.append({**{f"param_{p}": v for p, v in params.items()},
                         "inner_cv_policy_value": mean, "fold_values": per_fold,
                         "treat_rate": treat, "degenerate": mean is None})
            print(f"{name} [{k + 1}/{len(GRIDS[name])}] {params} -> {show(mean)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(
                os.path.join(OUT, f"{study}_{slug}.csv"), index=False)

        # A model may be degenerate in every configuration: S-LR always is,
        # since its estimated effect is the same for all units.
        ok = [(r["inner_cv_policy_value"], p)
              for r, p in zip(rows, GRIDS[name]) if not r["degenerate"]]
        value, best = (max(ok, key=lambda vp: evaluator.benefit_sign * vp[0])
                       if ok else (None, None))
        with open(os.path.join(OUT, f"{study}_best_{slug}.json"), "w") as f:
            json.dump({"model": name, "params": best,
                       "inner_cv_policy_value": value,
                       "current_params": current, "current_inner_cv_policy_value": cur,
                       "n_configurations": len(rows),
                       "n_degenerate": len(rows) - len(ok)}, f, indent=2)
        if ok:
            print(f"BEST {name}: {best} -> {show(value)}", flush=True)
        else:
            print(f"BEST {name}: none, every configuration is degenerate", flush=True)


if __name__ == "__main__":
    run("k401", PROPENSITY_DEPTH, outcome_type="continuous",
        outcome_direction="beneficial", digits=1)
