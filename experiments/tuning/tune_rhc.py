"""
Hyperparameter tuning for Use case 2 (right heart catheterization and 30-day
mortality), as described in Appendix B. The protocol, the candidate models
and the grids are those of Use case 1 (see tune_k401.py): grid search with
inner 5-fold cross-validation restricted to the training partition D_tr, with
the inner-fold IPW (Hajek) policy value of the induced rule as the objective.

The outcome (death within 30 days) is binary and adverse, so the best
configuration is the one with the LOWEST inner-CV policy value.

Usage (from the repository root):
    python experiments/tuning/tune_rhc.py                       # all models
    python experiments/tuning/tune_rhc.py --models S-GBM "Causal Forest"
Results: experiments/tuning/results/rhc_<model>.csv (one row per
configuration) and rhc_best_<model>.json (best configuration and the
inner-CV value of the current MODEL_PARAMS for comparison).
"""
from tune_k401 import run

PROPENSITY_DEPTH = 8   # outcome-blind choice of the common g for Use case 2 (Section 5)


if __name__ == "__main__":
    run("rhc", PROPENSITY_DEPTH, outcome_type="binary",
        outcome_direction="adverse", digits=4)
