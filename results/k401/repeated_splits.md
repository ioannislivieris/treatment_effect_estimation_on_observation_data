# Repeated splits: Effect of 401(k) Eligibility on Net Financial Assets

50 random 60/20/20 splits (seeds 1-50).

Selected model: R-Forest 15/50, S-GBM 13/50, Causal Forest 10/50, C-XGBoost (treg) 9/50, DR-Learner 2/50, C-XGBoost 1/50

Gate A = 1: 42/50; value flag V = 1: 36/50; A = 1 and V = 1: 33/50.

Failing gate criteria (count of splits): ate_ci_excludes_zero 8, policy_value_signs_agree 0, dr_discrepancy_within_threshold 0, balance_within_threshold 0, overlap_ok 1

Median [5th, 95th percentile] across splits:

- ATE: 8480 [4315, 1.167e+04] (significant in 42/50)
- Delta V: 4272 [1526, 7213] (significant in 36/50)
- Delta V (DR): 3189 [1665, 5408] (significant in 35/50; significant in the same direction as Delta V (IPW) in 33/50)
- delta: 0.01395 [0.002222, 0.04331]
- max weighted SMD: 0.1315 [0.08383, 0.2119]
- RATE: 2961 [-5067, 1.302e+04] (significant in 5/50)
