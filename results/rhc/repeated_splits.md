# Repeated splits: Effect of Right Heart Catheterization on 30-Day Mortality in Critically Ill Patients

50 random 60/20/20 splits (seeds 1-50).

Selected model: S-GBM 11/50, Causal Forest 10/50, T-LR 10/50, R-Forest 8/50, C-XGBoost (treg) 7/50, C-XGBoost 3/50, DR-Learner 1/50

Gate A = 1: 1/50; value flag V = 1: 2/50; A = 1 and V = 1: 0/50.

Failing gate criteria (count of splits): ate_ci_excludes_zero 35, policy_value_signs_agree 4, dr_discrepancy_within_threshold 0, balance_within_threshold 46, overlap_ok 0

Median [5th, 95th percentile] across splits:

- ATE: 0.04127 [0.005401, 0.07637] (significant in 15/50)
- Delta V: -0.008123 [-0.02872, 0.01754] (significant in 2/50)
- Delta V (DR): -0.009168 [-0.02735, 0.01481] (significant in 4/50; significant in the same direction as Delta V (IPW) in 2/50)
- delta: 0.007977 [0.0008741, 0.02568]
- max weighted SMD: 0.2928 [0.246, 0.3604]
- RATE: 0.001709 [-0.03953, 0.05088] (significant in 3/50)
