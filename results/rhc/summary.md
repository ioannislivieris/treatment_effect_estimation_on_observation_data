# Effect of Right Heart Catheterization on 30-Day Mortality in Critically Ill Patients

Partitions: train: n = 3441 (treated 1320, control 2121), eval: n = 1147 (treated 437, control 710), policy: n = 1147 (treated 427, control 720).

Common propensity model: {'type': 'RandomForestClassifier', 'n_estimators': 100, 'max_depth': 8, 'class_weight': None, 'random_state': 42}; clipping [0.01, 0.99].

Propensity tuning (outcome-blind): depth 3: 0.336, depth 4: 0.328, depth 5: 0.305, depth 6: 0.279, depth 8: 0.248; chosen max_depth = 8.

## Phase 1: evaluation split

| Model | Eligible | PV (IPW) | 95% CI | SE | ESS | RMSE0/s0 | RMSE1/s1 | RATE | p | PV (DR) | DR 95% CI | DR SE | delta | E-value |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S-LR | no | 0.3282 | [0.2918, 0.3645] | 0.0187 | 670 | 0.944 | 0.960 | -0.0133 | 0.724 | 0.3259 | [0.2919, 0.3585] | 0.0173 | 0.005 | 1.375 |
| T-LR | yes | 0.3208 | [0.2849, 0.3634] | 0.0200 | 557 | 0.950 | 0.965 | +0.0142 | 0.590 | 0.3214 | [0.2863, 0.3608] | 0.0188 | 0.001 | 1.346 |
| R-Forest | yes | 0.3297 | [0.2923, 0.3691] | 0.0189 | 656 | 0.930 | 0.938 | -0.0001 | 0.998 | 0.3331 | [0.2981, 0.3683] | 0.0175 | 0.007 | 1.116 |
| S-kNN | no | 0.3288 | [0.2923, 0.3653] | 0.0188 | 669 | 1.066 | 1.021 | -0.0036 | 0.931 | 0.3380 | [0.3029, 0.3739] | 0.0181 | 0.019 | 1.217 |
| S-GBM | yes | 0.3508 | [0.3119, 0.3907] | 0.0206 | 534 | 0.938 | 0.956 | -0.0401 | 0.160 | 0.3533 | [0.3180, 0.3907] | 0.0180 | 0.005 | 1.215 |
| Dragonnet | no | 0.3432 | [0.3065, 0.3846] | 0.0199 | 559 | 1.116 | 1.096 | +0.0208 | 0.688 | 0.3327 | [0.2937, 0.3747] | 0.0205 | 0.022 | 1.387 |
| C-XGBoost (treg) | yes | 0.3285 | [0.2882, 0.3710] | 0.0209 | 525 | 0.933 | 0.945 | -0.0033 | 0.908 | 0.3259 | [0.2922, 0.3648] | 0.0184 | 0.006 | 1.234 |
| C-XGBoost | yes | 0.3225 | [0.2814, 0.3680] | 0.0219 | 531 | 0.935 | 0.971 | -0.0047 | 0.877 | 0.3224 | [0.2866, 0.3633] | 0.0194 | 0.000 | 1.341 |
| Causal Forest | yes | 0.3366 | [0.2980, 0.3758] | 0.0196 | 585 | 0.926 | 0.950 | -0.0109 | 0.670 | 0.3361 | [0.2999, 0.3731] | 0.0182 | 0.001 | 1.178 |
| DR-Learner | yes | 0.3401 | [0.3017, 0.3791] | 0.0197 | 569 | 0.919 | 0.951 | +0.0037 | 0.884 | 0.3431 | [0.3076, 0.3792] | 0.0179 | 0.006 | 1.116 |

Max weighted SMD (common propensity, evaluation split): 0.245.

Native-propensity sensitivity, Dragonnet: PV = 0.3255 [0.2379, 0.4261], SMDw max = 0.436, share outside [0.05, 0.95] = 0.170.
Native-propensity sensitivity, C-XGBoost (treg): PV = 0.3338 [0.2923, 0.3783], SMDw max = 0.242, share outside [0.05, 0.95] = 0.001.

Reference rules (evaluation split): treat_all = 0.3479 [0.3062, 0.3988]; treat_none = 0.3282 [0.2918, 0.3645]; current_practice = 0.3339 [0.3078, 0.3618]

Selected model M* = **T-LR** (runner-up: C-XGBoost); status: indicative (top-two policy-value CIs overlap); RATE agrees with policy value: True.

Paired bootstrap differences PV(M*) - PV(model), evaluation split:

| Model | Difference | 95% CI | Significant |
|---|---|---|---|
| R-Forest | -0.0088 | [-0.0377, +0.0222] | False |
| S-GBM | -0.0300 | [-0.0627, +0.0016] | False |
| C-XGBoost (treg) | -0.0076 | [-0.0354, +0.0196] | False |
| C-XGBoost | -0.0017 | [-0.0341, +0.0287] | False |
| Causal Forest | -0.0157 | [-0.0441, +0.0153] | False |
| DR-Learner | -0.0193 | [-0.0447, +0.0069] | False |

Selection under alternative rules: primary (IPW policy value): T-LR; DR policy value: T-LR; RATE (AUTOC) first: T-LR; RATE (Qini) first: C-XGBoost; DR tau-risk (min): R-Forest; IPW policy value, kappa = 0.95: C-XGBoost; IPW policy value, kappa = 1.05: T-LR

## Phase 2: policy split (M* fixed)

| Quantity | Value |
|---|---|
| ATE (AIPW, Wald CI) | +0.0585 [+0.0071, +0.1100] |
| ATE bootstrap CI (sensitivity) | [+0.0098, +0.1104] |
| Control-arm mean | 0.3069 |
| RATE, CI, p | +0.0161 [-0.0370, +0.0693], p = 0.551 |
| CATE high-benefit | -0.0006 [-0.1089, +0.1076] (n = 290) |
| CATE low-benefit | +0.1070 [-0.0020, +0.2161] (n = 262) |
| Treatment rate | 0.372 -> 0.283 (delta r = -0.089) |
| Delta V (IPW), CI | -0.0055 [-0.0356, +0.0253], direction beneficial, significant False |
| Delta V (DR) | -0.0113 |
| delta (|V_IPW - V_DR| / sd(Y)) | 0.012 |
| SMDw max | 0.365 |
| Share outside [0.05, 0.95] | 0.0000 |
| E-value (point / CI limit) | 1.667 / 1.177 |
| Gate A | 0  {'ate_ci_excludes_zero': True, 'policy_value_signs_agree': True, 'dr_discrepancy_within_threshold': True, 'balance_within_threshold': False, 'overlap_ok': True} |
| Value flag V | 0 |
| Gate A with bootstrap ATE CI (sensitivity) | 0 |
| Cross-fitted ATE (sensitivity) | +0.0568 [+0.0036, +0.1099] |
| Cross-fitted Delta V (DR) | -0.0112 [-0.0399, +0.0174], delta = 0.012 |
| Gate A with cross-fitted AIPW (sensitivity) | 0 |
| Entropy balancing: ATE | +0.0190 [-0.0562, +0.0943] |
| Entropy balancing: Delta V (IPW) | +0.0033 [-0.0369, +0.0440], Delta V (DR) -0.0015, delta = 0.010 |
| Entropy balancing: SMDw max / share outside [0.05, 0.95] | 0.061 / 0.2276 |
| Entropy balancing: gate A / value flag V | 0 / 0  {'ate_ci_excludes_zero': False, 'policy_value_signs_agree': False, 'dr_discrepancy_within_threshold': True, 'balance_within_threshold': True, 'overlap_ok': False} |
| PV(M*) - PV(treat_all) | -0.0379 [-0.0916, +0.0133] |
| PV(M*) - PV(treat_none) | +0.0124 [-0.0147, +0.0436] |
| PV(M*) - PV(current_practice) | -0.0055 [-0.0356, +0.0253] |
| TOC(u = 0.25) (RATE matching the subgroups) | +0.0716 [-0.0243, +0.1675] |
| BLP calibration beta_2 (1 = calibrated) | +0.309 [-0.226, +0.844], p = 0.257 |
| ESS of ATE weights (treated / control) | 361 of 427 / 669 of 720; max weight 9.8 / 4.3 |
| Policy concordance (ESS of concordant weights) | 625 concordant, 522 discordant; ESS 520 |

Gate under alternative thresholds (one criterion varied at a time):

- ate_ci_level: 0.90 -> A = 0, 0.95 -> A = 0, 0.99 -> A = 0
- dr_discrepancy_threshold: 0.05 -> A = 0, 0.1 -> A = 0, 0.15 -> A = 0, 0.2 -> A = 0
- balance_threshold: 0.1 -> A = 0, 0.15 -> A = 0, 0.2 -> A = 0, 0.25 -> A = 0, 0.3 -> A = 0
- overlap_share_threshold: 0.005 -> A = 0, 0.01 -> A = 0, 0.05 -> A = 0, 0.1 -> A = 0

Weighted SMD over 56 covariate columns (policy split): median 0.078, 90th percentile 0.204, max 0.365; 22 above 0.10, 2 above 0.25 (full table: balance_policy_split.csv).
