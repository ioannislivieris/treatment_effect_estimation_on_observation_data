# Effect of 401(k) Eligibility on Net Financial Assets

Partitions: train: n = 5949 (treated 2203, control 3746), eval: n = 1983 (treated 752, control 1231), policy: n = 1983 (treated 727, control 1256).

Common propensity model: {'type': 'RandomForestClassifier', 'n_estimators': 100, 'max_depth': 6, 'class_weight': None, 'random_state': 42}; clipping [0.01, 0.99].

Propensity tuning (outcome-blind): depth 3: 0.235, depth 4: 0.166, depth 5: 0.115, depth 6: 0.079, depth 8: 0.030; chosen max_depth = 6.

## Phase 1: evaluation split

| Model | Eligible | PV (IPW) | 95% CI | SE | ESS | RMSE0/s0 | RMSE1/s1 | RATE | p | PV (DR) | DR 95% CI | DR SE | delta | E-value |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S-LR | no | 22489.3619 | [17166.8003, 28151.7248] | 2790.8827 | 574 | 0.901 | 0.860 | -702.9741 | 0.856 | 21538.4995 | [16674.6623, 26346.3784] | 2504.5536 | 0.015 | 1.552 |
| T-LR | yes | 20383.7731 | [15792.2639, 25466.5080] | 2520.8112 | 913 | 0.892 | 0.850 | +18635.4176 | 0.043 | 20573.7749 | [16129.4164, 25406.7376] | 2403.0322 | 0.003 | 1.539 |
| R-Forest | yes | 22178.8822 | [17011.0901, 28256.1767] | 2885.3403 | 587 | 0.914 | 0.798 | +4002.5692 | 0.212 | 20631.5415 | [15556.6090, 25967.8311] | 2634.5646 | 0.024 | 1.567 |
| S-kNN | yes | 12737.7286 | [10000.6420, 15890.3992] | 1474.5819 | 1081 | 0.985 | 0.882 | -2572.7688 | 0.409 | 12279.8057 | [9698.4961, 15354.4173] | 1470.9787 | 0.007 | 1.554 |
| S-GBM | yes | 22281.1494 | [17305.4341, 27815.5893] | 2750.9230 | 579 | 1.053 | 0.843 | +14308.9248 | 0.059 | 20380.8424 | [15579.6468, 25239.2661] | 2475.2172 | 0.030 | 1.544 |
| C-XGBoost | yes | 21095.7148 | [16440.1313, 26024.2016] | 2564.6086 | 671 | 1.043 | 0.770 | +16213.4453 | 0.030 | 18884.3201 | [14592.1847, 23450.2024] | 2392.1485 | 0.035 | 1.610 |
| C-XGBoost (treg) | yes | 21471.3316 | [16864.0111, 26673.1028] | 2609.6030 | 635 | 0.977 | 0.776 | +16448.8663 | 0.029 | 20150.2103 | [15912.4839, 24910.3857] | 2383.9069 | 0.021 | 1.563 |
| Causal Forest | yes | 18445.3986 | [14363.1858, 22222.0550] | 2047.8389 | 581 | 0.941 | 0.909 | +3165.0244 | 0.439 | 16035.8244 | [12003.1089, 19648.2721] | 1933.6202 | 0.038 | 1.507 |
| DR-Learner | yes | 15498.4313 | [11411.2870, 19308.7196] | 2004.1486 | 662 | 1.028 | 0.795 | -2645.8937 | 0.294 | 15015.8465 | [11030.1922, 18923.1432] | 2008.7877 | 0.008 | 1.565 |
| Dragonnet | no | 22489.3619 | [17166.8003, 28151.7248] | 2790.8827 | 574 | 0.959 | 0.930 | +19047.8940 | 0.049 | 21537.3609 | [16473.0931, 26638.4524] | 2581.8920 | 0.015 | 1.529 |

Max weighted SMD (common propensity, evaluation split): 0.193.

Native-propensity sensitivity, C-XGBoost (treg): PV = 45120.6897 [31002.6242, 65211.1516], SMDw max = 0.827, share outside [0.05, 0.95] = 0.545.
Native-propensity sensitivity, Dragonnet: PV = 29987.8178 [24064.9707, 36795.3923], SMDw max = 0.615, share outside [0.05, 0.95] = 1.000.

Reference rules (evaluation split): treat_all = 22489.3619 [17166.8003, 28151.7248]; treat_none = 12724.1419 [9984.4710, 15869.0540]; current_practice = 17296.5976 [14501.3241, 20386.7855]

Selected model M* = **S-GBM** (runner-up: R-Forest); status: indicative (top-two policy-value CIs overlap); RATE agrees with policy value: False.

Paired bootstrap differences PV(M*) - PV(model), evaluation split:

| Model | Difference | 95% CI | Significant |
|---|---|---|---|
| T-LR | +1897.3763 | [-966.4940, +4719.1637] | False |
| R-Forest | +102.2672 | [-2480.6081, +2562.7510] | False |
| S-kNN | +9543.4208 | [+4038.8650, +15427.2699] | True |
| C-XGBoost | +1185.4347 | [-1143.6266, +3554.2811] | False |
| C-XGBoost (treg) | +809.8178 | [-1405.0905, +3234.7953] | False |
| Causal Forest | +3835.7508 | [+241.3769, +8693.1599] | True |
| DR-Learner | +6782.7181 | [+2647.9263, +11652.6727] | True |

Selection under alternative rules: primary (IPW policy value): S-GBM; DR policy value: R-Forest; RATE (AUTOC) first: T-LR; RATE (Qini) first: T-LR; DR tau-risk (min): C-XGBoost (treg); IPW policy value, kappa = 0.95: S-GBM; IPW policy value, kappa = 1.05: S-GBM

## Phase 2: policy split (M* fixed)

| Quantity | Value |
|---|---|
| ATE (AIPW, Wald CI) | +8871.7602 [+3071.1084, +14672.4121] |
| ATE bootstrap CI (sensitivity) | [+2653.4963, +14437.5447] |
| Control-arm mean | 12061.6457 |
| RATE, CI, p | +1871.5362 [-6567.7085, +10310.7810], p = 0.664 |
| CATE high-benefit | +16166.0587 [+7195.6439, +25136.4735] (n = 536) |
| CATE low-benefit | +9230.7227 [-9213.2243, +27674.6696] (n = 507) |
| Treatment rate | 0.367 -> 0.959 (delta r = +0.592) |
| Delta V (IPW), CI | +5208.2653 [+1475.5244, +9452.5583], direction beneficial, significant True |
| Delta V (DR) | +4607.5921 |
| delta (|V_IPW - V_DR| / sd(Y)) | 0.009 |
| SMDw max | 0.136 |
| Share outside [0.05, 0.95] | 0.0005 |
| E-value (point / CI limit) | 1.507 / 1.253 |
| Gate A | 1  {'ate_ci_excludes_zero': True, 'policy_value_signs_agree': True, 'dr_discrepancy_within_threshold': True, 'balance_within_threshold': True, 'overlap_ok': True} |
| Value flag V | 1 |
| Gate A with bootstrap ATE CI (sensitivity) | 1 |
| Cross-fitted ATE (sensitivity) | +8645.2282 [+2943.7354, +14346.7210] |
| Cross-fitted Delta V (DR) | +5202.7067 [+2129.3730, +8276.0403], delta = 0.000 |
| Gate A with cross-fitted AIPW (sensitivity) | 1 |
| Entropy balancing: ATE | +8979.1777 [+2280.6935, +15677.6618] |
| Entropy balancing: Delta V (IPW) | +4265.0088 [+591.0223, +8559.9833], Delta V (DR) +5684.8815, delta = 0.021 |
| Entropy balancing: SMDw max / share outside [0.05, 0.95] | 0.024 / 0.0651 |
| Entropy balancing: gate A / value flag V | 0 / 1  {'ate_ci_excludes_zero': True, 'policy_value_signs_agree': True, 'dr_discrepancy_within_threshold': True, 'balance_within_threshold': True, 'overlap_ok': False} |
| PV(M*) - PV(treat_all) | -657.2859 [-3595.0024, +4045.7865] |
| PV(M*) - PV(treat_none) | +8873.8661 [+3191.4263, +14281.6658] |
| PV(M*) - PV(current_practice) | +5208.2653 [+1475.5244, +9452.5583] |
| TOC(u = 0.25) (RATE matching the subgroups) | +8542.0611 [-259.5757, +17343.6978] |
| BLP calibration beta_2 (1 = calibrated) | +1.009 [-1.576, +3.593], p = 0.444 |
| ESS of ATE weights (treated / control) | 551 of 727 / 1140 of 1256; max weight 12.0 / 4.2 |
| Policy concordance (ESS of concordant weights) | 733 concordant, 1250 discordant; ESS 554 |

Gate under alternative thresholds (one criterion varied at a time):

- ate_ci_level: 0.90 -> A = 1, 0.95 -> A = 1, 0.99 -> A = 1
- dr_discrepancy_threshold: 0.05 -> A = 1, 0.1 -> A = 1, 0.15 -> A = 1, 0.2 -> A = 1
- balance_threshold: 0.1 -> A = 0, 0.15 -> A = 1, 0.2 -> A = 1, 0.25 -> A = 1, 0.3 -> A = 1
- overlap_share_threshold: 0.005 -> A = 1, 0.01 -> A = 1, 0.05 -> A = 1, 0.1 -> A = 1

Weighted SMD over 9 covariate columns (policy split): median 0.056, 90th percentile 0.127, max 0.136; 2 above 0.10, 0 above 0.25 (full table: balance_policy_split.csv).
