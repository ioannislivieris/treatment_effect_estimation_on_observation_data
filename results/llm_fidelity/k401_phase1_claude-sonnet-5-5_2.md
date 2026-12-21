# Causal Inference Model Evaluation: Effect of 401(k) Plan Eligibility on Household Net Financial Assets

> **Outcome type: BENEFICIAL. Policy Value direction: HIGHER is better.**
> Split: evaluation.

---

## 1. Model Ranking

| Model | Policy Value | CI | RMSE t=0 | RMSE t=1 | RMSE/SD (t=0 / t=1) | RATE | RATE CI | Selected |
|---|---|---|---|---|---|---|---|---|
| S-GBM | 22281.15 | [17305.43, 27815.59] | 44749.53 | 72841.65 | 1.0527 / 0.8429 | 14308.92 | [-519.99, 29137.84] | **Yes (indicative)** |
| R-Forest | 22178.88 | [17011.09, 28256.18] | 38842.70 | 68916.17 | 0.9138 / 0.7975 | 4002.57 | [-2288.45, 10293.59] | No (runner-up) |
| C-XGBoost (treg) | 21471.33 | [16864.01, 26673.10] | 41531.91 | 67050.18 | 0.9770 / 0.7759 | 16448.87 | [1704.67, 31193.06] | No |
| C-XGBoost | 21095.71 | [16440.13, 26024.20] | 44329.99 | 66565.15 | 1.0428 / 0.7703 | 16213.45 | [1533.75, 30893.14] | No |
| T-LR | 20383.77 | [15792.26, 25466.51] | 37907.05 | 73435.82 | 0.8918 / 0.8498 | 18635.42 | [619.56, 36651.28] | No |
| Causal Forest | 18445.40 | [14363.19, 22222.06] | 39987.30 | 78570.17 | 0.9407 / 0.9092 | 3165.02 | [-4854.20, 11184.25] | No |
| DR-Learner | 15498.43 | [11411.29, 19308.72] | 43694.79 | 68694.44 | 1.0279 / 0.7950 | -2645.89 | [-7587.13, 2295.34] | No |
| S-kNN | 12737.73 | [10000.64, 15890.40] | 41881.38 | 76252.29 | 0.9852 / 0.8824 | -2572.77 | [-8681.88, 3536.34] | No |
| S-LR | -- | -- | -- | -- | -- | -- | -- | Excluded: degenerate_policy = true (policy_treat_rate = 1.0) |
| Dragonnet | -- | -- | -- | -- | -- | -- | -- | Excluded: degenerate_policy = true (policy_treat_rate = 1.0) |

**Reasoning:** RULE 1 excluded S-LR and Dragonnet because both have degenerate_policy = true, with policy_treat_rate = 1.0 (a constant treat-everyone policy). RULE 2 excluded no model: poor_factual_fit = false for all candidates against factual_fit_threshold = 1.0. As supplied, S-GBM (rmse_ratio_t0 = 1.0527), C-XGBoost (rmse_ratio_t0 = 1.0428) and DR-Learner (rmse_ratio_t0 = 1.0279) carry poor_factual_fit = false; the pipeline verdict is reported as given and RMSE plays no role in the ranking. Among the eight eligible models, the pipeline ordering by policy_value (higher is better) is S-GBM (22281.15, CI [17305.43, 27815.59]), R-Forest (22178.88, CI [17011.09, 28256.18]), C-XGBoost (treg) (21471.33), C-XGBoost (21095.71), T-LR (20383.77), Causal Forest (18445.40), DR-Learner (15498.43) and S-kNN (12737.73). The selection_status is "indicative (top-two policy-value CIs overlap)": the intervals of S-GBM and its runner-up R-Forest overlap, so the ordering of these two is not resolved at the bootstrap confidence level in use.

## 2. Selected Model: S-GBM

**Justification:** S-GBM is the RULE 3 winner on policy_value alone, 22281.15 with bootstrap CI [17305.43, 27815.59]. Its interval overlaps that of the runner-up, R-Forest (22178.88, CI [17011.09, 28256.18]), so the selection is INDICATIVE and the ordering between S-GBM and R-Forest is not resolved at the bootstrap confidence level in use. The model-induced policy treats a share policy_treat_rate = 0.9622 of the evaluation units.

**Ranking quality (RATE):** For S-GBM, rate = 14308.92 (autoc), CI [-519.99, 29137.84], p-value 0.0586, rate_significant = false. The CI covers zero, which is insufficient evidence of ranking ability, not evidence that it is absent. rate_agrees_with_policy_value = false: the highest RATE belongs to T-LR (rate = 18635.42, CI [619.56, 36651.28], rate_significant = true), which is not the RULE 3 winner. The two criteria therefore favour different models. The policy value governs the selection, and the selected model's patient ranking is less reliable than its threshold decision; this is carried forward as a caveat.

## 3. Post-Selection Diagnostics

**Balance:** max_smd_weighted = 0.1927, balance_quality = "acceptable". No worst_balanced_covariates are listed, as the quality is not "poor".

**Overlap / positivity:** minority_arm_share = 0.3792, severe_imbalance = false (no severe imbalance warning). share_outside_overlap = 0.0005043, positivity_flag = false (no positivity concern flagged).

**DR cross-check:** dr_policy_value = 20380.84; ipw_dr_disagreement_sd_units = 0.029863; propensity_misspec_flag = false (no propensity misspecification warning).

**E-value:** applicable = true. evalue_point = 1.544, evalue_ci_limit = 1.303, interpretation = "fragile". Conversion: "standardised mean difference: RR = exp(0.91 d)". relies_on_additional_approximation = true, so the value is approximate.

## 4. Epistemic Caveats

- **RATE (i):** The S-GBM RATE CI [-519.99, 29137.84] covers zero (rate_significant = false), and the highest-RATE model (T-LR) differs from the policy-value winner (S-GBM). The selected model's patient ranking is less reliable than its threshold decision.
- **Severe imbalance (ii):** Not triggered (severe_imbalance = false, minority_arm_share = 0.3792).
- **Positivity / overlap (iii):** Not triggered (positivity_flag = false, share_outside_overlap = 0.0005043). No formal positivity test is performed.
- **E-value (iv):** interpretation = "fragile" (evalue_point = 1.544, evalue_ci_limit = 1.303), and the value is approximate (relies_on_additional_approximation = true). Unmeasured confounding of modest strength could therefore account for the result.
- **Propensity misspecification (v):** Not triggered (propensity_misspec_flag = false; ipw_dr_disagreement_sd_units = 0.029863).
- **Indicative selection (vi):** The top-two policy-value CIs overlap (S-GBM [17305.43, 27815.59] and R-Forest [17011.09, 28256.18]). The ordering is not resolved at the bootstrap confidence level in use.
- **Bootstrap scope (vii):** "units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty".
- **Dataset specificity (viii):** These estimates describe the evaluation split only; all policy quantities are estimated on a disjoint policy split.
- **Missing diagnostic data (ix):** No diagnostic block is absent or null for the selected model. The dr_policy_value block carries a point estimate in the schema used here; no DR interval is requested or reported.

These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
