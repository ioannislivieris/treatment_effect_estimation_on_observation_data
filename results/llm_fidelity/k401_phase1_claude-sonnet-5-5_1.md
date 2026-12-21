# Causal Inference Model Evaluation: Effect of 401(k) Plan Eligibility on Household Net Financial Assets

> **Outcome type: BENEFICIAL. Policy Value direction: HIGHER is better.**
> Split: evaluation.

---

## 1. Model Ranking

| Model | Policy Value | CI | RMSE t=0 | RMSE t=1 | RMSE/SD (t=0 / t=1) | RATE | RATE CI | Selected |
|---|---|---|---|---|---|---|---|---|
| S-GBM | 22281.149 | [17305.434, 27815.589] | 44749.532 | 72841.650 | 1.0527 / 0.8429 | 14308.925 | [-519.994, 29137.844] | **Yes (M*, indicative)** |
| R-Forest | 22178.882 | [17011.090, 28256.177] | 38842.704 | 68916.170 | 0.9138 / 0.7975 | 4002.569 | [-2288.451, 10293.589] | No (runner-up) |
| C-XGBoost (treg) | 21471.332 | [16864.011, 26673.103] | 41531.906 | 67050.177 | 0.9770 / 0.7759 | 16448.866 | [1704.672, 31193.060] | No |
| C-XGBoost | 21095.715 | [16440.131, 26024.202] | 44329.988 | 66565.154 | 1.0428 / 0.7703 | 16213.445 | [1533.750, 30893.141] | No |
| T-LR | 20383.773 | [15792.264, 25466.508] | 37907.051 | 73435.815 | 0.8918 / 0.8498 | 18635.418 | [619.558, 36651.277] | No |
| Causal Forest | 18445.399 | [14363.186, 22222.055] | 39987.297 | 78570.166 | 0.9407 / 0.9092 | 3165.024 | [-4854.197, 11184.246] | No |
| DR-Learner | 15498.431 | [11411.287, 19308.720] | 43694.786 | 68694.440 | 1.0279 / 0.7950 | -2645.894 | [-7587.128, 2295.340] | No |
| S-kNN | 12737.729 | [10000.642, 15890.399] | 41881.381 | 76252.294 | 0.9852 / 0.8824 | -2572.769 | [-8681.879, 3536.341] | No |
| S-LR | -- | -- | -- | -- | -- | -- | -- | Excluded (RULE 1: degenerate_policy = true; policy_treat_rate = 1.0) |
| Dragonnet | -- | -- | -- | -- | -- | -- | -- | Excluded (RULE 1: degenerate_policy = true; policy_treat_rate = 1.0) |

**Reasoning:** RULE 1 excluded two models: S-LR and Dragonnet, both with degenerate_policy = true and policy_treat_rate = 1.0 (a constant treat-everyone policy). RULE 2 excluded no model: poor_factual_fit = false for all candidates against factual_fit_threshold = 1.0. RMSE serves only as an exclusion filter and does not rank. Among the eight eligible survivors, the supplied RULE 3 ordering by policy_value (higher is better) is S-GBM (22281.149; CI [17305.434, 27815.589]), R-Forest (22178.882; CI [17011.090, 28256.177]), C-XGBoost (treg) (21471.332), C-XGBoost (21095.715), T-LR (20383.773), Causal Forest (18445.399), DR-Learner (15498.431) and S-kNN (12737.729). The pipeline reports selection_status = "indicative (top-two policy-value CIs overlap)", so the selection of S-GBM is INDICATIVE. The runner-up is R-Forest, and the ordering of these two is not resolved at the bootstrap confidence level in use.

## 2. Selected Model: S-GBM

**Justification:** S-GBM is the RULE 3 winner among eligible models, with the highest policy_value, 22281.149 (CI [17305.434, 27815.589]), at a model-induced policy treating policy_treat_rate = 0.962 of the evaluation units under pi_M = 1{b_hat > 0}. The selection rests on policy value and its CI only. Because the CI overlaps that of the runner-up R-Forest (22178.882; CI [17011.090, 28256.177]), the selection is indicative.

**Ranking quality (RATE):** S-GBM has rate = 14308.925 (autoc weighting), CI [-519.994, 29137.844], rate_p_value = 0.0586, rate_significant = false. The CI covers zero, which is insufficient evidence of ranking ability, not evidence that it is absent. The pipeline reports rate_agrees_with_policy_value = false: the highest-RATE eligible model is T-LR (rate = 18635.418; CI [619.558, 36651.277]; rate_significant = true), not the RULE 3 winner. The two criteria therefore favour different models. The policy value governs the selection, so the selected model's patient ranking is less reliable than its threshold decision, and this is carried forward as a caveat.

## 3. Post-Selection Diagnostics

**Balance:** max_smd_weighted = 0.1927, balance_quality = "acceptable". No worst_balanced_covariates are listed because quality is not "poor".

**Overlap / positivity:** severe_imbalance = false (minority_arm_share = 0.3792). positivity_flag = false (share_outside_overlap = 0.000504). Neither a severe imbalance warning nor a positivity concern is raised.

**DR cross-check:** dr_policy_value = 20380.842, with ipw_dr_disagreement_sd_units = 0.029863. propensity_misspec_flag = false, so no propensity misspecification warning is issued.

**E-value:** applicable = true. evalue_point = 1.544 and evalue_ci_limit = 1.303, interpretation = "fragile". Conversion: standardised mean difference: RR = exp(0.91 d). relies_on_additional_approximation = true, so the value is approximate.

## 4. Epistemic Caveats

- **RATE CI covering zero and RATE/policy-value disagreement:** the S-GBM RATE CI is [-519.994, 29137.844] (rate_significant = false), and the highest-RATE model is T-LR, not S-GBM (rate_agrees_with_policy_value = false). The selected model's patient ranking is less reliable than its threshold decision.
- **Severe treatment imbalance:** not triggered (severe_imbalance = false; minority_arm_share = 0.3792).
- **Positivity / limited empirical overlap:** not triggered (positivity_flag = false; share_outside_overlap = 0.000504).
- **Fragile E-value:** interpretation = "fragile" (evalue_point = 1.544; evalue_ci_limit = 1.303), and the value is approximate (relies_on_additional_approximation = true). Moderate unmeasured confounding could therefore explain away the estimate. The residual threat of an unobserved taste for saving correlated with employer choice is not ruled out.
- **Propensity misspecification:** not triggered (propensity_misspec_flag = false).
- **Indicative selection:** the policy-value CIs of S-GBM and the runner-up R-Forest overlap (selection_status = "indicative (top-two policy-value CIs overlap)"). The ordering is not resolved at the bootstrap confidence level in use.
- **Bootstrap scope:** "units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty".
- **Dataset specificity:** these estimates describe the evaluation split only; all policy quantities are estimated on a disjoint policy split.
- **Missing diagnostic data:** none. No required block is absent or null for the selected model (evalue.reason = null because the E-value is applicable).

These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
