# Causal Inference Model Evaluation: Effect of 401(k) Plan Eligibility on Household Net Financial Assets

> **Outcome type: BENEFICIAL. Policy Value direction: HIGHER is better.**
> Split: evaluation.

---

## 1. Model Ranking

| Model                | Policy Value      | CI                              | RMSE t=0    | RMSE t=1    | RMSE/SD      | RATE            | RATE CI                                 | Selected | Exclusion Reason                   |
|----------------------|------------------|----------------------------------|-------------|-------------|--------------|-----------------|------------------------------------------|----------|-------------------------------------|
| S-GBM                | 22281.15         | [17305.43, 27815.59]            | 44749.53    | 72841.65    | 1.05 / 0.84  | 14308.92        | [-519.99, 29137.84]                      | Yes      | --                                  |
| R-Forest             | 22178.88         | [17011.09, 28256.18]            | 38842.70    | 68916.17    | 0.91 / 0.80  | 4002.57         | [-2288.45, 10293.59]                     | No       | --                                  |
| C-XGBoost (treg)     | 21471.33         | [16864.01, 26673.10]            | 41531.91    | 67050.18    | 0.98 / 0.78  | 16448.87        | [1704.67, 31193.06]                      | No       | --                                  |
| C-XGBoost            | 21095.71         | [16440.13, 26024.20]            | 44329.99    | 66565.15    | 1.04 / 0.77  | 16213.44        | [1533.75, 30893.14]                      | No       | --                                  |
| T-LR                 | 20383.77         | [15792.26, 25466.51]            | 37907.05    | 73435.82    | 0.89 / 0.85  | 18635.42        | [619.56, 36651.28]                       | No       | --                                  |
| Causal Forest        | 18445.40         | [14363.19, 22222.06]            | 39987.30    | 78570.17    | 0.94 / 0.91  | 3165.02         | [-4854.20, 11184.25]                     | No       | --                                  |
| DR-Learner           | 15498.43         | [11411.29, 19308.72]            | 43694.79    | 68694.44    | 1.03 / 0.79  | -2645.89        | [-7587.13, 2295.34]                      | No       | --                                  |
| S-kNN                | 12737.73         | [10000.64, 15890.40]            | 41881.38    | 76252.29    | 0.99 / 0.88  | -2572.77        | [-8681.88, 3536.34]                      | No       | --                                  |
| S-LR                 | --               | --                               | 38280.37    | 74333.45    | 0.90 / 0.86  | --              | --                                       | No       | Excluded: degenerate_policy=true (policy_treat_rate=1.0) |
| Dragonnet            | --               | --                               | 40784.68    | 80386.73    | 0.96 / 0.93  | --              | --                                       | No       | Excluded: degenerate_policy=true (policy_treat_rate=1.0) |

**Reasoning:**  
S-LR and Dragonnet were excluded by RULE 1 due to degenerate_policy = true (policy_treat_rate = 1.0 for both), indicating a constant policy. All other models passed the exclusion filters including RMSE-based factual fit. Among eligible models, the RULE 3 primary criterion ranked S-GBM highest based on policy_value = 22281.15 (CI: [17305.43, 27815.59]). The next-best eligible model was R-Forest (policy_value = 22178.88, CI: [17011.09, 28256.18]). The selection status is "indicative" because the policy_value confidence intervals for S-GBM and R-Forest overlap, so the ordering between them is not resolved at the bootstrap confidence level.

## 2. Selected Model: S-GBM

**Justification:**  
S-GBM is selected as the RULE 3 winner because it has the highest policy_value among eligible models (22281.15, CI: [17305.43, 27815.59]). The ranking is based solely on this metric and its confidence interval, in accordance with pipeline rules.

**Ranking quality (RATE):**  
S-GBM has a rate of 14308.92, with confidence interval [-519.99, 29137.84] and rate_significant = false. The highest rate is observed for T-LR (rate = 18635.42, CI: [619.56, 36651.28], rate_significant = true), which differs from the RULE 3 winner. Thus, the RATE and policy_value criteria favour different models. In this situation, the policy_value governs the model selection as per the rules; the selected model’s patient ranking is therefore less reliable than its threshold decision.

## 3. Post-Selection Diagnostics

**Balance:**  
Maximum weighted standardised mean difference for S-GBM is 0.1927, with balance_quality = acceptable.

**Overlap / positivity:**  
S-GBM does not exhibit severe treatment imbalance (minority_arm_share = 0.3792; severe_imbalance = false) and the positivity_flag is false (share_outside_overlap = 0.0005). There are no formal concerns linked to overlap in covariate distributions.

**DR cross-check:**  
Doubly robust policy value is 20380.84. The IPW-DR disagreement is 0.0299 standard deviation units. Propensity misspecification flag is false, so there is no warning on propensity model sensitivity.

**E-value:**  
E-value is applicable. Point estimate is 1.544, confidence interval limit is 1.303, and interpretation is "fragile". Conversion is "standardised mean difference: RR = exp(0.91 d)". The value "relies_on_additional_approximation" = true; thus the E-value is approximate.

## 4. Epistemic Caveats

- RATE confidence interval for the selected model covers zero (RATE CI: [-519.99, 29137.84]); this constitutes insufficient evidence of benefit ranking ability under the current assumptions.
- The highest rate is observed in a different model (T-LR, not selected), so the second and primary criteria favour different models.
- E-value is interpreted as "fragile" (evalue_point = 1.544, evalue_ci_limit = 1.303).
- The policy_value confidence intervals for the top two models overlap, so selection is INDICATIVE (selection_status = "indicative (top-two policy-value CIs overlap)"). The runner-up is R-Forest.
- Bootstrap scope: "units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty".
- These estimates describe the evaluation split only; all policy quantities are estimated on a disjoint policy split.
- No diagnostic blocks were missing in this evaluation.

These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
