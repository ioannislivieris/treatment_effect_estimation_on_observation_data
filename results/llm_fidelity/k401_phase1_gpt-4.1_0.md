# Causal Inference Model Evaluation: Effect of 401(k) Plan Eligibility on Household Net Financial Assets

> **Outcome type: BENEFICIAL. Policy Value direction: HIGHER is better.**
> Split: evaluation.

---

## 1. Model Ranking

| Model                | Policy Value     | CI                                | RMSE t=0      | RMSE t=1      | RMSE/SD                  | RATE           | RATE CI                              | Selected          |
|----------------------|-----------------|-----------------------------------|---------------|---------------|--------------------------|---------------|---------------------------------------|-------------------|
| S-GBM                | 22281.149       | [17305.434, 27815.589]            | 44749.532     | 72841.650     | 1.0527 / 0.8429          | 14308.925     | [-519.994, 29137.844]                | **Yes (M\*)**     |
| R-Forest             | 22178.882       | [17011.090, 28256.177]            | 38842.704     | 68916.170     | 0.9138 / 0.7975          | 4002.569      | [-2288.451, 10293.589]               |                   |
| C-XGBoost (treg)     | 21471.332       | [16864.011, 26673.103]            | 41531.906     | 67050.177     | 0.9770 / 0.7759          | 16448.866     | [1704.672, 31193.060]                |                   |
| C-XGBoost            | 21095.715       | [16440.131, 26024.202]            | 44329.988     | 66565.154     | 1.0428 / 0.7703          | 16213.445     | [1533.750, 30893.141]                |                   |
| T-LR                 | 20383.773       | [15792.264, 25466.508]            | 37907.051     | 73435.815     | 0.8918 / 0.8498          | 18635.418     | [619.558, 36651.277]                 |                   |
| Causal Forest        | 18445.399       | [14363.186, 22222.055]            | 39987.297     | 78570.166     | 0.9407 / 0.9092          | 3165.024      | [-4854.197, 11184.246]               |                   |
| DR-Learner           | 15498.431       | [11411.287, 19308.720]            | 43694.786     | 68694.440     | 1.0279 / 0.7949          | -2645.894     | [-7587.128, 2295.340]                |                   |
| S-kNN                | 12737.729       | [10000.642, 15890.399]            | 41881.381     | 76252.294     | 0.9852 / 0.8824          | -2572.769     | [-8681.879, 3536.341]                |                   |
| S-LR                 | --              | --                                | --            | --            | --                       | --            | --                                    | EXCLUDED†         |
| Dragonnet            | --              | --                                | --            | --            | --                       | --            | --                                    | EXCLUDED†         |

† EXCLUDED: Degenerate policy (policy_treat_rate = 1.0) per RULE 1.

**Reasoning:**  
Two models, S-LR and Dragonnet, were excluded due to a degenerate induced policy (policy_treat_rate = 1.0), in accordance with RULE 1. All remaining models satisfied factual fit requirements (all rmse_ratio_t0 and rmse_ratio_t1 below the factual_fit_threshold) and were eligible for ranking. Among eligible models, S-GBM achieved the highest policy value of 22281.149 [17305.434, 27815.589], closely followed by R-Forest (22178.882 [17011.090, 28256.177]). The selection is INDICATIVE, as the top-two policy-value confidence intervals overlap, with the runner-up being R-Forest.

## 2. Selected Model: S-GBM

**Justification:**  
S-GBM is selected as the model-induced policy, justified by its policy value of 22281.149 and confidence interval [17305.434, 27815.589], which ranked highest among eligible models.

**Ranking quality (RATE):**  
S-GBM yielded a RATE of 14308.925 with confidence interval [-519.994, 29137.844] (rate_significant: false). The highest RATE among eligible models was obtained by T-LR (18635.418 [619.558, 36651.277]); therefore, RATE and policy value favour different models. Policy_value governs the selection, and the selected model’s patient ranking is therefore less reliable than its threshold decision.

## 3. Post-Selection Diagnostics

**Balance:**  
Weighted maximum SMD is 0.1927; balance_quality is "acceptable".

**Overlap / positivity:**  
No severe treatment imbalance (minority_arm_share = 0.3792; severe_imbalance = false). No positivity concern (share_outside_overlap = 0.0005; positivity_flag = false).

**DR cross-check:**  
DR policy value: 20380.842. IPW-DR disagreement: 0.02986 SD units. No propensity misspecification warning (propensity_misspec_flag = false).

**E-value:**  
E-value is reported: evalue_point = 1.544, evalue_ci_limit = 1.303, interpretation = "fragile". Conversion: "standardised mean difference: RR = exp(0.91 d)". Value relies on additional approximation.

## 4. Epistemic Caveats

- RATE confidence interval for S-GBM covers zero: [-519.994, 29137.844]
- RATE and policy value favour different models (S-GBM vs T-LR)
- E-value for S-GBM is interpreted as "fragile" (evalue_point = 1.544, evalue_ci_limit = 1.303)
- Selection is indicative: top-two policy-value CIs overlap; runner-up is R-Forest
- Bootstrap_scope: units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty
- These estimates describe the evaluation split only; all policy quantities are estimated on a disjoint policy split

These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
