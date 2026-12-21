# Causal Inference Model Evaluation: Effect of Right Heart Catheterization on 30-Day Mortality in Critically Ill Patients

> **Outcome type: ADVERSE. Policy Value direction: LOWER is better.**
> Split: evaluation.

---

## 1. Model Ranking

| Model                | Policy Value         | CI (bootstrap)                   | RMSE t=0   | RMSE t=1   | RMSE/SD t=0 / t=1             | RATE            | RATE CI (bootstrap)                | Selected  |
|----------------------|---------------------|----------------------------------|------------|------------|-------------------------------|-----------------|-------------------------------------|-----------|
| S-LR                 | 0.32822093900730087 | (0.2918045329252425, 0.3645121002044172) | 0.4382     | 0.4637     | 0.9445 / 0.9601               | -0.013344174640465487 | (-0.08740657427023998, 0.06071822498930901) | --        |
|                      |                     |                                  |            |            |                               |                 |                                     | (Excluded: degenerate_policy = true; policy_treat_rate = 0.0) |
| T-LR                 | 0.32082593909946316 | (0.28493795047432796, 0.3634363802029622) | 0.4407     | 0.4661     | 0.9501 / 0.9652               | 0.014168456571410953 | (-0.03742959709108595, 0.06576651023390787) | SELECTED  |
| R-Forest             | 0.32965148139241557 | (0.29234325666973243, 0.3690517449688074) | 0.4316     | 0.4528     | 0.9304 / 0.9376               | -0.00006402120859013483 | (-0.04831955368360279, 0.048191511266422515) |           |
| S-kNN                | 0.32880986421915104 | (0.29228016642963683, 0.3652687256007765) | 0.4944     | 0.4928     | 1.0657 / 1.0205               | -0.0036113357300906574 | (-0.08555306761467749, 0.07833039615449616) | --        |
|                      |                     |                                  |            |            |                               |                 |                                     | (Excluded: degenerate_policy = true, poor_factual_fit = true; policy_treat_rate = 0.0009, rmse_ratio_t0 = 1.0657, rmse_ratio_t1 = 1.0205 over threshold 1.0) |
| S-GBM                | 0.3508245441496589  | (0.31189066465343007, 0.39068087677103)   | 0.4350     | 0.4617     | 0.9377 / 0.9560               | -0.04005936481860869 | (-0.09600281089623669, 0.015884081259019314) |           |
| Dragonnet            | 0.34317484189160447 | (0.3064950444487626, 0.3846488636208888)  | 0.5178     | 0.5292     | 1.1161 / 1.0958               | 0.02084526530370088 | (-0.08078267347550375, 0.12247320408290552) | --        |
|                      |                     |                                  |            |            |                               |                 |                                     | (Excluded: poor_factual_fit = true; rmse_ratio_t0 = 1.1161, rmse_ratio_t1 = 1.0958 over threshold 1.0) |
| C-XGBoost (treg)     | 0.3284606829800217  | (0.288248161040608, 0.370971869338999)    | 0.4326     | 0.4565     | 0.9326 / 0.9452               | -0.0033249879189728815 | (-0.05950436175080916, 0.0528543859128634)  |           |
| C-XGBoost            | 0.3225067457705283  | (0.2813996490361332, 0.36796079359436573) | 0.4340     | 0.4691     | 0.9354 / 0.9713               | -0.0047419782607774075 | (-0.0649761168221592, 0.05549216030060438) | RUNNER-UP |
| Causal Forest        | 0.3365517924028244  | (0.29801104724581456, 0.37581903150496865) | 0.4296     | 0.4587     | 0.9261 / 0.9499               | -0.010855669236168842 | (-0.06084866248181896, 0.03913732400948128) |           |
| DR-Learner           | 0.34014802256964666 | (0.3016772900594052, 0.3791206678174586)  | 0.4262     | 0.4594     | 0.9188 / 0.9513               | 0.003705360410712192 | (-0.04603670636153818, 0.05344742718296256) |           |

**Reasoning:**  
The S-LR model was excluded due to degenerate_policy = true, with policy_treat_rate = 0.0. S-kNN was excluded for both degenerate_policy = true (policy_treat_rate = 0.0009) and poor factual fit (rmse_ratio_t0 = 1.0657, rmse_ratio_t1 = 1.0205 exceeding the threshold of 1.0). Dragonnet was excluded for poor factual fit (rmse_ratio_t0 = 1.1161, rmse_ratio_t1 = 1.0958 exceeding the threshold of 1.0). Among eligible models, ranking by policy_value (lower is better for an adverse outcome), T-LR is preferred (0.32082593909946316, CI: 0.28493795047432796 to 0.3634363802029622), followed closely by C-XGBoost (0.3225067457705283, CI: 0.2813996490361332 to 0.36796079359436573). The selection status is indicative, as the top-two policy value CIs overlap, making C-XGBoost the runner-up and the ranking not resolved at the current bootstrap confidence level.

## 2. Selected Model: T-LR

**Justification:**  
T-LR is selected based solely on the lowest policy_value (0.32082593909946316, 95% bootstrap CI: 0.28493795047432796 to 0.3634363802029622) among eligible models, consistent with the rule that lower policy value is better in this adverse outcome setting.

**Ranking quality (RATE):**  
The RATE for T-LR is 0.014168456571410953 (bootstrap CI: -0.03742959709108595 to 0.06576651023390787), with rate_significant = false, indicating insufficient evidence to conclude that the model provides informative patient-level treatment effect ranking. The pipeline states that rate_agrees_with_policy_value = true and that T-LR also achieves the highest RATE among eligible models.

## 3. Post-Selection Diagnostics

**Balance:**  
The maximum weighted standardised mean difference is 0.24527032226975473, with balance_quality = "acceptable".

**Overlap / positivity:**  
Minority arm share is 0.38099389712292936, with severe_imbalance = false. No patients fall outside of empirical overlap (share_outside_overlap = 0.0), and positivity_flag = false. There are no flagged concerns regarding empirical overlap or positivity.

**DR cross-check:**  
The doubly robust policy value is 0.3214292074467439, with an IPW/DR disagreement of 0.001279 SD units. Propensity_misspec_flag = false; no propensity model misspecification warning applies.

**E-value:**  
E-value is reported as applicable. The point estimate is 1.346, with CI limit 1.0, and interpretation "fragile". Conversion: "risk difference: RR = 1 + ATE/E[Y(0)]". The E-value does not rely on additional approximations.

## 4. Epistemic Caveats

- RATE CI for the selected model covers zero: (-0.03742959709108595, 0.06576651023390787), indicating insufficient evidence for individual-level ranking.
- The selection is indicative due to overlapping policy value CIs between the selected model and the runner-up.
- The E-value for the selected model is interpreted as "fragile".
- Bootstrap_scope: units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty.
- All findings refer to the evaluation split only; all policy quantities are estimated on a disjoint policy split.
- No missing diagnostic data detected.

These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
