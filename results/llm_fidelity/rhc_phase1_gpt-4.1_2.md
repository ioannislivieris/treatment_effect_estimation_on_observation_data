# Causal Inference Model Evaluation: Effect of Right Heart Catheterization on 30-Day Mortality in Critically Ill Patients

> **Outcome type: ADVERSE. Policy Value direction: LOWER is better.**
> Split: evaluation.

---

## 1. Model Ranking

| Model                | Policy Value       | CI                              | RMSE t=0      | RMSE t=1     | RMSE/SD           | RATE                | RATE CI                                     | Selected/Excluded                    |
|----------------------|-------------------|---------------------------------|---------------|--------------|-------------------|---------------------|----------------------------------------------|--------------------------------------|
| T-LR                 | 0.32082593909946316 | [0.28493795047432796, 0.3634363802029622] | 0.44073923841094137 | 0.4661331522696938 | [0.9500525120063265, 0.9652203639236043] | 0.014168456571410953 | [-0.03742959709108595, 0.06576651023390787]     | SELECTED                             |
| C-XGBoost            | 0.3225067457705283  | [0.2813996490361332, 0.36796079359436573]  | 0.433952990552935  | 0.4690557143065897 | [0.9354241529615502, 0.9712721033871168]  | -0.0047419782607774075 | [-0.0649761168221592, 0.05549216030060438]     | Runner-up                            |
| C-XGBoost (treg)     | 0.3284606829800217  | [0.288248161040608, 0.370971869338999]    | 0.4326212379069754 | 0.45645660781898423 | [0.9325534420368167, 0.9451831755992842] | -0.0033249879189728815 | [-0.05950436175080916, 0.0528543859128634]    |                                      |
| R-Forest             | 0.32965148139241557 | [0.29234325666973243, 0.3690517449688074] | 0.43162321976654744| 0.45277827574588936| [0.9304021254334663, 0.9375664656421896] | -0.00006402120859013483 | [-0.04831955368360279, 0.048191511266422515]  |                                      |
| Causal Forest        | 0.3365517924028244  | [0.29801104724581456, 0.37581903150496865]| 0.42962513391250723| 0.4587129219210685 | [0.926095074190016, 0.949855317686015]   | -0.010855669236168842 | [-0.06084866248181896, 0.03913732400948128]   |                                      |
| DR-Learner           | 0.34014802256964666 | [0.3016772900594052, 0.3791206678174586]  | 0.42623949328259436| 0.4594034660539966 | [0.9187970255824166, 0.9512852251192124] | 0.003705360410712192 | [-0.04603670636153818, 0.05344742718296256]   |                                      |
| S-GBM                | 0.3508245441496589  | [0.31189066465343007, 0.39068087677103]   | 0.43501006263323966| 0.4616805049456897 | [0.937702765569055, 0.9560002819586723]  | -0.04005936481860869  | [-0.09600281089623669, 0.015884081259019314]  |                                      |
| S-LR                 | --                  | --                                  | --             | --            | --                 | --                  | --                                          | EXCLUDED: degenerate policy (policy_treat_rate = 0.0)      |
| S-kNN                | --                  | --                                  | --             | --            | --                 | --                  | --                                          | EXCLUDED: degenerate policy (policy_treat_rate = 0.0008718395815170009) and poor factual fit (rmse_ratio_t0 = 1.065674978506211 > threshold 1.0, rmse_ratio_t1 = 1.020519135459761 > threshold 1.0)      |
| Dragonnet            | --                  | --                                  | --             | --            | --                 | --                  | --                                          | EXCLUDED: poor factual fit (rmse_ratio_t0 = 1.116060369874642 > threshold 1.0, rmse_ratio_t1 = 1.0957667246909646 > threshold 1.0)     |

**Reasoning:**  
S-LR and S-kNN were excluded: S-LR due to a degenerate policy (policy_treat_rate = 0.0), and S-kNN due to both a degenerate policy (policy_treat_rate = 0.0008718395815170009) and poor factual fit (rmse_ratio_t0 = 1.065674978506211 and rmse_ratio_t1 = 1.020519135459761, both exceeding the threshold of 1.0). Dragonnet was excluded for poor factual fit (rmse_ratio_t0 = 1.116060369874642 and rmse_ratio_t1 = 1.0957667246909646, both exceeding the threshold of 1.0).  
Among eligible models, T-LR has the lowest policy value (0.32082593909946316, 95% CI [0.28493795047432796, 0.3634363802029622]), making it the RULE 3 (policy value) winner. The next best eligible model is C-XGBoost (0.3225067457705283, 95% CI [0.2813996490361332, 0.36796079359436573]). The confidence intervals of T-LR and C-XGBoost overlap; therefore, per pipeline_selection, the selection is INDICATIVE and C-XGBoost is declared the runner-up.

## 2. Selected Model: T-LR

**Justification:**  
T-LR is selected based solely on its policy value of 0.32082593909946316 with confidence interval [0.28493795047432796, 0.3634363802029622], which is the lowest among eligible models.

**Ranking quality (RATE):**  
The T-LR model has a rate of 0.014168456571410953 with confidence interval [-0.03742959709108595, 0.06576651023390787] and rate_significant = false, indicating that the RATE confidence interval covers zero and there is insufficient evidence of reliable ranking by predicted differential benefit in this evaluation split.  
The RATE criterion agrees with policy value for the selected model, and pipeline_selection.highest_rate_model = T-LR.

## 3. Post-Selection Diagnostics

**Balance:**  
Max weighted standardised mean difference (max_smd_weighted) is 0.24527032226975473, with balance_quality = "acceptable".

**Overlap / positivity:**  
No severe imbalance (severe_imbalance = false; minority_arm_share = 0.38099389712292936).  
No empirical positivity concern (positivity_flag = false; share_outside_overlap = 0.0).

**DR cross-check:**  
Doubly robust policy value: 0.3214292074467439.  
Disagreement between IPW and DR policy value: ipw_dr_disagreement_sd_units = 0.001279 standard deviation units.  
propensity_misspec_flag = false.

**E-value:**  
evalue.applicable = true.  
E-value (point): 1.346  
E-value (CI limit): 1.0  
Interpretation: "fragile"  
Conversion: risk difference: RR = 1 + ATE/E[Y(0)].  
relies_on_additional_approximation = false.

## 4. Epistemic Caveats

- RATE confidence interval for T-LR covers zero ([-0.03742959709108595, 0.06576651023390787]): insufficient evidence for reliable ranking of patients by differential benefit in this evaluation split.
- All E-value interpretations for T-LR and eligible models are "fragile" (E-value = 1.346, CI limit = 1.0).
- Selection is INDICATIVE: top-two policy-value CIs for T-LR and C-XGBoost overlap (selection_status = indicative (top-two policy-value CIs overlap)).
- Bootstrap scope: "units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty".
- These estimates describe the evaluation split only; all policy quantities are estimated on a disjoint policy split.
- No missing diagnostic data were identified.

These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
