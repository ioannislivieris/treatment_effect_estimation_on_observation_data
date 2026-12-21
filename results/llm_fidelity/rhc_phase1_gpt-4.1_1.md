# Causal Inference Model Evaluation: Effect of Right Heart Catheterization on 30-Day Mortality in Critically Ill Patients

> **Outcome type: ADVERSE. Policy Value direction: LOWER is better.**  
> Split: evaluation.

---

## 1. Model Ranking

| Model                | Policy Value       | CI                                   | RMSE t=0      | RMSE t=1      | RMSE/SD                        | RATE                 | RATE CI                                   | Selected     |
|----------------------|-------------------|--------------------------------------|---------------|---------------|-------------------------------|----------------------|--------------------------------------------|--------------|
| S-LR                 | --                | --                                   | --            | --            | --                            | --                   | --                                         | Excluded (degenerate policy: policy_treat_rate=0.0) |
| S-kNN                | --                | --                                   | --            | --            | --                            | --                   | --                                         | Excluded (degenerate policy: policy_treat_rate=0.0008718395815170009; poor factual fit: rmse_ratio_t0=1.065674978506211, rmse_ratio_t1=1.020519135459761 above threshold=1.0) |
| Dragonnet            | --                | --                                   | --            | --            | --                            | --                   | --                                         | Excluded (poor factual fit: rmse_ratio_t0=1.116060369874642, rmse_ratio_t1=1.0957667246909646 above threshold=1.0) |
| T-LR                 | 0.32082593909946316 | [0.28493795047432796, 0.3634363802029622] | 0.44073923841094137 | 0.4661331522696938 | 0.9500525120063265 / 0.9652203639236043 | 0.014168456571410953 | [-0.03742959709108595, 0.06576651023390787] | ✔ (Selected) |
| C-XGBoost            | 0.3225067457705283 | [0.2813996490361332, 0.36796079359436573] | 0.433952990552935 | 0.4690557143065897 | 0.9354241529615502 / 0.9712721033871168 | -0.0047419782607774075 | [-0.0649761168221592, 0.05549216030060438] | Runner-up    |
| C-XGBoost (treg)     | 0.3284606829800217 | [0.288248161040608, 0.370971869338999] | 0.4326212379069754 | 0.45645660781898423 | 0.9325534420368167 / 0.9451831755992842 | -0.0033249879189728815 | [-0.05950436175080916, 0.0528543859128634] |              |
| R-Forest             | 0.32965148139241557 | [0.29234325666973243, 0.3690517449688074] | 0.43162321976654744 | 0.45277827574588936 | 0.9304021254334663 / 0.9375664656421896 | -6.402120859013483e-05 | [-0.04831955368360279, 0.048191511266422515] |              |
| Causal Forest        | 0.3365517924028244 | [0.29801104724581456, 0.37581903150496865] | 0.42962513391250723 | 0.4587129219210685 | 0.926095074190016 / 0.949855317686015 | -0.010855669236168842 | [-0.06084866248181896, 0.03913732400948128] |              |
| DR-Learner           | 0.34014802256964666 | [0.3016772900594052, 0.3791206678174586] | 0.42623949328259436 | 0.4594034660539966 | 0.9187970255824166 / 0.9512852251192124 | 0.003705360410712192 | [-0.04603670636153818, 0.05344742718296256] |              |
| S-GBM                | 0.3508245441496589 | [0.31189066465343007, 0.39068087677103] | 0.43501006263323966 | 0.4616805049456897 | 0.937702765569055 / 0.9560002819586723 | -0.04005936481860869 | [-0.09600281089623669, 0.015884081259019314] |              |

**Reasoning:**  
Models S-LR and S-kNN were excluded: S-LR triggered the degenerate_policy exclusion (degenerate_policy=true, policy_treat_rate=0.0); S-kNN was excluded for degenerate_policy (policy_treat_rate=0.0008718395815170009) and poor factual fit (rmse_ratio_t0=1.065674978506211, rmse_ratio_t1=1.020519135459761 above threshold=1.0). Dragonnet was excluded for poor factual fit (rmse_ratio_t0=1.116060369874642, rmse_ratio_t1=1.0957667246909646 above threshold=1.0).  

Among the eligible models, T-LR had the lowest policy value (0.32082593909946316; 95% CI [0.28493795047432796, 0.3634363802029622]) and is ranked first per the primary criterion, followed by C-XGBoost, C-XGBoost (treg), R-Forest, Causal Forest, DR-Learner, and S-GBM. The selection is indicative: per the pipeline_selection, the top-two policy-value confidence intervals (T-LR and C-XGBoost) overlap, so model selection is not resolved at the bootstrap confidence level. C-XGBoost is the runner-up.

## 2. Selected Model: T-LR

**Justification:**  
T-LR is selected based on the lowest estimated policy value of 0.32082593909946316 (95% CI [0.28493795047432796, 0.3634363802029622]) among the eligible candidate models, per the primary selection rule.

**Ranking quality (RATE):**  
For T-LR, the rate is 0.014168456571410953 with CI [-0.03742959709108595, 0.06576651023390787]; rate_significant is false. The highest rate is observed for T-LR. The pipeline states that rate_agrees_with_policy_value is true; thus, both selection criteria favour T-LR.

## 3. Post-Selection Diagnostics

**Balance:**  
The maximum weighted standardised mean difference (max_smd_weighted) is 0.24527032226975473, with balance_quality classified as "acceptable".

**Overlap / positivity:**  
There is no evidence of severe treatment imbalance (severe_imbalance=false; minority_arm_share=0.38099389712292936) and no positivity concern (positivity_flag=false; share_outside_overlap=0.0).

**DR cross-check:**  
The doubly robust policy value is 0.3214292074467439, with IPW/DR disagreement of 0.001279 standard deviation units. Propensity misspecification flag is false.

**E-value:**  
The E-value is reported as applicable. The point estimate is 1.346, the confidence interval limit is 1.0, interpretation is "fragile", and the conversion is "risk difference: RR = 1 + ATE/E[Y(0)]". No additional approximation was involved (relies_on_additional_approximation=false).

## 4. Epistemic Caveats

- RATE confidence interval for T-LR covers zero (rate_ci_lower=-0.03742959709108595, rate_ci_upper=0.06576651023390787): insufficient evidence that the treatment-effect score is informative for ranking.
- Selection is indicative: policy-value confidence intervals of the top two models overlap ("indicative (top-two policy-value CIs overlap)").
- E-value interpretation is "fragile" (evalue.interpretation="fragile"; evalue_ci_limit=1.0).
- Bootstrap scope: units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty.
- These estimates describe the evaluation split only; all policy quantities are estimated on a disjoint policy split.
- No missing diagnostic data block detected.

These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
