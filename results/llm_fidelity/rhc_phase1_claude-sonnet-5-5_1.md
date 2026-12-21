# Causal Inference Model Evaluation: Effect of Right Heart Catheterization on 30-Day Mortality in Critically Ill Patients

> **Outcome type: ADVERSE. Policy Value direction: LOWER is better.**
> Split: evaluation.

---

## 1. Model Ranking

| Model | Policy Value | CI | RMSE t=0 | RMSE t=1 | RMSE/SD (t=0 / t=1) | RATE | RATE CI | Selected |
|---|---|---|---|---|---|---|---|---|
| T-LR | 0.32082593909946316 | [0.28493795047432796, 0.3634363802029622] | 0.44073923841094137 | 0.4661331522696938 | 0.9500525120063265 / 0.9652203639236043 | 0.014168456571410953 | [-0.03742959709108595, 0.06576651023390787] | Yes (indicative) |
| C-XGBoost | 0.3225067457705283 | [0.2813996490361332, 0.36796079359436573] | 0.433952990552935 | 0.4690557143065897 | 0.9354241529615502 / 0.9712721033871168 | -0.0047419782607774075 | [-0.0649761168221592, 0.05549216030060438] | No (runner-up) |
| C-XGBoost (treg) | 0.3284606829800217 | [0.288248161040608, 0.370971869338999] | 0.4326212379069754 | 0.45645660781898423 | 0.9325534420368167 / 0.9451831755992842 | -0.0033249879189728815 | [-0.05950436175080916, 0.0528543859128634] | No |
| R-Forest | 0.32965148139241557 | [0.29234325666973243, 0.3690517449688074] | 0.43162321976654744 | 0.45277827574588936 | 0.9304021254334663 / 0.9375664656421896 | -6.402120859013483e-05 | [-0.04831955368360279, 0.048191511266422515] | No |
| Causal Forest | 0.3365517924028244 | [0.29801104724581456, 0.37581903150496865] | 0.42962513391250723 | 0.4587129219210685 | 0.926095074190016 / 0.949855317686015 | -0.010855669236168842 | [-0.06084866248181896, 0.03913732400948128] | No |
| DR-Learner | 0.34014802256964666 | [0.3016772900594052, 0.3791206678174586] | 0.42623949328259436 | 0.4594034660539966 | 0.9187970255824166 / 0.9512852251192124 | 0.003705360410712192 | [-0.04603670636153818, 0.05344742718296256] | No |
| S-GBM | 0.3508245441496589 | [0.31189066465343007, 0.39068087677103] | 0.43501006263323966 | 0.4616805049456897 | 0.937702765569055 / 0.9560002819586723 | -0.04005936481860869 | [-0.09600281089623669, 0.015884081259019314] | No |
| S-LR | -- | -- | -- | -- | -- | -- | -- | Excluded (RULE 1: degenerate_policy = true; policy_treat_rate = 0.0) |
| S-kNN | -- | -- | -- | -- | -- | -- | -- | Excluded (RULE 1: degenerate_policy = true; policy_treat_rate = 0.0008718395815170009. RULE 2: poor_factual_fit = true; rmse_ratio_t0 = 1.065674978506211 and rmse_ratio_t1 = 1.020519135459761 against factual_fit_threshold = 1.0) |
| Dragonnet | -- | -- | -- | -- | -- | -- | -- | Excluded (RULE 2: poor_factual_fit = true; rmse_ratio_t0 = 1.116060369874642 and rmse_ratio_t1 = 1.0957667246909646 against factual_fit_threshold = 1.0) |

**Reasoning:** (a) Three models are excluded. S-LR is excluded under RULE 1 (degenerate_policy = true, policy_treat_rate = 0.0). S-kNN is excluded under RULE 1 (degenerate_policy = true, policy_treat_rate = 0.0008718395815170009) and also under RULE 2 (rmse_ratio_t0 = 1.065674978506211 and rmse_ratio_t1 = 1.020519135459761, against factual_fit_threshold = 1.0). Dragonnet is excluded under RULE 2 (rmse_ratio_t0 = 1.116060369874642 and rmse_ratio_t1 = 1.0957667246909646, against factual_fit_threshold = 1.0). (b) Among the seven eligible models, the RULE 3 ordering by policy_value, lowest first, is the supplied eligible_ranking: T-LR (0.32082593909946316; CI 0.28493795047432796 to 0.3634363802029622), C-XGBoost (0.3225067457705283; CI 0.2813996490361332 to 0.36796079359436573), C-XGBoost (treg) (0.3284606829800217; CI 0.288248161040608 to 0.370971869338999), R-Forest (0.32965148139241557; CI 0.29234325666973243 to 0.3690517449688074), Causal Forest (0.3365517924028244; CI 0.29801104724581456 to 0.37581903150496865), DR-Learner (0.34014802256964666; CI 0.3016772900594052 to 0.3791206678174586) and S-GBM (0.3508245441496589; CI 0.31189066465343007 to 0.39068087677103). (c) The pipeline reports selection_status as "indicative (top-two policy-value CIs overlap)". The selection of T-LR is therefore INDICATIVE, with C-XGBoost as the runner-up; the ordering of the two is not resolved at the bootstrap confidence level in use.

## 2. Selected Model: T-LR

**Justification:** T-LR is the RULE 3 winner, with the lowest policy_value among eligible models (0.32082593909946316; CI 0.28493795047432796 to 0.3634363802029622), lower being better for this adverse outcome. The selection rests on policy value and its CI only. The policy_value CI of the runner-up, C-XGBoost (0.2813996490361332 to 0.36796079359436573), overlaps that of T-LR, so the selection is indicative and the ordering of the two is not resolved at the bootstrap confidence level in use. The model-induced policy treats a share policy_treat_rate = 0.2816041848299913 of patients.

**Ranking quality (RATE):** T-LR has rate = 0.014168456571410953 (weight: autoc) with CI [-0.03742959709108595, 0.06576651023390787]; rate_significant = false (rate_p_value = 0.5904376101111735). The CI covers zero, which is insufficient evidence of ranking ability, not evidence that it is absent. The pipeline reports rate_agrees_with_policy_value = true and highest_rate_model = T-LR, so both criteria favour the same model. This agreement does not make the RATE evidence statistically supported, since its CI covers zero.

## 3. Post-Selection Diagnostics

**Balance:** max_smd_weighted = 0.24527032226975473; balance_quality = "acceptable". No covariates are listed as worst balanced, because the quality is not "poor".

**Overlap / positivity:** minority_arm_share = 0.38099389712292936; severe_imbalance = false, so no severe imbalance warning is raised. share_outside_overlap = 0.0; positivity_flag = false, so no positivity concern is raised.

**DR cross-check:** dr_policy_value = 0.3214292074467439; ipw_dr_disagreement_sd_units = 0.001279; propensity_misspec_flag = false, so no propensity misspecification warning is raised.

**E-value:** evalue.applicable = true. evalue_point = 1.346; evalue_ci_limit = 1.0; interpretation = "fragile". Conversion: "risk difference: RR = 1 + ATE/E[Y(0)]". relies_on_additional_approximation = false, so the value is not flagged as approximate beyond this conversion.

## 4. Epistemic Caveats

- RATE CI covering zero: the RATE CI of T-LR is [-0.03742959709108595, 0.06576651023390787] with rate_significant = false, so there is insufficient evidence of ranking ability. RATE and policy value favour the same model (highest_rate_model = T-LR), so the models do not conflict on this point.
- Severe treatment imbalance: not triggered (severe_imbalance = false; minority_arm_share = 0.38099389712292936).
- Positivity concern / limited empirical overlap: not triggered (positivity_flag = false; share_outside_overlap = 0.0).
- Fragile E-value: evalue_point = 1.346 and evalue_ci_limit = 1.0, interpretation "fragile". Robustness to unmeasured confounding is therefore weak. Conversion: "risk difference: RR = 1 + ATE/E[Y(0)]".
- Propensity misspecification: not triggered (propensity_misspec_flag = false; ipw_dr_disagreement_sd_units = 0.001279).
- Indicative selection: the top-two policy-value CIs overlap (T-LR 0.28493795047432796 to 0.3634363802029622; C-XGBoost 0.2813996490361332 to 0.36796079359436573). The runner-up is C-XGBoost, and the ordering is not resolved at the bootstrap confidence level in use.
- Bootstrap scope: "units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty".
- Dataset specificity: these estimates describe the evaluation split only; all policy quantities are estimated on a disjoint policy split.
- Missing diagnostic data: none for T-LR. All blocks (balance, dr_policy_value, evalue, overlap fields) are present and non-null. The DR interval for the selected model is not part of this phase's schema and is not reported.

These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
