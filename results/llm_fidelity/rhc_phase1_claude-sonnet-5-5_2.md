# Causal Inference Model Evaluation: Effect of Right Heart Catheterization on 30-Day Mortality in Critically Ill Patients

> **Outcome type: ADVERSE. Policy Value direction: LOWER is better.**
> Split: evaluation.

---

## 1. Model Ranking

| Model | Policy Value | CI | RMSE t=0 | RMSE t=1 | RMSE/SD (t=0 / t=1) | RATE | RATE CI | Selected |
|---|---|---|---|---|---|---|---|---|
| T-LR | 0.3208 | [0.2849, 0.3634] | 0.4407 | 0.4661 | 0.9501 / 0.9652 | 0.0142 | [-0.0374, 0.0658] | Yes (indicative) |
| C-XGBoost | 0.3225 | [0.2814, 0.3680] | 0.4340 | 0.4691 | 0.9354 / 0.9713 | -0.0047 | [-0.0650, 0.0555] | Runner-up |
| C-XGBoost (treg) | 0.3285 | [0.2882, 0.3710] | 0.4326 | 0.4565 | 0.9326 / 0.9452 | -0.0033 | [-0.0595, 0.0529] | No |
| R-Forest | 0.3297 | [0.2923, 0.3691] | 0.4316 | 0.4528 | 0.9304 / 0.9376 | -0.0001 | [-0.0483, 0.0482] | No |
| Causal Forest | 0.3366 | [0.2980, 0.3758] | 0.4296 | 0.4587 | 0.9261 / 0.9499 | -0.0109 | [-0.0608, 0.0391] | No |
| DR-Learner | 0.3401 | [0.3017, 0.3791] | 0.4262 | 0.4594 | 0.9188 / 0.9513 | 0.0037 | [-0.0460, 0.0534] | No |
| S-GBM | 0.3508 | [0.3119, 0.3907] | 0.4350 | 0.4617 | 0.9377 / 0.9560 | -0.0401 | [-0.0960, 0.0159] | No |
| S-LR | -- | -- | -- | -- | -- | -- | -- | Excluded: degenerate policy (RULE 1), policy_treat_rate = 0.0 |
| S-kNN | -- | -- | -- | -- | -- | -- | -- | Excluded: degenerate policy (RULE 1), policy_treat_rate = 0.0008718395815170009; and poor factual fit (RULE 2), rmse_ratio_t0 = 1.0657 and rmse_ratio_t1 = 1.0205 against factual_fit_threshold = 1.0 |
| Dragonnet | -- | -- | -- | -- | -- | -- | -- | Excluded: poor factual fit (RULE 2), rmse_ratio_t0 = 1.1161 and rmse_ratio_t1 = 1.0958 against factual_fit_threshold = 1.0 |

**Reasoning:** RULE 1 excluded S-LR (degenerate_policy = true, policy_treat_rate = 0.0) and S-kNN (degenerate_policy = true, policy_treat_rate = 0.0008718395815170009). RULE 2 additionally excluded S-kNN (poor_factual_fit = true, rmse_ratio_t0 = 1.0657, rmse_ratio_t1 = 1.0205 against factual_fit_threshold = 1.0) and Dragonnet (poor_factual_fit = true, rmse_ratio_t0 = 1.1161, rmse_ratio_t1 = 1.0958 against factual_fit_threshold = 1.0). Among the seven eligible models, RULE 3 ranks exclusively by policy_value, lowest first: T-LR (0.3208, CI [0.2849, 0.3634]), C-XGBoost (0.3225, CI [0.2814, 0.3680]), C-XGBoost (treg) (0.3285, CI [0.2882, 0.3710]), R-Forest (0.3297, CI [0.2923, 0.3691]), Causal Forest (0.3366, CI [0.2980, 0.3758]), DR-Learner (0.3401, CI [0.3017, 0.3791]) and S-GBM (0.3508, CI [0.3119, 0.3907]). This is the supplied eligible_ranking. The pipeline reports selection_status = "indicative (top-two policy-value CIs overlap)": the CI of the selected model T-LR overlaps that of the runner-up C-XGBoost, so the selection is INDICATIVE and the ordering of these two is not resolved at the bootstrap confidence level in use.

## 2. Selected Model: T-LR

**Justification:** T-LR is the RULE 3 winner, with the lowest policy_value among eligible models, 0.3208 (CI [0.2849, 0.3634]); lower is better for this adverse outcome. The selection rests on policy value and its CI only. Because the CI overlaps that of the runner-up C-XGBoost (policy value 0.3225, CI [0.2814, 0.3680]), the selection is indicative rather than resolved. The model-induced policy treats a share policy_treat_rate = 0.2816041848299913 of the evaluation split.

**Ranking quality (RATE):** T-LR has rate = 0.0142 (AUTOC weighting) with CI [-0.0374, 0.0658] and rate_significant = false (rate_p_value = 0.5904376101111735). The CI covers zero, which is insufficient evidence of ranking ability, not evidence that it is absent. The pipeline reports rate_agrees_with_policy_value = true and highest_rate_model = T-LR, so the criteria favour the same model; this agreement does not turn the RATE into statistical evidence, as its CI covers zero. No eligible model has a RATE CI excluding zero.

## 3. Post-Selection Diagnostics

**Balance:** max_smd_weighted = 0.24527032226975473, balance_quality = "acceptable". No worst_balanced_covariates are reported because quality is not "poor".

**Overlap / positivity:** severe_imbalance = false (minority_arm_share = 0.38099389712292936). positivity_flag = false (share_outside_overlap = 0.0). No severe imbalance warning and no positivity concern are raised.

**DR cross-check:** dr_policy_value = 0.3214292074467439, with ipw_dr_disagreement_sd_units = 0.001279. propensity_misspec_flag = false, so no propensity misspecification warning is issued.

**E-value:** applicable = true. evalue_point = 1.346 and evalue_ci_limit = 1.0, interpretation = "fragile". Conversion: risk difference: RR = 1 + ATE/E[Y(0)]. relies_on_additional_approximation = false, so the value is not flagged as approximate.

## 4. Epistemic Caveats

- RATE: the T-LR RATE CI [-0.0374, 0.0658] covers zero (rate_significant = false); this is insufficient evidence of ranking ability. RATE and policy value favour the same model (T-LR), so no disagreement caveat arises, but the patient ranking is not statistically supported for any eligible model.
- Severe treatment imbalance: not triggered (severe_imbalance = false, minority_arm_share = 0.38099389712292936).
- Positivity / limited empirical overlap: not triggered (positivity_flag = false, share_outside_overlap = 0.0).
- E-value: fragile (evalue_point = 1.346, evalue_ci_limit = 1.0); the CI limit of 1.0 means the result gives no robustness to unmeasured confounding by this measure.
- Propensity misspecification: not flagged (propensity_misspec_flag = false).
- Indicative selection: the policy-value CIs of T-LR ([0.2849, 0.3634]) and runner-up C-XGBoost ([0.2814, 0.3680]) overlap; selection_status = "indicative (top-two policy-value CIs overlap)".
- Bootstrap scope: "units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty".
- Dataset specificity: these estimates describe the evaluation split only; all policy quantities are estimated on a disjoint policy split.
- Missing diagnostic data: none; all required blocks are present for the selected model.

These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
