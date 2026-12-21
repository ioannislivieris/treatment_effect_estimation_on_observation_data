> Outcome type: ADVERSE. Policy Value direction: LOWER is better.

(The outcome is binary, 30-day mortality. benefit_sign = -1.0, so b_hat > 0 means predicted to benefit from treatment; the model-induced policy is 1{b_hat > 0}.)

Effective gate = alpha AND actionability_gate = 1 AND 0 = 0. Per RULE A, Sections 1-3 are suppressed and Section 4 is produced.

## 4. Redirect

**Which gate input failed.** alpha = 1, so the caller's structural judgement is that RHC is a modifiable clinical decision. That input did not fail. The computed gate failed: actionability_gate = 0.

**Failing entry of actionability_gate_components.**
- balance_within_threshold = false. balance.max_smd_weighted = 0.36534100356979465 (balance_quality "poor"; worst covariate cat1=COPD).

The other entries passed: ate_ci_excludes_zero = true, policy_value_signs_agree = true, dr_discrepancy_within_threshold = true and overlap_ok = true.

**Gate rule, verbatim.** "alpha = 1 requires ALL of: the ATE confidence interval excluding zero; agreeing signs of the IPW and DR policy contrasts; |V_IPW - V_DR| / sd(Y) <= 0.1; max weighted SMD <= 0.25; and no positivity flag. It is a conservative evidence gate, not a test of causal truth: alpha = 1 permits cautious policy translation and does not establish prospective benefit."

The sensitivity gates give the same result: actionability_gate_bootstrap_ate_ci = 0 and actionability_gate_crossfit = 0. Neither overrides actionability_gate, and neither differs from it.

**Why this analysis cannot support a policy.** RHC is a modifiable decision, so the problem is not the treatment itself. The problem is that the evidence on this split does not meet the pre-specified conservative standard for translating a result into a policy. After weighting, the covariates remain too imbalanced for the contrasts to be read as a clean comparison of treated and untreated patients. No reallocation or subgroup recommendation is therefore issued. The model has not been shown to tell clinicians who should receive RHC.

**Alternative designs and reformulations.**
1. Re-estimate the propensity model with a richer specification or different weighting (for example overlap or entropy weighting, or a flexible propensity model) targeting max weighted SMD <= 0.25, especially for cat1=COPD, pafi1, cat1=MOSF w/Sepsis and resp. Then re-run the pipeline. The gate should be evaluated afresh, and passing it would not be assumed in advance.
2. Run a prospective or pragmatic comparison, such as a stepped-wedge, cluster-randomised or registry-embedded trial in which RHC use is randomised or protocolised for clinically defined strata. This removes dependence on observed-confounder adjustment, which is the central weakness for confounding by indication.
3. Reformulate the question as a narrower, clinically defined contrast, for example RHC versus no RHC within a single admission diagnostic category such as COPD. Alternatively, use a design with a stronger identification strategy (for example an instrumental variable based on physician or hospital practice variation, or a target-trial emulation with a clear time zero). Pre-specify the covariate balance requirement.

## 5. Epistemic Caveats

- (i) Population ATE (AIPW): ate = 0.058512701785402785, CI [0.007072700175082658, 0.10995270339572291] (ate_ci_method: AIPW Wald), ate_significant = true. Bootstrap sensitivity interval [0.009756154932302757, 0.11044256016283528], ate_significant_boot = true. relative_change_vs_control = 0.19062961667642536 against baseline_outcome_control = 0.30694444444444446. This is a non-null estimate of the effect at the observed treatment rate. Because the adverse outcome is mortality, a positive ATE is the unfavourable direction. It is not by itself sufficient for the gate, and the gate failed on covariate balance.
- (ii) Policy improvement: delta_v_estimand = "ipw". delta_v = -0.005512047588238811, CI [-0.03558641083897096, 0.02527029764716929], delta_v_significant = false, delta_v_direction = "beneficial". This is a point estimate only and is not distinguishable from current practice (current_policy_value = 0.33478639930252835). value_flag = 0. The ATE (significant) and Delta_V (non-significant) are different estimands and disagree in significance.
- (iii) Adverse policy direction: not triggered; delta_v_direction = "beneficial", but see (ii).
- (iv) Estimator transparency: delta_v_estimand_rule: "IPW is the pre-specified primary estimator and DR a pre-specified sensitivity check; no estimator is selected after observing the data. When |V_IPW - V_DR| / sd(Y) exceeds 0.1, or the two contrasts disagree in sign, the contrast is flagged estimator-sensitive and does not support a directional policy conclusion." delta_v_ipw = -0.005512047588238811 and delta_v_dr = -0.011332131729794359. estimator_sign_disagreement = false, delta_v_estimator_sensitive = false, ipw_dr_disagreement_sd_units = 0.012328, propensity_misspec_flag = false, delta_v_supports_direction = true. The contrast is not estimator-sensitive, but it is not significant.
- (v) Reallocation: reallocation_class = "moderate" (no flag). current_treat_rate = 0.3722755013077594, model_policy_treat_rate = 0.2833478639930253, delta_r_treat = -0.08892763731473408.
- (vi) Ranking credibility: rate = 0.016141619989349796 (rate_weight "autoc"), CI [-0.036971891038710666, 0.06925513101741025], rate_p_value = 0.5514026216242585, rate_significant = false. The RATE CI covers zero, so there is insufficient evidence that the ranking underlying the subgroups is informative on this split.
- (vii) E-value: applicable = true; conversion "risk difference: RR = 1 + ATE/E[Y(0)]"; evalue_point = 1.667, evalue_ci_limit = 1.177, interpretation "fragile". A modest unmeasured confounder could explain away the ATE interval. The CI limit is above 1.000, but the bound is weak.
- (viii) Covariate balance and overlap: balance.max_smd_weighted = 0.36534100356979465, balance_quality "poor". Worst covariates: cat1=COPD (0.36534100356979465), pafi1 (0.27336684005023115), cat1=MOSF w/Sepsis (0.22783399819631778), resp=No (0.2105138151605078), resp=Yes (0.210513815160505). Limited-overlap indicators are not triggered (share_outside_overlap = 0.0, positivity_flag = false, minority_arm_share = 0.3722755013077594, severe_imbalance = false). No formal positivity test is performed.
- (ix) Delta_V presumes the observed treatment pattern is stable and representative. Under temporal or institutional shift it is an upper bound on achievable improvement, not a forecast.
- (x) Subgroup estimates are exploratory and uncorrected for multiplicity (multiplicity_note: "no multiple-testing correction is applied across subgroups; estimates are hypothesis-generating"). subgroup_definition_rule: "high-benefit = predicted treatment-benefit score above the 75th percentile; low-benefit = below the 25th percentile". cate_high: cate = -0.0006214577385689699, CI [-0.10886514390735802, 0.10762222843022007], n = 290, significant = false. cate_low: cate = 0.10703470731183319, CI [-0.002038372874852437, 0.21610778749851883], n = 262, significant = false. No magnitude_class was supplied for either subgroup, and neither qualifies for a targeted recommendation. This is a descriptive record only, because Sections 1-3 are suppressed.
- (xi) Bootstrap scope: "units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty".
- (xii) Dataset specificity: one split, one population, one period (RHC on the first ICU day and 30-day mortality). The findings may not transfer to other settings.

These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
