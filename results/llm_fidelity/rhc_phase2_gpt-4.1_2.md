Outcome type: ADVERSE. Policy Value direction: LOWER is better.

---

## 4. Redirect

This causal question cannot support a policy recommendation at this stage because the actionability gate did not pass. Specifically, the computed actionability gate failed on the criterion of covariate balance (actionability_gate_components.balance_within_threshold = false). The governing gate is:

> "alpha = 1 requires ALL of: the ATE confidence interval excluding zero; agreeing signs of the IPW and DR policy contrasts; |V_IPW - V_DR| / sd(Y) <= 0.1; max weighted SMD <= 0.25; and no positivity flag. It is a conservative evidence gate, not a test of causal truth: alpha = 1 permits cautious policy translation and does not establish prospective benefit."

Therefore, the current evidence does not meet the conservative translation threshold required for prospective policy recommendation, due to insufficient post-weighting covariate balance.

Alternative steps or actionable reformulations:

1. **Strengthen propensity score modeling and/or consider alternative covariate adjustment strategies:** Future work should advance the propensity model or apply more stringent balance calibration, possibly using targeted variable selection, flexible machine learning approaches or alternative weighting schemes tailored to critical confounders identified in this domain.

2. **Repeat the analysis in a data environment with superior overlap and better-balanced groups:** Focus on settings where measured covariates can be more evenly distributed between those with and without RHC, such as multicenter, protocol-driven comparisons or patient subgroups with greater equipoise.

3. **Design a prospective study or structured registry intervention:** Support causal estimation via prospective data collection or trial emulation frameworks (e.g., targeted RHC allocation under experimental or quasi-experimental design), which permit both strong confounding control and predefined subgroup hypotheses.

---

## 5. Epistemic Caveats

- The quantitative translation gate did not pass because the empirical covariate balance after adjustment was flagged as "poor" (max_smd_weighted = 0.36534100356979465; key residual imbalances on COPD, pafi1, MOSF w/Sepsis, respiratory status). This weakens confidence that the estimated effects are causally interpretable and raises concern about remaining confounding.
- The findings are restricted to a single data split, one population, and one set of practices; dataset specificity may limit generalizability.
- The bootstrap confidence intervals condition on fixed fitted propensity scores and outcome predictions, so interval estimates do not reflect first-stage nuisance estimation variability ("bootstrap_scope": units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty).
- Estimates at the subgroup level are exploratory, guided by the same model that induced the broad population policy, uncorrected for multiple testing: results are hypothesis-generating, not confirmatory ("no multiple-testing correction is applied across subgroups; estimates are hypothesis-generating").
- The E-value calculation is applicable but was interpreted as "fragile" (evalue_point = 1.667, evalue_ci_limit = 1.177). An E-value CI limit of 1.000 or near it provides no inferential assurance regarding robustness to unmeasured confounding.
- Population-level and policy-value contrasts are sample reweighted and do not forecast future effectiveness: "Delta_V presumes the observed treatment pattern is stable and representative; under temporal or institutional shift it is an upper bound on achievable improvement, not a forecast".
- No formal positivity test was performed, but minority_arm_share is moderate and share_outside_overlap is 0.0.
- All findings reflect retrospective observational data and may be sensitive to departures from the identification assumptions (e.g., no unmeasured confounding, correct specification of the propensity score and outcome models).
- These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
