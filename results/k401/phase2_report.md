> Outcome type: BENEFICIAL. Policy Value direction: HIGHER is better.

The outcome is continuous (household net financial assets). All outcome-scale quantities below are reported in the native unit supplied in the data (no unit label is given in the JSON) and are not converted into any other scale. Effective gate = alpha AND actionability_gate = 1 AND 1 = 1, so Sections 1-3 are produced. The gate is a conservative evidence gate permitting cautious translation only; it is not evidence of prospective benefit.

## 1. Population-Level Effect

**(a) ATE at the observed treatment rate (AIPW, doubly robust).**
- ate = 8871.76021384265, governing interval (AIPW Wald, sample-split nuisances): ate_ci_lower = 3071.108356789271, ate_ci_upper = 14672.412070896029.
- RULE B verdict: ate_significant = true. The interval excludes zero, so the population-level effect of eligibility at the observed treatment rate is distinguishable from zero under the governing interval.
- Sensitivity only: the fixed-nuisance percentile bootstrap interval is ate_ci_lower_boot = 2653.496334959884, ate_ci_upper_boot = 14437.544746548552 (ate_significant_boot = true), which agrees with the governing verdict. actionability_gate_bootstrap_ate_ci = 1 and actionability_gate_crossfit = 1, so neither sensitivity gate differs from actionability_gate = 1.
- Context: baseline_outcome_control (E[Y(0)] on this split) = 12061.645700636942; relative_change_vs_control = 0.7355348046224038. Because the outcome is beneficial and higher is better, a positive ATE is the favourable direction.

**(b) Delta_V for the reallocated (model-induced) policy relative to current practice.**
- Governing estimand: delta_v_estimand = "ipw". Rule (verbatim): "IPW is the pre-specified primary estimator and DR a pre-specified sensitivity check; no estimator is selected after observing the data. When |V_IPW - V_DR| / sd(Y) exceeds 0.1, or the two contrasts disagree in sign, the contrast is flagged estimator-sensitive and does not support a directional policy conclusion."
- delta_v = 5208.265279979492, with jointly bootstrapped interval delta_v_ci_lower = 1475.524366648436, delta_v_ci_upper = 9452.558277264012.
- RULE D: delta_v_direction = "beneficial" (resolved against the outcome direction).
- RULE E: delta_v_significant = true, so the contrast is distinguishable from current practice at the bootstrap confidence level in use. value_flag = 1 (value_flag_rule: "V = 1 when Delta_V favours the induced rule (delta_v_direction = beneficial) with a bootstrap interval excluding zero").
- RULE F, estimator transparency: delta_v_ipw = 5208.265279979492 (governing, paired with the interval above) and delta_v_dr = 4607.592063568241 (sensitivity). estimator_sign_disagreement = false, delta_v_estimator_sensitive = false, delta_v_supports_direction = true, ipw_dr_disagreement_sd_units = 0.008929, propensity_misspec_flag = false. The contrast is therefore not estimator-sensitive. The IPW point estimate is never paired with a DR interval, or vice versa.
- Context: current_policy_value (anchor for policy-value interpretation) = 19822.370146243065.
- Reallocation (RULE G): current_treat_rate = 0.36661623802319715, model_policy_treat_rate (optimal_treat_rate) = 0.9586485123550177, delta_r_treat = 0.5920322743318205, reallocation_class = "large". **LARGE REALLOCATION REQUIRED.**

**Relationship between the two estimands.** ate (effect at the observed treatment rate) and delta_v (value of the reallocated policy relative to current practice) are distinct estimands. Here they agree in direction (favourable) and in significance (both significant). The Delta_V result describes a retrospective contrast under the model-induced rule, not prospective effectiveness, and it involves a very large shift in who is treated.

## 2. Subgroup Analysis

Subgroup definition (verbatim): "high-benefit = predicted treatment-benefit score above the 75th percentile; low-benefit = below the 25th percentile" (subgroup_quantile = 0.25).

| Subgroup | cate (native unit) | CI | significant | n | magnitude class |
|---|---|---|---|---|---|
| cate_high | 16166.05869875406 | [7195.643929261607, 25136.473468246513] | true | 536 | none supplied |
| cate_low | 9230.722657178367 | [-9213.224300886273, 27674.66961524301] | false | 507 | none supplied |

- No magnitude_class field was supplied for either subgroup, so no configured magnitude class exists. No thresholds are invented and none is inferred from the CATE values. Per RULE C and RULE H, neither subgroup qualifies for a targeted recommendation.
- Because the outcome is beneficial, a positive CATE is the favourable direction. The high-benefit subgroup CATE is significant (CI excludes zero); the low-benefit subgroup CATE is not significant (CI covers zero). The two subgroups do not have opposite signs, so there is no heterogeneity-by-sign pattern to describe.
- No covariate strata (cate_<name>) were supplied. No distinguishing clinical or household characteristics of either subgroup are given in the problem or data description, so none are named.
- Exploratory label: both subgroups are defined by the same model's predicted treatment-benefit score on one split. multiplicity_note: "no multiple-testing correction is applied across subgroups; estimates are hypothesis-generating".
- RULE C scepticism flags that apply:
  - rate_significant = false: rate = 1871.5362199065637 (rate_weight = "autoc"), rate_ci_lower = -6567.70853206112, rate_ci_upper = 10310.780971874248, rate_p_value = 0.6638084738993002. The RATE CI covers zero, so the model does not demonstrably order households by benefit on this split. This limits who each subgroup actually contains, not only the size of the subgroup effect.
  - severe_imbalance = false, so that flag does not apply (minority_arm_share = 0.36661623802319715).

## 3. Policy Recommendations

* **Extend 401(k) eligibility through a broad, population-wide employer programme, without relying on the model to pick households:** Policy makers and employer-incentive programme leads can pursue wider employer provision of plans across the working population, rather than choosing households or employers according to the tool's individual-level suggestions, because the tool has not been shown to tell apart who would benefit more. What to expect: the broad effect of eligibility points toward better outcomes and the reallocated policy points toward better outcomes, and this is distinguishable from current practice in these data, but this rests on observational data and does not establish a future benefit.
* **Re-test the tool on a new, independent group of households before using it to prioritise anyone:** Programme evaluators should run the tool alongside current practice on fresh data and record whether the households it flags do in fact fare differently, before it informs any decision about particular households or employers. What to expect: no targeted benefit to any identifiable group can be claimed yet, because no agreed standard for a meaningful difference was supplied and the tool is not yet calibrated for deciding about individual households.
* **Phase in any change to who is offered plans, and monitor it, rather than switching all at once:** The suggested pattern would cover a substantially larger share of households than today, so programme managers should stage any extension in steps, check employer and administrative capacity at each step, and review outcomes before widening further. What to expect: the suggested reallocation points toward better outcomes and this is distinguishable from current practice in these data, but the shift is very large and the evidence is retrospective, so a staged approach is needed to confirm it holds in practice.

Before any of this becomes formal protocol, the findings must be validated prospectively on new data, and readers should consult Sections 1, 2 and 5 for the underlying figures and their uncertainty.

## 5. Epistemic Caveats

- (i) Population ATE: ate_significant = true (ate = 8871.76021384265, CI [3071.108356789271, 14672.412070896029]). It is significant, so this caveat is not triggered. Even so, it relies on the observational identification assumptions (unconfoundedness, with the residual threat of unobserved taste for saving correlated with choice of employer).
- (ii) Policy improvement: delta_v_significant = true (delta_v = 5208.265279979492, CI [1475.524366648436, 9452.558277264012]). This is not triggered as non-significance, but it is a retrospective contrast, not prospective effectiveness, and the model-induced policy is not described as optimal.
- (iii) Adverse policy direction: delta_v_direction = "beneficial", so this caveat is not triggered.
- (iv) Estimator sensitivity: delta_v_estimator_sensitive = false and estimator_sign_disagreement = false (delta_v_ipw = 5208.265279979492, delta_v_dr = 4607.592063568241, ipw_dr_disagreement_sd_units = 0.008929); not triggered. The governing estimand remains IPW.
- (v) Reallocation: reallocation_class = "large" (current_treat_rate = 0.36661623802319715, model_policy_treat_rate = 0.9586485123550177, delta_r_treat = 0.5920322743318205). LARGE REALLOCATION REQUIRED; feasibility and capacity constraints apply.
- (vi) Ranking credibility: rate_significant = false, RATE CI [-6567.70853206112, 10310.780971874248] covers zero (rate_p_value = 0.6638084738993002). There is insufficient evidence that the ranking underlying the subgroups is informative on this split.
- (vii) E-value: applicable = true, interpretation = "fragile", evalue_point = 1.507, evalue_ci_limit = 1.253, conversion "standardised mean difference: RR = exp(0.91 d)", relies_on_additional_approximation = true. Only a weak unmeasured confounder could move the estimate to the null, so this provides little reassurance about unmeasured confounding.
- (viii) Balance and overlap: balance_quality = "acceptable" (max_smd_weighted = 0.13599335521490072); positivity_flag = false, share_outside_overlap = 0.0005042864346949068, severe_imbalance = false. No formal positivity test is performed, so this is a statement about limited empirical overlap, not a verification of positivity.
- (ix) Delta_V presumes that the observed treatment pattern is stable and representative; under temporal or institutional shift it is an upper bound on achievable improvement, not a forecast.
- (x) Subgroup estimates are exploratory and uncorrected for multiplicity (multiplicity_note: "no multiple-testing correction is applied across subgroups; estimates are hypothesis-generating"), and no magnitude class was supplied for either subgroup.
- (xi) Bootstrap scope: "units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty".
- (xii) Dataset specificity: one split, one population, one period.

These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
