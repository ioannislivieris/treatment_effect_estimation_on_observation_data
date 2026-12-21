> Outcome type: BENEFICIAL. Policy Value direction: HIGHER is better.

The outcome (household net financial assets) is continuous and is reported throughout Sections 1, 2 and 5 in its native supplied unit, with no conversion or rescaling. Effective gate = alpha (1) AND actionability_gate (1) = 1, so Sections 1-3 are produced. This is a conservative evidence gate permitting cautious translation only; it is not evidence of prospective benefit.

## 1. Population-Level Effect

**(a) ATE at the observed treatment rate (AIPW, doubly robust).**
- ate = 8871.76021384265, governing 95% interval (ate_ci_method: AIPW Wald interval with nuisance functions fitted on the independent training partition) from ate_ci_lower = 3071.108356789271 to ate_ci_upper = 14672.412070896029. ate_significant = true: the interval excludes zero (RULE B).
- Sensitivity only: the fixed-nuisance percentile bootstrap interval is ate_ci_lower_boot = 2653.496334959884 to ate_ci_upper_boot = 14437.544746548552, ate_significant_boot = true. It agrees with the governing verdict. actionability_gate_bootstrap_ate_ci = 1 and actionability_gate_crossfit = 1, so neither sensitivity gate differs from actionability_gate = 1.
- Context: baseline_outcome_control (E[Y(0)] on this split) = 12061.645700636942; relative_change_vs_control = 0.7355348046224038. Because the outcome is beneficial, a positive ATE is the favourable direction.

**(b) Delta_V for the reallocated (model-induced) policy relative to current practice.**
- Governing estimand: delta_v_estimand = "ipw". delta_v_estimand_rule: "IPW is the pre-specified primary estimator and DR a pre-specified sensitivity check; no estimator is selected after observing the data. When |V_IPW - V_DR| / sd(Y) exceeds 0.1, or the two contrasts disagree in sign, the contrast is flagged estimator-sensitive and does not support a directional policy conclusion."
- delta_v = 5208.265279979492, jointly bootstrapped interval delta_v_ci_lower = 1475.524366648436 to delta_v_ci_upper = 9452.558277264012.
- delta_v_direction = "beneficial" (RULE D). delta_v_significant = true (RULE E): the contrast is distinguishable from current practice at the bootstrap confidence level in use.
- Estimator transparency (RULE F): delta_v_ipw = 5208.265279979492 and delta_v_dr = 4607.592063568241. estimator_sign_disagreement = false; ipw_dr_disagreement_sd_units = 0.008929; delta_v_estimator_sensitive = false; delta_v_supports_direction = true; propensity_misspec_flag = false. The contrast is therefore not estimator-sensitive. The interval above belongs to the IPW point estimate; no point estimate from one estimator has been paired with an interval from the other.
- Context: current_policy_value = 19822.370146243065 is the anchor for interpreting the policy-value contrast. value_flag = 1 (value_flag_rule: "V = 1 when Delta_V favours the induced rule (delta_v_direction = beneficial) with a bootstrap interval excluding zero").
- Reallocation (RULE G): current_treat_rate = 0.36661623802319715, model_policy_treat_rate (optimal_treat_rate) = 0.9586485123550177, delta_r_treat = 0.5920322743318205, reallocation_class = "large". LARGE REALLOCATION REQUIRED.

**Relation between the two estimands.** ate and delta_v are distinct estimands (effect at the observed treatment rate versus value of the reallocated policy). Here they agree in direction (favourable) and in significance (both intervals exclude zero). The model-induced policy is a retrospective contrast, not a demonstration of prospective effectiveness.

Actionability gate components: ate_ci_excludes_zero = true; policy_value_signs_agree = true; dr_discrepancy_within_threshold = true; balance_within_threshold = true; overlap_ok = true. actionability_gate_rule: "alpha = 1 requires ALL of: the ATE confidence interval excluding zero; agreeing signs of the IPW and DR policy contrasts; |V_IPW - V_DR| / sd(Y) <= 0.1; max weighted SMD <= 0.25; and no positivity flag. It is a conservative evidence gate, not a test of causal truth: alpha = 1 permits cautious policy translation and does not establish prospective benefit."

## 2. Subgroup Analysis

subgroup_definition_rule: "high-benefit = predicted treatment-benefit score above the 75th percentile; low-benefit = below the 25th percentile" (subgroup_quantile = 0.25). Subgroup CATEs are on the native outcome scale; for this beneficial outcome a positive CATE is the favourable direction.

| Subgroup | cate | CI | significant | n | magnitude class |
|---|---|---|---|---|---|
| cate_high | 16166.05869875406 | 7195.643929261607 to 25136.473468246513 | true | 536 | none supplied |
| cate_low | 9230.722657178367 | -9213.224300886273 to 27674.66961524301 | false | 507 | none supplied |

- No configured magnitude class (magnitude_class) was supplied for either subgroup. No threshold has been invented and no class inferred from the CATE. Under RULE C neither subgroup qualifies for a targeted recommendation (RULE H).
- The high-benefit subgroup has a significant CATE (interval excludes zero); the low-benefit subgroup has a non-significant CATE (interval covers zero). The two subgroups are not significant with opposite signs, so no heterogeneity of opposite sign is suggested.
- No covariate strata (cate_<name>) were supplied. No distinguishing clinical or household characteristics of either subgroup appear in the problem description or data, so none are named.
- Exploratory label: both subgroups are defined by the same model's predicted treatment-benefit score on a single split. multiplicity_note: "no multiple-testing correction is applied across subgroups; estimates are hypothesis-generating".
- Additional scepticism (RULE C): rate_significant = false and the RATE CI covers zero. rate = 1871.5362199065637 (rate_weight = "autoc"), rate_ci_lower = -6567.70853206112, rate_ci_upper = 10310.780971874248, rate_p_value = 0.6638084738993002. The model does not demonstrably order households by benefit on this split. This limits who each subgroup actually contains, not only the size of its effect. severe_imbalance = false, so that flag does not apply.

## 3. Policy Recommendations

* **Extend employer retirement-plan eligibility broadly, as a population-wide measure, and evaluate it as a pilot:** Policy makers and employer-incentive programme leads could extend eligibility widely across employers rather than steering it to households picked out by the tool, because the tool has not been shown to reliably tell apart which households would benefit more. What to expect: the suggested policy points toward better outcomes and this is distinguishable from current practice in these data, and the overall eligibility effect also points toward better outcomes, but this is retrospective evidence from observational data, not proof of what a roll-out would achieve.

* **Plan for a substantially larger share of households being made eligible than today before any extension:** Programme managers and employer-liaison teams should check that outreach, administration and employer capacity can cope with a markedly larger group of eligible households than current practice, and stage the extension so that capacity can be reviewed along the way. What to expect: the shift in who is treated is large in service terms, so the improvement seen in these data may not carry over if it cannot be delivered at that scale.

* **Validate the household-ranking tool on a fresh cohort before using it to prioritise any group of households:** Analysts working with programme leads should run the tool alongside current allocation on a new cohort and record whether the households it flags really fare differently, without changing who is offered eligibility on its say-so. What to expect: no targeted recommendation for any household group can be made yet, because no agreed standard was supplied for how large a difference would matter in practice, and the tool is not yet calibrated for deciding about individual households.

Before any of this becomes formal protocol, the findings must be confirmed prospectively in new data, and the underlying figures and their uncertainty should be read in Sections 1, 2 and 5.

## 5. Epistemic Caveats

- (i) Non-significant population ATE: not triggered. ate_significant = true (interval 3071.108356789271 to 14672.412070896029). It rests on the observational identification assumptions (unconfoundedness given measured covariates).
- (ii) Non-significant policy improvement: not triggered. delta_v_significant = true (interval 1475.524366648436 to 9452.558277264012). This is a retrospective contrast and not prospective effectiveness.
- (iii) Adverse policy direction: not triggered. delta_v_direction = "beneficial".
- (iv) Estimator sensitivity: not triggered. delta_v_estimator_sensitive = false, estimator_sign_disagreement = false, ipw_dr_disagreement_sd_units = 0.008929 (delta_v_ipw = 5208.265279979492; delta_v_dr = 4607.592063568241). The IPW and DR contrasts agree in sign and are close in magnitude.
- (v) Large reallocation: reallocation_class = "large"; delta_r_treat = 0.5920322743318205 (from current_treat_rate = 0.36661623802319715 to model_policy_treat_rate = 0.9586485123550177). LARGE REALLOCATION REQUIRED; feasibility and any change in effect at that scale are untested.
- (vi) RATE CI covering zero: rate_significant = false; rate_ci_lower = -6567.70853206112, rate_ci_upper = 10310.780971874248, rate_p_value = 0.6638084738993002. There is insufficient evidence that the ranking underlying the subgroups is informative on this split.
- (vii) E-value: applicable = true; conversion "standardised mean difference: RR = exp(0.91 d)" with relies_on_additional_approximation = true; evalue_point = 1.507, evalue_ci_limit = 1.253, interpretation = "fragile". A modest unmeasured confounder could explain the result away. The main residual threat is an unobserved taste for saving that correlates with the choice of employer.
- (viii) Balance and overlap: max_smd_weighted = 0.13599335521490072, balance_quality = "acceptable"; minority_arm_share = 0.36661623802319715; severe_imbalance = false; share_outside_overlap = 0.0005042864346949068; positivity_flag = false. Overlap is empirically adequate on these figures, but no formal positivity test is performed, and the model-induced policy treats a much larger share of households than are treated in the data.
- (ix) Delta_V presumes that the observed treatment pattern is stable and representative; under temporal or institutional shift it is an upper bound on achievable improvement, not a forecast.
- (x) Subgroup estimates are exploratory and uncorrected for multiplicity (no_magnitude class supplied for either subgroup; multiplicity_note quoted in Section 2).
- (xi) Bootstrap scope: "units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty".
- (xii) Dataset specificity: one split, one population, one period. The sensitivity gates (actionability_gate_bootstrap_ate_ci = 1, actionability_gate_crossfit = 1) do not differ from the governing gate.

These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
