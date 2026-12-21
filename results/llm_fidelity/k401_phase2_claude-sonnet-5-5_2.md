> Outcome type: BENEFICIAL (continuous; native unit as supplied, household net financial assets). Policy Value direction: HIGHER is better.

Effective gate (RULE A): alpha = 1 and actionability_gate = 1, so the effective gate is 1 and Sections 1-3 are produced. All components of actionability_gate_components are true (ate_ci_excludes_zero, policy_value_signs_agree, dr_discrepancy_within_threshold, balance_within_threshold, overlap_ok). actionability_gate_bootstrap_ate_ci = 1 and actionability_gate_crossfit = 1, so neither sensitivity gate differs from the governing gate. value_flag = 1 (value_flag_rule: "V = 1 when Delta_V favours the induced rule (delta_v_direction = beneficial) with a bootstrap interval excluding zero"). An effective gate of 1 is not evidence of prospective benefit; it is a conservative evidence gate permitting cautious translation only.

## 1. Population-Level Effect

**(a) ATE at the observed treatment rate (AIPW, doubly robust).**
- ate = 8871.76021384265, governing CI (ate_ci_lower, ate_ci_upper) = [3071.108356789271, 14672.412070896029]; ate_significant = true. Under RULE B, the CI excludes zero, so the effect of 401(k) eligibility on net financial assets at the observed treatment rate is statistically significant.
- Interval method (ate_ci_method): AIPW Wald interval, ate +/- z * sd(psi_i) / sqrt(n), with the nuisance functions fitted on the independent training partition (sample splitting); by Neyman orthogonality of the AIPW score, first-stage nuisance error enters only at second order. The fixed-nuisance percentile bootstrap interval is reported as a sensitivity check only: [2653.496334959884, 14437.544746548552], ate_significant_boot = true.
- Context: baseline_outcome_control (E[Y(0)] on this split) = 12061.645700636942; relative_change_vs_control = 0.7355348046224038. In plain terms, eligible households are estimated to hold higher net financial assets than they would without eligibility, relative to a control baseline of 12061.645700636942.

**(b) Delta_V for the reallocated (model-induced) policy.**
- Governing estimand: delta_v_estimand = "ipw". delta_v_estimand_rule: "IPW is the pre-specified primary estimator and DR a pre-specified sensitivity check; no estimator is selected after observing the data. When |V_IPW - V_DR| / sd(Y) exceeds 0.1, or the two contrasts disagree in sign, the contrast is flagged estimator-sensitive and does not support a directional policy conclusion."
- delta_v = 5208.265279979492, bootstrapped joint CI (delta_v_ci_lower, delta_v_ci_upper) = [1475.524366648436, 9452.558277264012].
- RULE D: delta_v_direction = "beneficial" (higher is better, so the induced rule is favoured over current practice in this retrospective contrast).
- RULE E: delta_v_significant = true; the contrast is distinguishable from current practice at the bootstrap confidence level in use.
- RULE F (estimator transparency): delta_v_ipw = 5208.265279979492 and delta_v_dr = 4607.592063568241. estimator_sign_disagreement = false; delta_v_estimator_sensitive = false; delta_v_supports_direction = true; ipw_dr_disagreement_sd_units = 0.008929; propensity_misspec_flag = false. The contrast is therefore not estimator-sensitive. The point estimate and interval reported above both come from the governing IPW estimator; no estimate from DR is paired with the IPW interval.
- Context: current_policy_value (anchor for policy-value interpretation) = 19822.370146243065.
- Reallocation (RULE G): current_treat_rate = 0.36661623802319715; model_policy_treat_rate (optimal_treat_rate) = 0.9586485123550177; delta_r_treat = 0.5920322743318205; reallocation_class = "large". **LARGE REALLOCATION REQUIRED.**

**Relation between the two estimands.** ate and delta_v are distinct estimands: ate is the effect at the observed treatment rate, while delta_v is the value of the reallocated policy relative to current practice at the model-induced treatment rate. Here they agree in direction (both favourable) and in significance (both CIs exclude zero). Agreement does not make them interchangeable, and the delta_v contrast is a retrospective policy-value contrast, not prospective effectiveness.

## 2. Subgroup Analysis

Subgroup definition (subgroup_definition_rule, verbatim): "high-benefit = predicted treatment-benefit score above the 75th percentile; low-benefit = below the 25th percentile". subgroup_quantile = 0.25. CATEs are on the native outcome scale; because the outcome is beneficial, a positive CATE is the favourable direction.

| Subgroup | cate | CI (lower, upper) | significant | n | magnitude_class |
|---|---|---|---|---|---|
| High-benefit (cate_high) | 16166.05869875406 | [7195.643929261607, 25136.473468246513] | true | 536 | none supplied |
| Low-benefit (cate_low) | 9230.722657178367 | [-9213.224300886273, 27674.66961524301] | false | 507 | none supplied |

- Magnitude class (RULE C): no magnitude_class was supplied for either subgroup. No configured magnitude class was supplied, so none is inferred from the CATE, and neither subgroup qualifies for a targeted recommendation (RULE H).
- The high-benefit subgroup has a significant positive CATE with a CI excluding zero; the low-benefit subgroup's CATE has a CI covering zero and is not significant. Both point estimates are positive, so these are not opposite-signed subgroup effects.
- Ranking credibility (re-estimated on this split): rate = 1871.5362199065637 (rate_weight = "autoc"), CI (rate_ci_lower, rate_ci_upper) = [-6567.70853206112, 10310.780971874248], rate_p_value = 0.6638084738993002, rate_significant = false. The RATE CI covers zero, so the model does not demonstrably order households by benefit on this split. This limits who each subgroup actually contains, not merely the subgroup effect sizes; the subgroup contrasts must be read with additional scepticism.
- severe_imbalance = false (minority_arm_share = 0.36661623802319715), so that particular scepticism flag does not apply; the RATE-based flags (rate_significant = false and RATE CI covering zero) do apply.
- Covariate strata: none were supplied.
- Distinguishing clinical or household characteristics: none are given in the problem or data description for these subgroups, so none are named. The problem description lists income, age, education, family structure, home ownership and pension coverage as adjustment covariates, but it does not state how they distinguish the two subgroups.
- Exploratory label: all subgroups are exploratory, defined by the same model's predicted treatment-benefit score on one split. multiplicity_note: "no multiple-testing correction is applied across subgroups; estimates are hypothesis-generating".

## 3. Policy Recommendations

* **Keep today's employer-plan approach as the working default while a broad extension is piloted:** Programme leads and policy makers considering mandates or incentives for employers to offer plans should treat any extension as a broad, population-wide change in which households are covered, not as a way of picking out particular households. The tool does not reliably tell apart which households would benefit more, so it should not be used to choose individual households or employers.
  What to expect: the suggested broader approach points toward better outcomes, and this is distinguishable from current practice in these data; the evidence is retrospective and observational, so this is not a promise of benefit.

* **Plan for a substantially larger share of households being covered than today, and phase it in:** Policy makers and the agencies that would administer employer incentives or auto-enrolment should prepare for a much larger share of households to be covered than at present, and should stage the roll-out so administrative capacity and employer uptake can be checked at each step.
  What to expect: this is a large change to current service arrangements, so the practical demands on employers and administrators are substantial; the direction of the evidence is favourable, but it was obtained on one retrospective sample and has not been shown to hold under a change of this size.

* **Re-test the tool on a fresh cohort before it is used to single out any household group:** Research and evaluation leads should run the tool alongside current practice on new data and record whether the households it flags as gaining more actually do. Until then, no household group should be targeted on its basis.
  What to expect: no targeted recommendation is made, because no agreed magnitude classification exists for either group and the tool has not been shown to rank households reliably; it is not yet calibrated for deciding about individual households.

These suggestions must not become formal protocol until they have been validated prospectively; see Sections 1, 2 and 5 for the underlying figures and their uncertainty.

## 5. Epistemic Caveats

- (i) Population ATE: ate_significant = true (ate = 8871.76021384265, CI [3071.108356789271, 14672.412070896029]); not a null result, but it holds only at the observed treatment rate and under the observational identification assumptions, and is a distinct estimand from delta_v.
- (ii) Policy improvement: delta_v_significant = true (delta_v = 5208.265279979492, CI [1475.524366648436, 9452.558277264012]); this significance is stated separately from the ATE and is a retrospective contrast, not prospective effectiveness. The model-induced policy is not described as optimal.
- (iii) Policy direction: delta_v_direction = "beneficial"; no adverse direction is present.
- (iv) Estimator sensitivity: delta_v_estimator_sensitive = false and estimator_sign_disagreement = false (delta_v_ipw = 5208.265279979492; delta_v_dr = 4607.592063568241; ipw_dr_disagreement_sd_units = 0.008929); not triggered, and delta_v_supports_direction = true. Note that the DR value is a sensitivity check and is not the governing estimate.
- (v) Reallocation: reallocation_class = "large"; delta_r_treat = 0.5920322743318205 (from current_treat_rate = 0.36661623802319715 to model_policy_treat_rate = 0.9586485123550177). LARGE REALLOCATION REQUIRED; feasibility and the stability of the estimates under a shift of this size are not established. Delta_V presumes the observed treatment pattern is retained for the households affected.
- (vi) Ranking credibility: rate = 1871.5362199065637, CI [-6567.70853206112, 10310.780971874248], rate_p_value = 0.6638084738993002, rate_significant = false. The RATE CI covers zero, so there is insufficient evidence that the ranking underlying the subgroups is informative on this split.
- (vii) E-value: applicable = true; conversion: "standardised mean difference: RR = exp(0.91 d)"; relies_on_additional_approximation = true; evalue_point = 1.507; evalue_ci_limit = 1.253; interpretation = "fragile". A modest degree of unmeasured confounding could explain away the estimate; the residual threat named in the problem description is unobserved taste for saving correlated with employer choice.
- (viii) Balance and overlap: balance_quality = "acceptable" (max_smd_weighted = 0.13599335521490072); positivity_flag = false; share_outside_overlap = 0.0005042864346949068; severe_imbalance = false. No formal positivity test is performed, so this indicates only limited empirical-overlap concerns and is not a guarantee.
- (ix) Delta_V presumes the observed treatment pattern is stable and representative; under temporal or institutional shift it is an upper bound on achievable improvement, not a forecast.
- (x) Subgroup estimates are exploratory and uncorrected for multiplicity (multiplicity_note: "no multiple-testing correction is applied across subgroups; estimates are hypothesis-generating"). No magnitude_class was supplied for either subgroup, so neither qualifies for a targeted recommendation.
- (xi) Bootstrap scope: "units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty".
- (xii) Dataset specificity: one split, one population, one period.

These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
