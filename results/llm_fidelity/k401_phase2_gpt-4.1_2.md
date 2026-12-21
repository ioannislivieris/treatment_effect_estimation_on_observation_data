Outcome type: BENEFICIAL. Policy Value direction: HIGHER is better.
Continuous outcome: all numerical values are in the native unit of net financial assets (dollars).

## 1. Population-Level Effect

### (a) Average Treatment Effect (ATE) at the Observed Treatment Rate

- The estimated ATE is 8871.76021384265, with a 95% confidence interval of (3071.108356789271, 14672.412070896029), established using an AIPW Wald interval (ate_ci_method: "AIPW Wald interval, ate +/- z * sd(psi_i) / sqrt(n), with the nuisance functions fitted on the independent training partition (sample splitting); by Neyman orthogonality of the AIPW score, first-stage nuisance error enters only at second order. The fixed-nuisance percentile bootstrap interval is reported as a sensitivity check (ate_ci_lower_boot / ate_ci_upper_boot)"). This interval excludes zero, so the population average effect is significantly positive.
- As a sensitivity check, the percentile bootstrap interval is (2653.496334959884, 14437.544746548552), also excluding zero.
- For context: the mean net financial assets in the control group (not eligible for a 401(k)) is 12061.645700636942 (baseline_outcome_control).

### (b) Policy Value Contrast (Delta_V) under the Model-Induced Policy

- The governing estimand is delta_v (IPW), as specified by delta_v_estimand: "ipw", with the rule: "IPW is the pre-specified primary estimator and DR a pre-specified sensitivity check; no estimator is selected after observing the data. When |V_IPW - V_DR| / sd(Y) exceeds 0.1, or the two contrasts disagree in sign, the contrast is flagged estimator-sensitive and does not support a directional policy conclusion."
- Estimated policy value improvement (delta_v) is 5208.265279979492, with a bootstrapped 95% confidence interval of (1475.524366648436, 9452.558277264012).
- This contrast is statistically significant (delta_v_significant: true), with the direction resolved as beneficial (delta_v_direction: "beneficial").
- The DR (doubly robust) sensitivity estimate is 4607.592063568241; both the IPW and DR contrasts agree in sign and are within the pre-specified estimator agreement threshold (estimator_sign_disagreement: false, delta_v_estimator_sensitive: false, ipw_dr_disagreement_sd_units: 0.008929).
- Policy value is contextualized against current_policy_value: 19822.370146243065.

**Note:** Both estimands indicate beneficial effects and are significant; there is agreement in direction and statistical significance.

## 2. Subgroup Analysis

Subgroup definition rule: "high-benefit = predicted treatment-benefit score above the 75th percentile; low-benefit = below the 25th percentile"

- **High-benefit subgroup**
  - Estimated CATE: 16166.05869875406 (95% CI: 7195.643929261607, 25136.473468246513); n = 536.
  - Statistically significant (significant: true).
  - No configured magnitude class was supplied for this subgroup.
- **Low-benefit subgroup**
  - Estimated CATE: 9230.722657178367 (95% CI: -9213.224300886273, 27674.66961524301); n = 507.
  - Not statistically significant (significant: false).
  - No configured magnitude class was supplied for this subgroup.

Covariate strata: Not supplied; no clinically distinguishing characteristics were provided.

**Exploratory label and scepticism flags:**

- All subgroup estimates are exploratory and defined by the same model's predicted treatment-benefit score, on one split, uncorrected for multiplicity ("no multiple-testing correction is applied across subgroups; estimates are hypothesis-generating").
- The RATE estimate on the benefit score is 1871.5362199065637, with a 95% CI of (-6567.70853206112, 10310.780971874248), and is not significant (rate_significant: false), so the model does not demonstrably order patients by benefit in this data split.
- This is a limitation on who each subgroup contains, not merely on the subgroup effect size.
- Severe imbalance is false (severe_imbalance: false).

## 3. Policy Recommendations

* **Prioritise extending 401(k) plan eligibility across the employee population:** Service leaders and policy makers should consider policies that increase the availability of employer-sponsored 401(k) plans, treating current practice as the baseline while monitoring the transition. What to expect: on these data, the suggested reallocation points toward better outcomes and this is distinguishable from current practice in these data. A substantially larger share of households would become eligible under the model-induced policy than today.

* **Re-test the tool on new populations before using it to target individuals:** Further evaluation is recommended before targeting specific households, as the evidence does not yet support using the model to reliably identify who would benefit most or least. The model does not reliably tell apart who would benefit more, and clinical characteristics distinguishing high- or low-benefit subgroups have not been identified. What to expect: subgroups with higher or lower predicted benefits have not yet been verified as reliably distinct.

Formal adoption or targeting should await prospective validation on new populations; see Sections 1, 2 and 5 for the underlying effect sizes and their uncertainty.

## 5. Epistemic Caveats

- The model's RATE confidence interval covers zero and the ranking is not significant on this split, so there is insufficient evidence that the model reliably distinguishes who benefits more (rate_significant: false; rate_ci_lower: -6567.70853206112, rate_ci_upper: 10310.780971874248).
- The E-value for unmeasured confounding is fragile (evalue_point: 1.507, evalue_ci_limit: 1.253; evalue.interpretation: "fragile"), providing minimal inferential reassurance regarding unmeasured confounding.
- The bootstrap interval is based on resampling units only, with fitted predictions and propensity scores held fixed; intervals do not propagate training-partition nuisance estimation uncertainty (bootstrap_scope: "units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty").
- All subgroup estimates are exploratory and defined by treatment-benefit scores on the same split, without multiple-testing correction (multiplicity_note: "no multiple-testing correction is applied across subgroups; estimates are hypothesis-generating").
- Estimates pertain to one split, one population and one period, and may not generalize beyond these data.
- Covariate balance is acceptable (balance.max_smd_weighted: 0.13599335521490072; balance_quality: "acceptable"), and no formal positivity flag is raised, but residual confounding cannot be excluded.
- Delta_V presumes the observed treatment pattern is stable and representative; under temporal or institutional change, it is an upper bound on possible improvement, not a forecast.
- Both population-level and policy value contrasts are retrospective and do not constitute prospective effectiveness estimates.
- A substantially larger share of households would be treated than today (delta_r_treat: 0.5920322743318205; reallocation_class: "large").
- These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
