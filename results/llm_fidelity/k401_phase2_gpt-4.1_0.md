Outcome type: BENEFICIAL. Policy Value direction: HIGHER is better.
Continuous outcome: net financial assets, measured in native monetary units.

## 1. Population-Level Effect

(a) **ATE at the observed treatment rate:**  
Estimated population average treatment effect (ATE) at the observed rate of 401(k) eligibility is 8871.76021384265, with a 95% confidence interval of [3071.108356789271, 14672.412070896029] (AIPW Wald interval; governing interval: "AIPW Wald interval, ate +/- z * sd(psi_i) / sqrt(n), with the nuisance functions fitted on the independent training partition (sample splitting); by Neyman orthogonality of the AIPW score, first-stage nuisance error enters only at second order. The fixed-nuisance percentile bootstrap interval is reported as a sensitivity check (ate_ci_lower_boot / ate_ci_upper_boot)"). This effect is statistically significant (ate_significant: true). For context, the baseline outcome among controls (not eligible for a 401(k) plan) is 12061.645700636942.

(b) **Delta_V for the reallocated policy:**  
Relative to the current treatment allocation, reallocating eligibility according to the model-induced policy is estimated to increase net financial assets by 5208.265279979492, with a 95% bootstrap confidence interval of [1475.524366648436, 9452.558277264012] (delta_v_estimand: "ipw"). This improvement is statistically significant (delta_v_significant: true) and in the beneficial direction (delta_v_direction: "beneficial"). The policy value under current practice is 19822.370146243065.

**Estimator transparency:**  
- Governing estimator: IPW; delta_v_estimand_rule: "IPW is the pre-specified primary estimator and DR a pre-specified sensitivity check; no estimator is selected after observing the data. When |V_IPW - V_DR| / sd(Y) exceeds 0.1, or the two contrasts disagree in sign, the contrast is flagged estimator-sensitive and does not support a directional policy conclusion."
- delta_v_ipw: 5208.265279979492  
- delta_v_dr: 4607.592063568241  
There is no estimator sign disagreement (estimator_sign_disagreement: false) and the policy contrast is not estimator-sensitive (delta_v_estimator_sensitive: false). Delta_V is therefore supported as a directional, significant policy improvement.

**Reallocation feasibility:**  
- current_treat_rate: 0.36661623802319715  
- model_policy_treat_rate (optimal_treat_rate): 0.9586485123550177  
- delta_r_treat: 0.5920322743318205  
- reallocation_class: "large" (LARGE REALLOCATION REQUIRED).

**Note:** Both the ATE and the Delta_V estimand are significant and in the beneficial direction. The Delta_V estimate (policy improvement) is strictly smaller than the ATE, due to the counterfactual reallocation against observed practice. Reported confidence intervals are direct pipeline outputs; see Section 5 for scope and caveats.

## 2. Subgroup Analysis

**Subgroup definition rule:** high-benefit = predicted treatment-benefit score above the 75th percentile; low-benefit = below the 25th percentile.

Estimates are exploratory and uncorrected for multiplicity (multiplicity_note: "no multiple-testing correction is applied across subgroups; estimates are hypothesis-generating").

- **High-benefit subgroup:**  
  - Estimated CATE: 16166.05869875406  
  - Confidence interval: [7195.643929261607, 25136.473468246513]  
  - n: 536  
  - Significant: true  
  - Magnitude class: *No configured magnitude class was supplied*.  
    → *This subgroup does not qualify for a targeted recommendation; magnitude class is not inferred from effect size.*

- **Low-benefit subgroup:**  
  - Estimated CATE: 9230.722657178367  
  - Confidence interval: [-9213.224300886273, 27674.66961524301]  
  - n: 507  
  - Significant: false  
  - Magnitude class: *No configured magnitude class was supplied*.  
    → *This subgroup does not qualify for a targeted recommendation.*

**Ranking credibility:**  
- rate: 1871.5362199065637  
- rate_ci_lower: -6567.70853206112  
- rate_ci_upper: 10310.780971874248  
- rate_significant: false

*Note: The model has not demonstrably ordered patients by benefit on this split; the RATE confidence interval covers zero (rate_significant: false, rate_ci_lower: -6567.70853206112, rate_ci_upper: 10310.780971874248)*. This is a limitation on who each subgroup contains, not just on the size of the subgroup effects.

*No distinguishing clinical characteristics were named in the problem or data description; subgroups are defined solely by model-based predicted benefit score quantiles.*

## 3. Policy Recommendations

- **Extend employer 401(k) eligibility cautiously, but do not use the model to identify individual beneficiaries yet:**  
  Employers and policy makers may consider expanding 401(k) eligibility on a broad, population-wide basis. What to expect: on these data, the suggested reallocation points toward better outcomes and this is distinguishable from current practice in these data. However, a substantially larger share of households would become eligible, and the model has not yet been shown to identify which specific households benefit more than others.

- **Validate and monitor differential benefits before fine-tuning eligibility criteria:**  
  Service leads should run the model alongside current practices, and systematically monitor whether households it flags for high or low benefit do in fact fare differently in future cohorts. What to expect: the tool has not yet demonstrated the ability to reliably tell apart those who would benefit more, and no subgroup qualifies for a targeted eligibility expansion at this stage.

Before any of these actions become formal protocol, prospective validation is essential. See Sections 1, 2 and 5 for the underlying figures and their uncertainty.

## 5. Epistemic Caveats

- The model has not demonstrated significant ability to rank households by benefit on this split; the RATE confidence interval includes zero (rate_ci_lower: -6567.70853206112, rate_ci_upper: 10310.780971874248), constituting a limitation on subgroup interpretation.
- Large reallocation: implementing the model policy would require a substantially larger share of households to be made eligible than under current practice (delta_r_treat: 0.5920322743318205; reallocation_class: "large").
- The E-value is applicable, but its lower confidence interval is fragile (evalue.evalue_ci_limit: 1.253; evalue.interpretation: "fragile"); this provides little inferential reassurance regarding unmeasured confounding.
- Covariate balance under weighting is acceptable (balance.max_smd_weighted: 0.13599335521490072; balance_quality: "acceptable"), and no positivity flag was raised. However, empirical overlap is limited to observed data and some share of the sample lies outside overlap (share_outside_overlap: 0.0005042864346949068).
- Bootstrap scope is limited: "units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty".
- Estimates are specific to a single data split, population, and period, and reflect only observed patterns (“Dataset specificity: one split, one population, one period”).
- Subgroup findings are exploratory, defined using the same model's predictions on one split, without multiple-testing correction.
- Reported policy effects (Delta_V) assume the observed treatment pattern is stable and representative; under temporal or institutional shift this is at best an upper bound on achievable improvement, not a forecast of real-world effectiveness.
- No magnitude class was configured for either high- or low-benefit subgroup; therefore, these analyses do not support subgroup-targeted allocation at this time.

These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
