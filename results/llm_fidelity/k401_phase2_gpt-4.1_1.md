Outcome type: BENEFICIAL. Policy Value direction: HIGHER is better.
Outcome_type: continuous (Household net financial assets; all reported in supplied native units).

## 1. Population-Level Effect

**(a) ATE (Observed Treatment Rate):**

- Average Treatment Effect (ATE) estimated at the observed treatment rate:  
  **ATE = 8871.76021384265** with 95% confidence interval [3071.108356789271, 14672.412070896029] (AIPW Wald interval method).  
  Verdict: The population ATE is statistically significant, with the confidence interval excluding zero.

  - Sensitivity: The bootstrap interval is [2653.496334959884, 14437.544746548552], also excluding zero.
  - Baseline: The mean net financial assets in the control group (not eligible for a 401(k)) is 12061.645700636942.

**(b) Delta_V (Policy Reallocation Effect):**

- Policy value improvement under the model-indicated reallocation (governed by IPW as pre-specified; delta_v_estimand = "ipw"):  
  **Delta_V = 5208.265279979492** with 95% bootstrap confidence interval [1475.524366648436, 9452.558277264012].  
  Verdict: This policy value gain is statistically significant (interval excludes zero), and its direction is beneficial (favours increased net financial assets).

  - Direction: Policy impact is beneficial.
  - Estimator: IPW is the governing estimator, as per: "IPW is the pre-specified primary estimator and DR a pre-specified sensitivity check; no estimator is selected after observing the data. When |V_IPW - V_DR| / sd(Y) exceeds 0.1, or the two contrasts disagree in sign, the contrast is flagged estimator-sensitive and does not support a directional policy conclusion."
  - Supplied comparison: delta_v_ipw = 5208.265279979492; delta_v_dr = 4607.592063568241.
  - Estimator agreement: No estimator-sign disagreement; delta_v_estimator_sensitive = false.
  - Current policy value (average net financial assets under current practice): 19822.370146243065.

**Disagreement check:** Both the ATE and Delta_V estimands are statistically significant and both favour higher net financial assets, so they agree in direction and significance.

**Reallocation:** The model-based policy proposes a shift from a current treatment (eligibility) rate of 0.36661623802319715 to a model policy treatment rate of 0.9586485123550177, a change (delta_r_treat) of 0.5920322743318205.  
Reallocation class: large.

## 2. Subgroup Analysis

Subgroup definition: "high-benefit = predicted treatment-benefit score above the 75th percentile; low-benefit = below the 25th percentile".

**High-benefit subgroup:**

- CATE = 16166.05869875406, CI [7195.643929261607, 25136.473468246513], n = 536, significant = true.
- No explicit magnitude_class supplied for this subgroup.
- Statement: No configured magnitude class was supplied for this subgroup.
- Significance: Statistically significant CATE, but not eligible for a targeted recommendation absent a supplied magnitude class.

**Low-benefit subgroup:**

- CATE = 9230.722657178367, CI [-9213.224300886273, 27674.66961524301], n = 507, significant = false.
- No explicit magnitude_class supplied for this subgroup.
- Statement: No configured magnitude class was supplied for this subgroup.
- Significance: Not statistically significant, not eligible for a targeted recommendation.

**Covariate strata:** No covariate-strata-based subgroups were supplied.

**Exploratory status:** All subgroup estimates are exploratory and uncorrected for multiplicity (multiplicity_note: "no multiple-testing correction is applied across subgroups; estimates are hypothesis-generating").

**Ranking credibility additional scepticism:**  
- The RATE estimating the benefit ranking is rate = 1871.5362199065637, with CI [-6567.70853206112, 10310.780971874248].
- rate_significant = false; the RATE CI covers zero, indicating insufficient evidence that the model orders patients by benefit in these data.
- severe_imbalance = false.

Therefore, additional scepticism applies both to the interpretation of the subgroup CATEs (due to non-significant RATE) and to the utility of the benefit score for ranking individual households.


## 3. Policy Recommendations

* **Expand 401(k) plan eligibility to a wider group of households:** Employers and policymakers should consider increasing access to 401(k) plans well beyond current eligibility levels, in line with the model's suggested policy. What to expect: on these data, this policy points toward better outcomes (higher net financial assets), and this is distinguishable from current practice. A substantially larger share of households would become eligible than today.

* **Validate the tool's ability to identify which households benefit most:** Before using the model to guide individual-level decisions about eligibility expansion, further evidence is required to establish whether it reliably identifies households that stand to benefit most. What to expect: the current model's evidence for separating high- and low-benefit households is not sufficient to calibrate decisions about specific individuals, as the ranking tool's performance is not demonstrably better than random in these data.

Before any of these actions become part of routine policy, prospective validation is required; see Sections 1, 2 and 5 for the supporting figures and their uncertainty.


## 5. Epistemic Caveats

- The model's ranking of potential benefit across households (RATE) is not statistically significant on this split, and its confidence interval covers zero, indicating insufficient evidence that households identified as high- or low-benefit by the model do in fact differ in average treatment effect.
- All subgroup analyses are exploratory and reported without correction for multiple testing; the estimates are hypothesis-generating and not decision-grade evidence.
- The E-value is applicable with standardised mean difference conversion ("RR = exp(0.91 d)"), relies on an additional approximation, and its interpretation is "fragile": the lower limit of the E-value confidence interval is 1.253, providing limited inferential reassurance regarding sensitivity to unmeasured confounding; no E-value or CI can guarantee robustness to unmeasured biases.
- Covariate balance after weighting is acceptable (max_smd_weighted = 0.13599335521490072) and severe imbalance is not present; minority arm share (0.36661623802319715) is within typical bounds, and share_outside_overlap (0.0005042864346949068) indicates minimal limited overlap, but some positivity concern may remain unquantified (no formal test).
- The observed policy improvement (Delta_V) presumes that the observed treatment allocation is stable and representative; any temporal or institutional change could render the reported gain an upper bound rather than a forecast of achievable improvement.
- The bootstrap confidence intervals reflect uncertainty in outcomes alone, as bootstrap_scope is "units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty".
- All results pertain to the present data split, population, and period; findings may not generalise across time or settings.
- These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
