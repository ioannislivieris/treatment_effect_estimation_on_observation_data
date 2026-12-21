> Outcome type: ADVERSE. Policy Value direction: LOWER is better.

---

## 4. Redirect

This causal analysis cannot support a policy change because the actionability gate is not satisfied: although the treatment (right heart catheterization, RHC) is structurally modifiable (alpha = 1), the pipeline's computed actionability_gate is 0. The gate failed due to the following component(s):

- **balance_within_threshold**: Covariate balance is below the required standard per the rule.
- All other criteria (ATE CI exclusion of zero, policy value signs, DR discrepancy, overlap) were met.

**Actionability gate rule:**  
"alpha = 1 requires ALL of: the ATE confidence interval excluding zero; agreeing signs of the IPW and DR policy contrasts; |V_IPW - V_DR| / sd(Y) <= 0.1; max weighted SMD <= 0.25; and no positivity flag. It is a conservative evidence gate, not a test of causal truth: alpha = 1 permits cautious policy translation and does not establish prospective benefit."

See below for alternative actionable approaches:

- **Redesign the intervention to improve covariate balance:** Prospective studies or enhanced data collection could explicitly collect the key confounders (e.g., severity measures, comorbidities) to achieve better balance between RHC and non-RHC groups.
- **Target a refined clinical decision question:** Rather than analyzing RHC for all ICU admissions, consider restricting the analysis to subpopulations (e.g., those with shock, ARDS) where equipoise and confounder control may be more feasible, and collect necessary variables prospectively.
- **Randomized or pragmatic trial design:** Where feasible, design a randomized controlled trial or a pragmatic trial using instrumental variables or staggered implementation to evaluate RHC in a more causally robust setting, potentially overcoming observed imbalance.

---

## 5. Epistemic Caveats

- **Poor covariate balance:** The maximum weighted standardized mean difference was 0.365, above the threshold (0.25) specified for actionability, with the worst-balanced covariates being COPD status, PAFI1, MOSF with Sepsis, and respiratory status. This indicates covariate imbalance between treated and untreated groups remains after weighting.
- **Bootstrap scope:** units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty.
- **Dataset specificity:** the results pertain to a single sample split, from one population and one period, with no guarantee of generalizability to other settings or timeframes.
- **Positivity:** There are no units outside the region of overlap, and the minority arm share is acceptable, but the actionability gate requires stricter covariate balance than achieved here.
- **Subgroup analysis is exploratory:** All subgroup findings are uncorrected for multiple testing and should be treated as hypothesis-generating rather than conclusive.
- **Policy value contrast (Delta_V):** This metric presumes the observed treatment pattern is stable and representative; shifts in practice patterns, institutions, or patient mix may alter its relevance or make it an upper bound rather than a prediction.
- **No modifications based on clinical characteristics:** The model's subgroup definitions derive from data-driven treatment-benefit scores, not pre-specified patient characteristics, and thus require cautious interpretation.
- **E-value:** The E-value is reported as "fragile" (point estimate 1.667, lower confidence limit 1.177), which does not exclude the possibility that unmeasured confounding could explain the estimated population effect.
- **Findings are data-driven hypotheses only:** All quantitative conclusions require prospective validation before being considered for operational protocols.

These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
