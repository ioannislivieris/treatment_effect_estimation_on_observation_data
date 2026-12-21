# Causal Inference Model Evaluation: Effect of 401(k) Plan Eligibility on Household Net Financial Assets

> **Outcome type: BENEFICIAL. Policy Value direction: HIGHER is better.**
> Split: evaluation.

---

## 1. Model Ranking

| Model                | Policy Value      | CI                             | RMSE t=0        | RMSE t=1        | RMSE/SD           | RATE           | RATE CI                               | Selected      |
|----------------------|------------------|-------------------------------|-----------------|-----------------|-------------------|---------------|----------------------------------------|---------------|
| S-GBM                | 22281.15         | [17305.43, 27815.59]          | 44749.53        | 72841.65        | 1.05 / 0.84       | 14308.92      | [-519.99, 29137.84]                   | Yes (M*)      |
| R-Forest             | 22178.88         | [17011.09, 28256.18]          | 38842.70        | 68916.17        | 0.91 / 0.80       | 4002.57       | [-2288.45, 10293.59]                  |               |
| C-XGBoost (treg)     | 21471.33         | [16864.01, 26673.10]          | 41531.91        | 67050.18        | 0.98 / 0.78       | 16448.87      | [1704.67, 31193.06]                   |               |
| C-XGBoost            | 21095.71         | [16440.13, 26024.20]          | 44329.99        | 66565.15        | 1.04 / 0.77       | 16213.45      | [1533.75, 30893.14]                   |               |
| T-LR                 | 20383.77         | [15792.26, 25466.51]          | 37907.05        | 73435.82        | 0.89 / 0.84       | 18635.42      | [619.56, 36651.28]                    |               |
| Causal Forest        | 18445.40         | [14363.19, 22222.06]          | 39987.30        | 78570.17        | 0.94 / 0.91       | 3165.02       | [-4854.20, 11184.25]                  |               |
| DR-Learner           | 15498.43         | [11411.29, 19308.72]          | 43694.79        | 68694.44        | 1.03 / 0.79       | -2645.89      | [-7587.13, 2295.34]                   |               |
| S-kNN                | 12737.73         | [10000.64, 15890.40]          | 41881.38        | 76252.29        | 0.99 / 0.88       | -2572.77      | [-8681.88, 3536.34]                   |               |
| S-LR                 | --               | --                            | --              | --              | --                | --            | --                                    | Excluded (degenerate_policy: true, policy_treat_rate: 1.0) |
| Dragonnet            | --               | --                            | --              | --              | --                | --            | --                                    | Excluded (degenerate_policy: true, policy_treat_rate: 1.0) |

**Reasoning:**  
S-LR and Dragonnet were excluded under RULE 1 due to degenerate_policy = true, both assigning all units to treatment (policy_treat_rate: 1.0). All other models passed the degenerate and factual fit exclusions and are eligible for ranking. Among eligible models, S-GBM ranks first by POLICY VALUE (22281.15; CI: [17305.43, 27815.59]), followed by R-Forest (22178.88), C-XGBoost (treg) (21471.33), and others in the order listed above. The selection is INDICATIVE (selection_status: "indicative (top-two policy-value CIs overlap)") as the policy value confidence intervals of S-GBM and the runner-up R-Forest overlap.

## 2. Selected Model: S-GBM

**Justification:**  
S-GBM is selected as the best model on the evaluation split as it has the highest policy value (22281.15) with a bootstrap confidence interval of [17305.43, 27815.59], according to the pipeline's primary selection rule.

**Ranking quality (RATE):**  
S-GBM's RATE is 14308.92 with CI [-519.99, 29137.84], and rate_significant is false. The highest RATE among eligible models is achieved by T-LR (18635.42; CI [619.56, 36651.28]; rate_significant: true). Since RATE and policy value favour different models (rate_agrees_with_policy_value: false), the selected model's patient ranking is therefore less reliable than its threshold decision, and this is carried forward as a caveat.

## 3. Post-Selection Diagnostics

**Balance:**  
Maximum standardised mean difference (weighted) for S-GBM is 0.19273756485308358, with balance quality rated as "acceptable". No covariates are reported as poorly balanced.

**Overlap / positivity:**  
Minority arm share is 0.37922339889056983; severe_imbalance is false. The share outside empirical overlap is 0.0005042864346949068; positivity_flag is false.

**DR cross-check:**  
Doubly robust policy value is 20380.842421304802. The standardised disagreement between IPW and DR policy value is 0.029863 SD units. Propensity_misspec_flag is false.

**E-value:**  
E-value is reported:  
- evalue_point: 1.544  
- evalue_ci_limit: 1.303  
- interpretation: "fragile"  
- conversion: "standardised mean difference: RR = exp(0.91 d)"  
- relies_on_additional_approximation: true  
The value is approximate per pipeline conventions.

## 4. Epistemic Caveats

- Selection is **indicative**: the top-two policy-value confidence intervals overlap (selection_status: indicative (top-two policy-value CIs overlap)).
- **RATE and policy value favour different models** (rate_agrees_with_policy_value: false); S-GBM is selected by policy value, but T-LR achieves the highest, significant RATE.
- For S-GBM, **RATE CI covers zero**: [-519.99, 29137.84].
- **E-value is fragile** for S-GBM (evalue.interpretation: "fragile"; evalue_point: 1.544, evalue_ci_limit: 1.303).
- **E-value relies on additional approximation** (relies_on_additional_approximation: true).
- **Bootstrap scope**: units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty.
- **Dataset specificity**: these estimates describe the evaluation split only; all policy quantities are estimated on a disjoint policy split.

These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
