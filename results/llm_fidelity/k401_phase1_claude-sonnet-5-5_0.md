# Causal Inference Model Evaluation: Effect of 401(k) Plan Eligibility on Household Net Financial Assets

> **Outcome type: BENEFICIAL. Policy Value direction: HIGHER is better.**
> Split: evaluation.

---

## 1. Model Ranking

| Model | Policy Value | CI | RMSE t=0 | RMSE t=1 | RMSE/SD (t=0 / t=1) | RATE | RATE CI | Selected |
|---|---|---|---|---|---|---|---|---|
| S-GBM | 22281.149431971975 | [17305.434079077208, 27815.589349108282] | 44749.53213222865 | 72841.64965261573 | 1.0527185137483137 / 0.8429441300140129 | 14308.92483096383 (not significant) | [-519.9941515426035, 29137.843813470263] | **Yes** |
| R-Forest | 22178.882245781457 | [17011.09009063867, 28256.176716494367] | 38842.70397672948 | 68916.1699384228 | 0.9137622596706224 / 0.7975173707581674 | 4002.569180819965 (not significant) | [-2288.450689288042, 10293.589050927972] | No |
| C-XGBoost (treg) | 21471.331617200256 | [16864.011149772687, 26673.10280453034] | 41531.90574663763 | 67050.17693580748 | 0.9770248761829452 / 0.7759235730380012 | 16448.866267553072 (significant) | [1704.6721839423953, 31193.06035116375] | No |
| C-XGBoost | 21095.71477223698 | [16440.131259185666, 26024.20161427148] | 44329.988253387106 | 66565.15430279552 | 1.0428488774070617 / 0.7703107542266319 | 16213.445346641476 (significant) | [1533.7500580817577, 30893.140635201195] | No |
| T-LR | 20383.773142991635 | [15792.2638716143, 25466.508043465] | 37907.05053339915 | 73435.81525072317 | 0.8917513099396684 / 0.8498199820240854 | 18635.41759416435 (significant) | [619.5577923143173, 36651.27739601438] | No |
| Causal Forest | 18445.39859157888 | [14363.185833877758, 22222.055012229837] | 39987.297446346 | 78570.16627710884 | 0.9406884570802471 / 0.9092361413198107 | 3165.024440582579 (not significant) | [-4854.197133821761, 11184.246014986918] | No |
| DR-Learner | 15498.431296528503 | [11411.287040021967, 19308.719591162968] | 43694.78636887284 | 68694.44021275445 | 1.027905955058285 / 0.7949514517874533 | -2645.8936597753827 (not significant) | [-7587.127704141201, 2295.340384590436] | No |
| S-kNN | 12737.728609993745 | [10000.641985189075, 15890.399212348417] | 41881.38139896181 | 76252.29374946195 | 0.9852461797759936 / 0.882413066188775 | -2572.7688159582285 (not significant) | [-8681.878860498528, 3536.3412285820705] | No |
| S-LR | -- | -- | -- | -- | -- | -- | -- | Excluded: degenerate policy (policy_treat_rate = 1.0) |
| Dragonnet | -- | -- | -- | -- | -- | -- | -- | Excluded: degenerate policy (policy_treat_rate = 1.0) |

**Reasoning:** RULE 1 excluded two models as degenerate: S-LR and Dragonnet, both with policy_treat_rate = 1.0 (a constant treat-everyone policy). No model was excluded by RULE 2 (poor_factual_fit = false for all candidates against factual_fit_threshold = 1.0). Among the eight eligible models, the RULE 3 ordering by policy_value (higher is better) is: S-GBM (22281.149431971975, CI [17305.434079077208, 27815.589349108282]), R-Forest (22178.882245781457, CI [17011.09009063867, 28256.176716494367]), C-XGBoost (treg) (21471.331617200256), C-XGBoost (21095.71477223698), T-LR (20383.773142991635), Causal Forest (18445.39859157888), DR-Learner (15498.431296528503) and S-kNN (12737.728609993745). The pipeline reports selection_status as "indicative (top-two policy-value CIs overlap)", so the selection of S-GBM is INDICATIVE: the runner-up is R-Forest, and the ordering of these two is not resolved at the bootstrap confidence level in use.

## 2. Selected Model: S-GBM

**Justification:** S-GBM is the RULE 3 winner, with the highest policy_value among eligible models (22281.149431971975; CI [17305.434079077208, 27815.589349108282]), at policy_treat_rate = 0.962178517397882. The selection rests on policy value and its CI only. Because the CI overlaps that of the runner-up R-Forest (22178.882245781457; CI [17011.09009063867, 28256.176716494367]), the selection is INDICATIVE.

**Ranking quality (RATE):** S-GBM has RATE = 14308.92483096383 (autoc), CI [-519.9941515426035, 29137.843813470263], rate_p_value = 0.05858828366796631, rate_significant = false. The CI covers zero, which is INSUFFICIENT EVIDENCE of ranking ability, not evidence that it is absent. rate_agrees_with_policy_value = false: the highest-RATE model is T-LR (RATE = 18635.41759416435, CI [619.5577923143173, 36651.27739601438], rate_significant = true), not the RULE 3 winner. The two criteria therefore favour different models. The policy value governs the selection, and the selected model's patient ranking is therefore less reliable than its threshold decision. This is carried forward as a caveat.

## 3. Post-Selection Diagnostics

**Balance:** max_smd_weighted = 0.19273756485308358; balance_quality = "acceptable". No covariates are flagged.

**Overlap / positivity:** severe_imbalance = false (minority_arm_share = 0.37922339889056983). positivity_flag = false (share_outside_overlap = 0.0005042864346949068). Neither the SEVERE IMBALANCE WARNING nor the POSITIVITY CONCERN is triggered.

**DR cross-check:** dr_policy_value = 20380.842421304802; ipw_dr_disagreement_sd_units = 0.029863; propensity_misspec_flag = false. No PROPENSITY MISSPECIFICATION WARNING is issued.

**E-value:** evalue.applicable = true. evalue_point = 1.544; evalue_ci_limit = 1.303; interpretation = "fragile". Conversion: standardised mean difference: RR = exp(0.91 d). relies_on_additional_approximation = true, so the value is approximate.

## 4. Epistemic Caveats

- RATE and policy value favour different models: the highest-RATE model is T-LR, while the selected model is S-GBM. The selected model's RATE CI [-519.9941515426035, 29137.843813470263] covers zero (rate_significant = false, rate_p_value = 0.05858828366796631). This is insufficient evidence of ranking ability, so the patient ranking is less reliable than the threshold decision.
- Severe treatment imbalance: not triggered (severe_imbalance = false; minority_arm_share = 0.37922339889056983).
- Positivity concern: not triggered (positivity_flag = false; share_outside_overlap = 0.0005042864346949068).
- Fragile E-value: evalue_point = 1.544 and evalue_ci_limit = 1.303, interpretation "fragile", and approximate (relies_on_additional_approximation = true). The estimate is not robust to modest unmeasured confounding.
- Propensity misspecification: not flagged (propensity_misspec_flag = false; ipw_dr_disagreement_sd_units = 0.029863).
- Indicative selection: the policy-value CIs of the top two models overlap (S-GBM [17305.434079077208, 27815.589349108282] vs R-Forest [17011.09009063867, 28256.176716494367]). The selection is INDICATIVE, with R-Forest as the runner-up.
- Bootstrap scope: "units only; fitted predictions and propensity scores held fixed, so intervals do not propagate training-partition nuisance estimation uncertainty".
- Dataset specificity: these estimates describe the evaluation split only; all policy quantities are estimated on a disjoint policy split.
- Missing diagnostic data: none for the selected model. All required blocks (balance, dr_policy_value, evalue) are present.

These findings constitute data-driven hypotheses requiring prospective validation before operational implementation.
