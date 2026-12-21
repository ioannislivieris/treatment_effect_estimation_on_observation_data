# Semi-synthetic validation (401(k) covariates and assignment, simulated outcomes)

25 replications per scenario; noise SD = 30000 US$.

| Scenario | Selection hit | Median regret | ATE coverage | A = 1 | V = 1 | Adopt (A=1, V=1) | True Delta V > 0 | False adoptions | Adoptions when true Delta V > 0 | DR Delta V > 0 significant |
|---|---|---|---|---|---|---|---|---|---|---|
| heterogeneous benefit | 0.24 | 86 | 0.96 | 1.00 | 0.96 | 0.96 | 25/25 | 0/0 | 24/25 | 0.96 |
| crossing effects | 0.36 | 39 | 0.96 | 0.04 | 1.00 | 0.04 | 25/25 | 0/0 | 1/25 | 1.00 |
| null effect | 0.04 | 0 | 0.96 | 0.04 | 0.12 | 0.00 | 0/25 | 0/25 | 0/0 | 0.04 |
| uniform harm | 0.20 | 145 | 0.96 | 0.96 | 0.68 | 0.68 | 25/25 | 0/0 | 17/25 | 0.84 |

Overall: false adoption rate P(adopt | true Delta V <= 0) = 0.000 (0/25); detection rate P(adopt | true Delta V > 0) = 0.560 (42/75).
