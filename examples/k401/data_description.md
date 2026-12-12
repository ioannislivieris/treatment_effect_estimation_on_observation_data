The dataset contains {n} households from the 1991 wave of the US Survey of
Income and Program Participation (SIPP), restricted to households with a
reference person aged 25-64 who is employed, with no self-employed member
(Poterba, Venti and Wise; Chernozhukov et al., 2018). It is public and is the
standard benchmark for the effect of 401(k) eligibility.

**Treatment (T)**: Binary indicator
* T = 1: the household is eligible to participate in an employer-sponsored
  401(k) plan
* T = 0: not eligible
The observed treatment rate is {treatment_rate}.

**Covariates (X)**, {n_covariates} pre-treatment characteristics: age of the
reference person (age), annual family income in US dollars (inc), years of
education (educ), family size (fsize), married (marr), two-earner household
(twoearn), covered by a defined-benefit pension plan (db), participates in an
individual retirement account (pira), and home owner (hown).

**Outcome (Y)**: Net total financial assets in US dollars (net_tfa): the sum
of IRA balances, 401(k) balances, checking accounts, US savings bonds, other
interest-earning accounts, stocks, mutual funds and other interest-earning
assets, minus non-mortgage debt. Larger is better. The mean outcome is
{outcome_mean} US dollars; the distribution is right-skewed and includes
negative values.

**Important framing note for policy recommendations**: Eligibility is
decided by employers and can be extended by employers or by public policy, so
it is an actionable treatment. Recommendations should address which
households or employer settings should be prioritised when extending 401(k)
eligibility, described through the covariates above (income, age, education,
family structure, home ownership and existing pension or IRA coverage). The
reference published estimate of the average effect of eligibility on net
financial assets is roughly 7,000 to 9,000 US dollars (Chernozhukov et al.,
2018).
