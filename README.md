# Treatment effect estimation on observational data

Code accompanying the paper *From Treatment Effect Estimation to Actionable
Policies: A Framework for Real-World Observational Data*.

The pipeline works with any tabular dataset that has a **binary treatment**
and a **binary or continuous outcome**. You describe your study in a JSON
configuration file and run `main.py`.

It runs in two phases on three disjoint partitions of the data (by default
60% training, 20% evaluation, 20% policy):

1. **Quantitative evaluation and model selection** (evaluation split). Each
   candidate model is screened for degenerate policies and for poor factual fit
   (RMSE / within-arm SD > 1 in both arms). The survivors are ranked by the IPW
   (Hájek) policy value of the induced rule `1{b_hat > 0}`, with RATE (AUTOC)
   as the secondary criterion. All candidates are ranked with one common
   propensity model fitted on the training split. Covariate balance, a doubly
   robust policy value and the E-value are reported as post-selection
   diagnostics.
2. **Policy development** (policy split). The selected model `M*` is not
   re-fitted. On the policy split the code estimates the AIPW ATE, the
   high- and low-benefit subgroup CATEs (cut-offs fixed on the evaluation
   split), the policy contrast `ΔV`, the treatment-rate change `Δr_treat`, the
   actionability gate `A` and the value flag `V`.

Each phase can optionally be passed to an LLM interpretive layer. The LLM
receives only pre-computed fields, your problem and data descriptions, and a
rule-governed prompt. It performs no arithmetic.

## Repository structure

```
main.py               Pipeline (CLI and Python API)
examples/k401/        Use case 1: 401(k) eligibility and net financial assets (public data)
examples/rhc/         Use case 2: right heart catheterization and 30-day mortality (public data)
results/<study>/      All outputs of a run, one folder per use case (created by main.py)
experiments/
  repeated_splits.py  Whole pipeline over many random splits (selection, A and V stability)
  semisynthetic.py    Real 401(k) covariates and treatment, simulated outcomes with known effects
  llm_fidelity.py     Automated fidelity audit of raw LLM reports over repeated runs and models
.env_template         Template for the LLM settings and API keys (copy to .env)
models/
  s_learner.py        S-Learner (any scikit-learn regressor)
  t_learner.py        T-Learner (any scikit-learn regressor)
  dragonnet.py        Dragonnet with targeted regularization (TensorFlow)
  losses.py           Dragonnet losses
  cxgboost.py         C-XGBoost
  cxgboost_treg.py    C-XGBoost with propensity head and targeted regularization
  causal_forest.py    Causal forest (econml CausalForestDML)
  dr_learner.py       DR-learner (econml DRLearner)
utils/
  evaluator.py        CausalEvaluator: Phase 1 metrics, model selection, Phase 2 metrics
  prompts.py          System prompts for the two LLM reports
  report_checks.py    Automated checks of the LLM reports against the pre-computed input
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.8 (TensorFlow 2.10, xgboost 1.7.3), Python 3.10 (xgboost 2.1)
and Python 3.11 (xgboost 3.2, scikit-learn 1.9). TensorFlow is needed only for Dragonnet. `openai`, `anthropic`
and `python-dotenv` are needed only for the LLM reports.

## Quick start

Reproduce the two use cases of the paper. Both download public data:

```bash
python main.py --config examples/k401/config.json   # -> results/k401/
python main.py --config examples/rhc/config.json    # -> results/rhc/
```

The LLM reports are produced when a provider is set in `.env` (see
[LLM reports](#llm-reports-optional)); `--llm none` skips them.

| Use case | Treatment → outcome | n | Data |
|---|---|---|---|
| 1 (`examples/k401`) | 401(k) eligibility → net total financial assets (US$, continuous, beneficial) | 9,915 | SIPP 1991, as in Chernozhukov et al. (2018), <https://github.com/VC2015/DMLonGitHub> |
| 2 (`examples/rhc`) | Right heart catheterization → 30-day mortality (binary, adverse) | 5,735 | SUPPORT, Connors et al. (1996), <https://hbiostat.org/data/repo/rhc.csv> |

Both configurations include Dragonnet, which needs TensorFlow and is slow to
train; the repeated-split and semi-synthetic experiments below omit it.

## Running on your own data

### 1. Prepare the data

Use one row per unit, saved as CSV, TSV, Parquet, Excel or Stata (`.dta`).
The table needs:

- a **treatment** column with two values, either 0/1 or any two labels;
- an **outcome** column, either binary (0/1 or two labels) or numeric;
- the **covariates**, which must be measured before treatment. Numeric and
  text columns are both accepted. Text and categorical columns are converted
  to integer codes automatically.

The data must not contain missing values. The pipeline stops and lists the
affected columns, so impute or drop missing values before you run it.

### 2. Write the two descriptions

These texts are inserted into the LLM prompts. Write them as plain-text or
Markdown files, using [examples/rhc/](examples/rhc/) as a template.

- **Problem description**: the research question, why the causal effect is
  uncertain, the mechanisms involved and the main confounding threats.
- **Data description**: what T = 1 and T = 0 mean, what the covariates are,
  what the outcome measures and which direction is worse. Add any framing
  that matters for policy recommendations, for example who makes the
  treatment decision.

The following placeholders are filled from the data, so the figures you
quote always match it:

| Placeholder | Replaced with |
|---|---|
| `{n}` | number of rows |
| `{n_covariates}` | number of covariates |
| `{treatment_rate}` | share of treated units, e.g. `38.1%` |
| `{outcome_mean}` | outcome rate for binary outcomes (e.g. `33.4%`), mean otherwise |

### 3. Write the configuration

Minimal example:

```json
{
  "name": "Effect of weekend admission on length of stay",
  "data": "data/admissions.csv",
  "treatment": {"column": "admission_day", "treated_value": "weekend"},
  "outcome":   {"column": "los", "type": "continuous", "direction": "adverse"},
  "exclude": ["patient_id"],
  "problem_description": "problem_description.md",
  "data_description": "data_description.md"
}
```

Relative paths are resolved against the folder that contains the config.

| Key | Required | Default | Description |
|---|---|---|---|
| `name` | | `"Treatment Effect"` | Short study title, used in the reports |
| `data` | yes* | | Path or URL of the data file. *Can be replaced by `--data` or by passing `df=` in Python |
| `treatment.column` | yes | | Treatment column |
| `treatment.treated_value` | if not 0/1 | | Value that means "treated". Every other value means control |
| `outcome.column` | yes | | Outcome column |
| `outcome.type` | | `"binary"` | `"binary"` or `"continuous"`. Declare ordinal outcomes as `"continuous"` |
| `outcome.positive_value` | if binary and not 0/1 | | Value coded as 1 |
| `outcome.direction` | | `"adverse"` | `"adverse"` if a larger outcome is worse, `"beneficial"` if it is better |
| `covariates` | | all other columns | Explicit list of covariates |
| `exclude` | | `[]` | Columns to drop when `covariates` is not given, such as IDs or post-treatment variables |
| `categorical` | | `"auto"` | List of columns to encode as categories, or `"auto"` for every non-numeric covariate |
| `problem_description` | | `""` | File path or inline text |
| `data_description` | | `""` | File path or inline text |
| `actionable` | | `true` | Whether the treatment is a decision someone can change. If it is not (for example, admission day), the policy report gives no treatment recommendations |
| `split` | | `{"eval_size": 0.2, "policy_size": 0.2, "seed": 1983, "stratify": "auto"}` | Partition sizes, seed, and stratification: `"auto"` stratifies on the outcome when it is binary, `"outcome"` and `"treatment"` force one variable, and `null` turns stratification off. For an ordinal outcome with few levels, `"outcome"` also works |
| `n_bootstrap` | | `100` | Bootstrap replications |
| `models` | | all ten | List of model names, or an object `{name: hyperparameters}` whose keys override `MODEL_PARAMS` / the defaults below. See [Candidate models](#candidate-models) for variants and comments |
| `propensity` | | `{"n_estimators": 100, "max_depth": 3, "class_weight": "balanced", "random_state": 42}` | Hyperparameters of the common Random-Forest propensity model |
| `propensity_tuning` | | `null` | Outcome-blind choice of the propensity model's `max_depth`, e.g. `{"max_depth": [3, 4, 5, 6, 8], "target_smd": 0.10, "cv": 5}`: the smallest depth whose cross-validated propensity scores on the training split give a maximum IPW-weighted SMD below `target_smd`. Only `X` and `T` are used, never the outcome |
| `evaluator` | | `{}` | Extra `CausalEvaluator` arguments, e.g. `{"balance_poor_threshold": 0.2}`. See the docstring in [utils/evaluator.py](utils/evaluator.py) |

### 4. Run it

```bash
python main.py --config my_study/config.json
```

| Option | Default | Description |
|---|---|---|
| `--config` | (required) | JSON configuration |
| `--data` | config `data` | Override the data file or URL |
| `--output-dir` | `results/<config folder>` | Where all outputs are written |
| `--n-bootstrap` | config value | Override the number of bootstrap replications |
| `--llm` | `LLM_PROVIDER` in `.env`, else `none` | `openai`, `anthropic` or `none` |
| `--llm-model` | `OPENAI_MODEL` / `ANTHROPIC_MODEL` in `.env`, else `gpt-4.1` / `claude-sonnet-5-5` | Model id for the chosen provider |

You can also call the pipeline from Python, for example after loading or
cleaning the data yourself:

```python
import pandas as pd
from main import load_config, run_pipeline

df = pd.read_sql("SELECT ...", connection)       # any DataFrame
cfg = load_config("my_study/config.json")
out = run_pipeline(cfg, df=df)                  # -> results/my_study/

out["selected_model"]     # name of M*
out["evaluation"]         # Phase 1 metrics per model
out["policy"]             # Phase 2 metrics for M*
out["models"]             # fitted models
```

## Candidate models

| Name | Model | Default hyperparameters |
|---|---|---|
| `S-LR` | S-Learner, linear regression | none |
| `T-LR` | T-Learner, linear regression | none |
| `R-Forest` | S-Learner, random forest | `n_estimators=150, max_depth=6, min_samples_split=4` |
| `S-kNN` | S-Learner, k-nearest neighbours | `n_neighbors=7, metric="l2"` |
| `S-GBM` | S-Learner, gradient boosting | `n_estimators=200, max_depth=5, learning_rate=0.05` |
| `Dragonnet` | Dragonnet with targeted regularization | see [models/dragonnet.py](models/dragonnet.py) |
| `C-XGBoost (treg)` | C-XGBoost with propensity head and targeted regularization | `n_estimators=150, max_depth=5, max_leaves=4, learning_rate=0.05, reg_alpha=3.0, epsilon=0.001` |
| `C-XGBoost` | C-XGBoost | `n_estimators=200, max_depth=4, min_child_weight=2, max_leaves=4, learning_rate=0.1` |
| `Causal Forest` | Causal forest, econml `CausalForestDML`; μ̂0 = m̂ − ê·τ̂, μ̂1 = m̂ + (1 − ê)·τ̂ from its cross-fitted nuisances (as in grf) | `n_estimators=100`, `min_samples_leaf=5`, `min_samples_split=10`, `max_samples=0.45`, honest splitting; 2-fold cross-fitted nuisances (random forest or Lasso, chosen by cross-validation); `random_state=42` |
| `DR-Learner` | DR-learner, econml `DRLearner`; μ̂0, μ̂1 from its first-stage outcome regression, τ̂ from its final stage | outcome and propensity models: random forest or cross-validated linear/logistic regression, chosen by cross-validation; 2-fold cross-fitting; linear final stage; `min_propensity=1e-6`, `random_state=42` |

The hyperparameters used for the two examples are in `MODEL_PARAMS` in
[main.py](main.py), one entry per study (`'k401'`, `'rhc'`, the config's folder
name); the configs only list the models. A study without an entry uses the
defaults above. Tune them for your own data and add an entry to `MODEL_PARAMS`
(or override single keys in the config's `models`). The keys are passed to the underlying
scikit-learn or XGBoost estimator. Three keys are handled separately:
`alpha`, `beta` and `epsilon` for `C-XGBoost (treg)`, `task` for `C-XGBoost`,
and the Dragonnet keys (`reg_l2`, `batch_size`, `validation_split`,
`loss_ratio`), which go to `Dragonnet.fit`.

Further options in a `models` entry:

- **Variants of one model.** Several versions of the same model can compete,
  e.g. `"R-Forest (deep)": {"max_depth": 10}`. The family is taken from the
  start of the name, or from an explicit `"model": "R-Forest"` key.
- **Comments.** Keys that start with `_` (e.g. `"_comment"`) are ignored.

All candidates are ranked, and all Phase 2 quantities are computed, with one
common propensity model fitted on the training split, so differences in
policy value reflect the induced policy and not the assignment model.
Causal Forest and DR-Learner fit their own treatment models, which they use
only inside their own estimation.
Dragonnet and C-XGBoost (treg) also estimate the propensity score themselves;
their policy value under that native estimate is reported as a sensitivity
analysis (`native_propensity_sensitivity`) and is not used for ranking.

## LLM reports (optional)

Both final prompts, with every number filled in, are always saved to the
output folder, so you can inspect the results and the exact LLM input without
an API key. To generate the reports as well, copy
[.env_template](.env_template) to `.env` and fill it in:

```bash
# .env
LLM_PROVIDER=openai          # openai | anthropic | none
OPENAI_MODEL=gpt-4.1
OPENAI_API_KEY=...
ANTHROPIC_MODEL=claude-sonnet-5-5
ANTHROPIC_API_KEY=...

python main.py --config examples/k401/config.json                  # provider from .env
python main.py --config examples/k401/config.json --llm anthropic  # override
```

The interpretive layer does not depend on the provider: it reproduces
pre-computed fields verbatim, so any instruction-following model can be used.

Every report is checked automatically against its prompt
([utils/report_checks.py](utils/report_checks.py)): each number must occur in
the input, the recommendation section must contain no figures and use the
certainty wording that matches `V`, and the sections must match the gate. A
report that fails a check is regenerated (up to three attempts; the check log
is stored in `run_info.json`). The gate is also enforced in code:
`recommendations.md` contains recommendations only when the effective gate is
1, whatever the generated text says.

## Outputs

Each run writes to `results/<study>/`, where `<study>` is the name of the
configuration's folder (`results/k401/`, `results/rhc/`):

| File | Content |
|---|---|
| `summary.md` | Digest of both phases: the Phase 1 table, reference rules, `M*`, all Phase 2 metrics, gate `A` and value flag `V` |
| `phase1_evaluation.csv` | One row per model: filters, policy value with CI, RMSE ratios, RATE, diagnostics |
| `phase1_evaluation.json` | Full per-model metrics and the treat-all, treat-none and current-practice reference values |
| `phase1_prompt.txt` / `phase1_report.md` | Phase 1 final LLM input (numbers filled in) and report |
| `phase2_policy.json` | Phase 2 metrics for `M*`, including the actionability gate and its components |
| `phase2_prompt.txt` / `phase2_report.md` | Phase 2 final LLM input (numbers filled in) and report |
| `recommendations.md` | The recommendations (Section 3 of the Phase 2 report), or the redirect when they are withheld |
| `run_info.json` | Reproducibility record: partition and arm counts, seeds, propensity settings and tuning log, model hyperparameters, LLM provider and model |
| `plots/hist_<model>.png` | Distributions of `y_0_hat` and `y_1_hat` on the evaluation split |
| `phase1_selection.json` | `M*`, runner-up, paired bootstrap differences with every candidate, and the model chosen by alternative selectors |
| `balance_policy_split.csv` / `plots/love_plot.png` | Unweighted and weighted SMD of every (one-hot) covariate on the policy split |

`M*` is chosen with `CausalEvaluator.select_best_model`, using the selection
hierarchy described in the paper.

## Reproducibility notes

- The data split, the propensity model and the tree-based learners are seeded,
  and `tau_hat` is rounded to 10 decimals before any decision quantity is
  computed. Repeated runs on the same machine therefore give the same results.
  Dragonnet is the exception: TensorFlow training is not bit-for-bit
  deterministic.
- The ATE interval that enters the gate is the AIPW Wald interval
  `ate ± 1.96 · sd(ψ̂)/√n`. The nuisance functions are fitted on the
  independent training split (sample splitting), so, by the Neyman
  orthogonality of the AIPW score, their estimation error enters only at second
  order (Chernozhukov et al., 2018). The percentile bootstrap interval of the
  same scores and the gate recomputed with it
  (`actionability_gate_bootstrap_ate_ci`) are reported as a sensitivity check.
- The policy-value and `ΔV` intervals come from a unit-level bootstrap that
  keeps fitted predictions and propensity scores fixed. They do not include
  nuisance-estimation or model-selection uncertainty.
- Phase 2 sensitivity analyses in `summary.md` and `phase2_policy.json`:
  cross-fitted AIPW (`crossfit_sensitivity`), entropy-balancing weights with
  every gate input recomputed (`entropy_balancing_sensitivity`), the gate under
  alternative thresholds (`gate_threshold_sensitivity`), contrasts with
  treat-all and treat-none, TOC(0.25), BLP calibration and weight ESS.

## Experiments for the paper

```bash
python experiments/repeated_splits.py --config examples/k401/config.json --n-splits 50 --exclude-models Dragonnet
python experiments/repeated_splits.py --config examples/rhc/config.json --n-splits 50 --exclude-models Dragonnet
python experiments/semisynthetic.py --reps 25 --exclude-models Dragonnet
python experiments/llm_fidelity.py --studies k401 rhc --provider anthropic --models claude-sonnet-5-5 --reps 3
python experiments/llm_fidelity.py --studies k401 rhc --provider openai --models gpt-4.1 --reps 3
python experiments/llm_fidelity.py --studies k401 rhc --models claude-sonnet-5-5 gpt-4.1 --reaudit
```

They write to `results/<study>/repeated_splits.*`, `results/semisynthetic/` and
`results/llm_fidelity/`. The fidelity audit runs on the saved prompts, so it
needs the main runs first; the last command scores the reports of both models
together. To run in parallel, split the work with `--part` (and `--first-seed`/
`--rep-start`) and combine the parts with `--merge`.

## Example data

Both use cases use public data, downloaded by the configurations:

- Use case 1: SIPP 1991 401(k) data (Chernozhukov et al., 2018),
  <https://github.com/VC2015/DMLonGitHub/raw/master/sipp1991.dta>, also
  available as `doubleml.datasets.fetch_401K()`.
- Use case 2: SUPPORT right heart catheterization data (Connors et al., 1996),
  <https://hbiostat.org/data/repo/rhc.csv>.

## License

MIT. See [LICENSE](LICENSE).
