"""
Treatment-effect evaluation and policy-development pipeline for observational
data with a binary treatment.

The pipeline is dataset-agnostic: everything use-case specific (data file,
treatment/outcome columns, covariates, problem and data descriptions, model
hyperparameters) comes from a JSON configuration file.

  Phase 1  train every candidate model on D_tr, evaluate it on D_ev, select M*
  Phase 2  re-estimate all policy quantities for M* on D_po (no re-fitting)

and, optionally, the LLM interpretive layer for both phases.

Usage
-----
    python main.py --config examples/k401/config.json
    python main.py --config examples/rhc/config.json
    python main.py --config my_study/config.json --llm openai

Every output of a run (Phase 1 and Phase 2 results, the final prompts with
all numbers filled in, the LLM reports and the extracted recommendations) is
written to results/<study>/, where <study> is the config's folder name.

From Python:

    from main import load_config, run_pipeline
    cfg = load_config("my_study/config.json")
    out = run_pipeline(cfg, df=my_dataframe)   # df optional; else cfg["data"]

See README.md for the configuration reference.
"""

import argparse
import copy
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

import matplotlib
matplotlib.use("Agg")  # headless: figures are saved, not shown
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (GradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import RobustScaler

from models.causal_forest import Causal_Forest
from models.cxgboost import CXGBoost
from models.cxgboost_treg import CXGBoostTreg
from models.dr_learner import DR_Learner
from models.s_learner import S_Learner
from models.t_learner import T_Learner
from utils.evaluator import CausalEvaluator, _ci, _pv, _pv_dr, _smd
from utils.prompts import build_evaluation_prompt, build_policy_prompt
from utils.report_checks import audit as audit_report, passes as report_passes


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

# Default hyperparameters of the candidate models, used for a study that has
# no entry in MODEL_PARAMS. A config's "models" entry may still override them
# per model (keys are merged into these values).
DEFAULT_MODELS = {
    'S-LR': {},
    'T-LR': {},
    'R-Forest': {'n_estimators': 150, 'max_depth': 6, 'min_samples_split': 4,
                 'random_state': 42},
    'S-kNN': {'n_neighbors': 7, 'metric': 'l2'},
    'S-GBM': {'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.05,
              'random_state': 42},
    'Dragonnet': {},
    'C-XGBoost (treg)': {'n_estimators': 150, 'max_depth': 5, 'min_child_weight': 1,
                         'max_leaves': 4, 'learning_rate': 0.05, 'reg_alpha': 3.0,
                         'tree_method': 'hist', 'epsilon': 0.001},
    'C-XGBoost': {'n_estimators': 200, 'max_depth': 4, 'min_child_weight': 2,
                  'max_leaves': 4, 'learning_rate': 0.1, 'tree_method': 'hist'},
    # econml learners: library defaults (first-stage models 'auto'), seeded.
    'Causal Forest': {'random_state': 42},
    'DR-Learner': {'random_state': 42},
}

# Optimized hyperparameters per study, keyed by the config's folder name
# (examples/k401 -> 'k401', examples/rhc -> 'rhc'). These are the values the
# pipeline uses; the configs only list which models to run.
MODEL_PARAMS = {
    # Use case 1: 401(k) eligibility and net financial assets
    'k401': {
        'S-LR': {},
        'T-LR': {},
        'R-Forest': {'n_estimators': 150, 'max_depth': 6, 'min_samples_split': 4,
                     'random_state': 42},
        # S-kNN, S-GBM, C-XGBoost, C-XGBoost (treg), Causal Forest, DR-Learner:
        # grid search with inner 5-fold CV on D_tr, objective = inner-fold IPW
        # policy value (experiments/tuning/tune_k401.py).
        'S-kNN': {'n_neighbors': 30, 'metric': 'l1'},
        'S-GBM': {'n_estimators': 100, 'max_depth': 5, 'learning_rate': 0.1,
                  'random_state': 42},
        'C-XGBoost': {'n_estimators': 200, 'max_depth': 3, 'min_child_weight': 2,
                      'max_leaves': 8, 'learning_rate': 0.05, 'tree_method': 'hist'},
        'C-XGBoost (treg)': {'n_estimators': 100, 'max_depth': 3, 'min_child_weight': 1,
                             'max_leaves': 8, 'learning_rate': 0.05, 'reg_alpha': 1.0,
                             'tree_method': 'hist', 'epsilon': 0.001},
        'Causal Forest': {'n_estimators': 100, 'min_samples_leaf': 20, 'max_depth': 10,
                          'random_state': 42},
        'DR-Learner': {'model_regression': 'gbf', 'min_propensity': 0.01,
                       'random_state': 42},
        'Dragonnet': {},
    },
    # Use case 2: right heart catheterization and 30-day mortality
    'rhc': {
        'S-LR': {},
        'T-LR': {},
        'R-Forest': {'n_estimators': 150, 'max_depth': 6, 'min_samples_split': 4,
                     'random_state': 42},
        'S-kNN': {'n_neighbors': 7, 'metric': 'l2'},
        'S-GBM': {'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.05,
                  'random_state': 42},
        'C-XGBoost': {'n_estimators': 200, 'max_depth': 4, 'min_child_weight': 2,
                      'max_leaves': 4, 'learning_rate': 0.1, 'tree_method': 'hist'},
        'C-XGBoost (treg)': {'n_estimators': 150, 'max_depth': 5, 'min_child_weight': 1,
                             'max_leaves': 4, 'learning_rate': 0.05, 'reg_alpha': 3.0,
                             'tree_method': 'hist', 'epsilon': 0.001},
        'Causal Forest': {'random_state': 42},
        'DR-Learner': {'random_state': 42},
        'Dragonnet': {},
    },
}

# Common propensity model g(x) = P(T=1|x), shared by every learner that does
# not estimate it natively (all except Dragonnet and C-XGBoost (treg)) and by
# the constant reference rules. A config's "propensity" entry overrides these
# Random-Forest hyperparameters. The propensity model never sees the outcome,
# so its hyperparameters can be chosen from covariate balance on D_tr alone.
DEFAULT_PROPENSITY = {'n_estimators': 100, 'max_depth': 3,
                      'class_weight': None, 'random_state': 42}

# Model families that also estimate the propensity score themselves.
NATIVE_PROPENSITY_MODELS = ('Dragonnet', 'C-XGBoost (treg)')

CONFIG_DEFAULTS = {
    "name": "Treatment Effect",
    "covariates": None,          # None -> every column except treatment/outcome/exclude
    "exclude": [],
    "categorical": "auto",       # "auto" -> non-numeric covariates
    "actionable": True,          # structural judgement passed to the policy prompt
    # stratify: "auto" (outcome if binary, else none), "outcome", "treatment", null
    "split": {"eval_size": 0.2, "policy_size": 0.2, "seed": 1983,
              "stratify": "auto"},
    "n_bootstrap": 100,
    "evaluator": {},             # extra CausalEvaluator keyword arguments
    "propensity": {},            # overrides of DEFAULT_PROPENSITY
    # Optional outcome-blind tuning of the common propensity model, e.g.
    # {"max_depth": [3, 4, 5, 6, 8], "target_smd": 0.10, "cv": 5}: the
    # smallest depth whose cross-validated propensity scores on D_tr give a
    # maximum weighted SMD below target_smd (else the best one). Only T and X
    # of the training partition are used; the outcome is never seen.
    "propensity_tuning": None,
    "models": None,              # None -> all models in DEFAULT_MODELS
}

# Placeholders that may appear in the description texts; they are filled
# from the data so the descriptions never go stale.
PLACEHOLDERS = ("{n}", "{n_covariates}", "{treatment_rate}", "{outcome_mean}")


def _read_text(value, base_dir):
    """A description is either inline text or a path to a text/markdown file."""
    if value is None:
        return ""
    path = value if os.path.isabs(value) else os.path.join(base_dir, value)
    if len(value) < 260 and os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    return value


def load_config(path):
    """Load a JSON config; relative paths inside it resolve against its folder."""
    with open(path, encoding="utf-8") as f:
        user = json.load(f)
    base_dir = os.path.dirname(os.path.abspath(path))
    cfg = copy.deepcopy(CONFIG_DEFAULTS)
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    cfg["_base_dir"] = base_dir
    for key in ("treatment", "outcome"):
        if key not in cfg:
            raise ValueError(f"config is missing the required '{key}' section")
    cfg["problem_description"] = _read_text(cfg.get("problem_description"), base_dir)
    cfg["data_description"] = _read_text(cfg.get("data_description"), base_dir)
    data = cfg.get("data")
    if data and "://" not in data and not os.path.isabs(data):
        cfg["data"] = os.path.join(base_dir, data)
    return cfg


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def read_table(source):
    """Read a CSV / TSV / Parquet / Excel file (local path or URL)."""
    ext = os.path.splitext(source.split("?")[0])[1].lower()
    if ext in (".parquet", ".pq"):
        return pd.read_parquet(source)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(source)
    if ext in (".tsv", ".tab"):
        return pd.read_csv(source, sep="\t")
    if ext == ".dta":
        return pd.read_stata(source)
    return pd.read_csv(source)


def _binary(series, spec, what):
    """Map a column to 0/1 using spec['treated_value' | 'positive_value']."""
    key = "treated_value" if what == "treatment" else "positive_value"
    if key in spec:
        return (series == spec[key]).astype(int).values
    values = set(pd.unique(series.dropna()))
    if values <= {0, 1, True, False}:
        return series.astype(int).values
    raise ValueError(f"{what} column '{spec['column']}' is not 0/1 "
                     f"(values: {sorted(map(str, values))[:10]}); "
                     f"set '{key}' in the config")


def prepare_data(df, cfg):
    """Build X, T, Y from a DataFrame according to the config."""
    t_spec, y_spec = cfg["treatment"], cfg["outcome"]
    t_col, y_col = t_spec["column"], y_spec["column"]
    for col in (t_col, y_col):
        if col not in df.columns:
            raise ValueError(f"column '{col}' not found in the data")

    covariates = cfg["covariates"]
    if covariates is None:
        drop = {t_col, y_col, *cfg["exclude"]}
        covariates = [c for c in df.columns if c not in drop]
    missing = [c for c in covariates if c not in df.columns]
    if missing:
        raise ValueError(f"covariates not found in the data: {missing}")

    X = df[covariates].copy()
    categorical = cfg["categorical"]
    if categorical == "auto":
        categorical = [c for c in covariates
                       if not pd.api.types.is_numeric_dtype(X[c])]
    for col in categorical:
        # Integer codes in sorted order of the observed values (as LabelEncoder).
        X[col] = pd.Categorical(X[col].astype(str)).codes

    na = X.columns[X.isna().any()].tolist()
    if na or df[[t_col, y_col]].isna().any().any():
        raise ValueError(f"missing values in {na or [t_col, y_col]}; impute or "
                         "drop them before running the pipeline")

    T = _binary(df[t_col], t_spec, "treatment")
    if y_spec.get("type", "binary") == "binary":
        Y = _binary(df[y_col], y_spec, "outcome")
    else:
        Y = pd.to_numeric(df[y_col]).astype(float).values
    return X.astype(float), T, Y, covariates


def balance_frame(df, cfg, covariates):
    """
    Covariates used for the balance diagnostics: numeric covariates as they
    are and nominal covariates expanded into one indicator per level, since
    a standardized mean difference of integer category codes has no meaning
    (Austin, 2009). Rows are aligned with prepare_data().
    """
    categorical = cfg["categorical"]
    if categorical == "auto":
        categorical = [c for c in covariates
                       if not pd.api.types.is_numeric_dtype(df[c])]
    parts = []
    for c in covariates:
        if c in categorical:
            parts.append(pd.get_dummies(df[c].astype(str), prefix=c, prefix_sep="=",
                                        dtype=float))
        else:
            parts.append(df[[c]].astype(float))
    return pd.concat(parts, axis=1).reset_index(drop=True)


def split_data(X, T, Y, cfg):
    """Disjoint training / evaluation / policy partitions."""
    s = cfg["split"]
    held_out = s["eval_size"] + s["policy_size"]
    mode = s.get("stratify")
    if mode == "auto":
        mode = "outcome" if cfg["outcome"].get("type", "binary") == "binary" else None
    if mode not in ("outcome", "treatment", None):
        raise ValueError("split.stratify must be 'auto', 'outcome', 'treatment' or null")
    strat = {"outcome": Y, "treatment": T}.get(mode)
    Xtr, Xte, Ttr, Tte, Ytr, Yte = train_test_split(
        X, T, Y, test_size=held_out, random_state=s["seed"], stratify=strat)
    strat = {"outcome": Yte, "treatment": Tte}.get(mode)
    Xev, Xpo, Tev, Tpo, Yev, Ypo = train_test_split(
        Xte, Tte, Yte, test_size=s["policy_size"] / held_out,
        random_state=s["seed"], stratify=strat)
    return {"train": (Xtr, Ttr, Ytr), "eval": (Xev, Tev, Yev),
            "policy": (Xpo, Tpo, Ypo)}


def fill_placeholders(text, X, T, Y):
    values = {"{n}": f"{len(Y)}", "{n_covariates}": f"{X.shape[1]}",
              "{treatment_rate}": f"{100 * T.mean():.1f}%",
              "{outcome_mean}": (f"{100 * Y.mean():.1f}%"
                                 if set(np.unique(Y)) <= {0, 1}
                                 else f"{Y.mean():.3f}")}
    for k in PLACEHOLDERS:
        text = text.replace(k, values[k])
    return text


def policy_value(y, t, g, pi):
    """Self-normalised (Hajek) IPW value of policy pi."""
    e = np.where(pi == 1, g, 1 - g)
    w = (t == pi) / e
    return (w * y).sum() / w.sum()


# --------------------------------------------------------------------------
# Candidate models
# --------------------------------------------------------------------------

def base_model_name(name, params=None):
    """
    Model family of a candidate. A candidate may be a named variant of a
    family, e.g. "R-Forest (deep)": the family is given by an explicit
    "model" key in its parameters or, failing that, by the longest family
    name that the candidate name starts with.
    """
    if params and "model" in params:
        base = params["model"]
    elif name in DEFAULT_MODELS:
        base = name
    else:
        matches = [k for k in DEFAULT_MODELS if name.startswith(k)]
        base = max(matches, key=len) if matches else None
    if base not in DEFAULT_MODELS:
        raise ValueError(f"unknown model '{name}'; choose from {list(DEFAULT_MODELS)} "
                         "or give a variant a \"model\" key naming one of them")
    return base


def make_propensity(cfg=None):
    """A fresh, unfitted common propensity model."""
    params = {**DEFAULT_PROPENSITY, **((cfg or {}).get("propensity") or {})}
    return RandomForestClassifier(n_jobs=-1, **params)


def tune_propensity(cfg, X, T, X_balance=None):
    """
    Outcome-blind choice of the common propensity model's max_depth.

    For each candidate depth, out-of-fold propensity scores are computed on
    the training partition by K-fold cross-validation, and the maximum
    IPW-weighted absolute SMD over the covariates is recorded. The smallest
    depth below the target is chosen (else the depth with the lowest maximum
    SMD). Only X and T are used, so the choice cannot be steered by outcomes.
    Returns (updated propensity params, tuning log).
    """
    spec = dict(cfg.get("propensity_tuning") or {})
    depths = spec.get("max_depth", [3, 4, 5, 6, 8])
    target = float(spec.get("target_smd", 0.10))
    folds = int(spec.get("cv", 5))
    clip = (cfg.get("evaluator") or {}).get(
        "propensity_clip", CausalEvaluator.DEFAULT_PROPENSITY_CLIP)
    base = {**DEFAULT_PROPENSITY, **(cfg.get("propensity") or {})}
    log, chosen = [], None
    for depth in depths:
        model = RandomForestClassifier(n_jobs=-1, **{**base, "max_depth": depth})
        g = cross_val_predict(model, X, T, cv=folds, method="predict_proba")[:, 1]
        g = np.clip(g, *clip)
        w = np.where(T == 1, 1 / g, 1 / (1 - g))
        Xb = X if X_balance is None else X_balance
        smd = _smd(np.asarray(Xb, dtype=float), T, w)
        log.append({"max_depth": depth, "max_smd_weighted_cv": float(np.nanmax(smd))})
        if chosen is None and log[-1]["max_smd_weighted_cv"] < target:
            chosen = depth
    if chosen is None:
        chosen = min(log, key=lambda r: r["max_smd_weighted_cv"])["max_depth"]
    return ({**(cfg.get("propensity") or {}), "max_depth": chosen},
            {"rule": f"smallest max_depth with {folds}-fold CV max weighted "
                     f"SMD < {target} on the training partition (outcome-blind)",
             "candidates": log, "chosen_max_depth": chosen})


def build_model(name, params, propensity_model=None):
    p = dict(params)
    name = base_model_name(name, p)
    p.pop("model", None)
    if name == 'S-LR':
        return S_Learner(base_learner=LinearRegression(**p),
                         propensity_model=propensity_model)
    if name == 'T-LR':
        return T_Learner(base_learner=LinearRegression(**p),
                         propensity_model=propensity_model)
    if name == 'R-Forest':
        return S_Learner(base_learner=RandomForestRegressor(n_jobs=-1, **p),
                         propensity_model=propensity_model)
    if name == 'S-kNN':
        return S_Learner(base_learner=KNeighborsRegressor(**p),
                         propensity_model=propensity_model)
    if name == 'S-GBM':
        return S_Learner(base_learner=GradientBoostingRegressor(**p),
                         propensity_model=propensity_model)
    if name == 'Causal Forest':
        return Causal_Forest(propensity_model=propensity_model, **p)
    if name == 'DR-Learner':
        return DR_Learner(propensity_model=propensity_model, **p)
    if name == 'Dragonnet':
        from models.dragonnet import Dragonnet  # needs TensorFlow
        return Dragonnet()
    if name == 'C-XGBoost (treg)':
        kw = {k: p.pop(k) for k in ("alpha", "beta", "epsilon") if k in p}
        return CXGBoostTreg(parameters={'n_jobs': -1, **p}, **kw)
    if name == 'C-XGBoost':
        task = p.pop("task", "multiclass")
        return CXGBoost(parameters={'n_jobs': -1, **p}, task=task,
                        propensity_model=propensity_model)
    raise ValueError(f"unknown model '{name}'; choose from {list(DEFAULT_MODELS)}")


def resolve_models(cfg):
    """{name: params} from the config's "models" (list of names or dict).

    Hyperparameters come from MODEL_PARAMS[<config folder name>] (else
    DEFAULT_MODELS); a config entry may override individual keys."""
    spec = cfg["models"]
    if spec is None:
        spec = {k: {} for k in DEFAULT_MODELS}
    elif isinstance(spec, list):
        spec = {k: {} for k in spec}
    out = {}
    for name, override in spec.items():
        # Keys starting with "_" are comments.
        override = {k: v for k, v in dict(override or {}).items()
                    if not str(k).startswith("_")}
        base = base_model_name(name, override)
        override.pop("model", None)
        params = MODEL_PARAMS.get(study_slug(cfg), {}).get(base, DEFAULT_MODELS[base])
        out[name] = {"model": base, **params, **override}
    return out


def fit_model(model, name, params, X, T, Y):
    if isinstance(model, (CXGBoost, CXGBoostTreg)):
        model.fit(X=X, t=T, y=Y)
    elif base_model_name(name, params) == 'Dragonnet':
        params = {k: v for k, v in params.items() if k != "model"}
        model.fit(X=X, T=T, Y=Y, parameters=params)
    else:
        model.fit(X=X, T=T, Y=Y)


# --------------------------------------------------------------------------
# LLM interpretive layer
# --------------------------------------------------------------------------

DEFAULT_LLM_MODEL = {"openai": "gpt-4.1", "anthropic": "claude-sonnet-5-5"}


def llm_from_env(provider=None, model=None):
    """
    Resolve the LLM provider and model: command-line values first, then the
    environment (.env): LLM_PROVIDER (or MODEL) = openai | anthropic | none,
    OPENAI_MODEL / ANTHROPIC_MODEL, then the built-in defaults.
    """
    provider = (provider or os.getenv("LLM_PROVIDER") or os.getenv("MODEL")
                or "none").strip().lower()
    if provider in ("", "none"):
        return "none", None
    if provider not in DEFAULT_LLM_MODEL:
        raise ValueError(f"unknown LLM provider '{provider}'")
    model = (model or os.getenv(f"{provider.upper()}_MODEL") or "").strip() \
        or DEFAULT_LLM_MODEL[provider]
    return provider, model


def ask_llm(provider, model, prompt):
    if provider == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content

    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        response = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # re-run on a fallback model if declined
            messages=[{"role": "user", "content": prompt}],
        )
        if response.stop_reason == "refusal":
            raise RuntimeError(f"Request declined: {response.stop_details}")
        return "".join(b.text for b in response.content if b.type == "text")

    raise ValueError(f"Unknown LLM provider: {provider}")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def save_histogram(pred, name, out_dir):
    plt.figure(figsize=(4, 1.5))
    plt.hist(pred['y_0_hat'], label='y_0_hat')
    plt.hist(pred['y_1_hat'], alpha=0.7, label='y_1_hat')
    plt.title(name, fontsize=8)
    plt.legend(fontsize=6)
    plt.tight_layout()
    fname = name.replace(' ', '_').replace('(', '').replace(')', '')
    plt.savefig(os.path.join(out_dir, f"hist_{fname}.png"), dpi=120)
    plt.close()


def extract_row(results):
    return {
        'poor_factual_fit':     results.get('poor_factual_fit'),
        'degenerate_policy':    results.get('degenerate_policy'),
        'policy_value':         results.get('policy_value'),
        'policy_value_ci_lower': results.get('policy_value_ci_lower'),
        'policy_value_ci_upper': results.get('policy_value_ci_upper'),
        'rmse_t0':              results.get('rmse_t0'),
        'rmse_t1':              results.get('rmse_t1'),
        'rmse_ratio_t0':        results.get('rmse_ratio_t0'),
        'rmse_ratio_t1':        results.get('rmse_ratio_t1'),
        'rate':                 results.get('rate'),
        'rate_p_value':         results.get('rate_p_value'),
        'rate_significant':     results.get('rate_significant'),
        'max_smd_weighted':     results.get('balance', {}).get('max_smd_weighted'),
        'dr_policy_value':      results.get('dr_policy_value', {}).get('dr_policy_value'),
        'ipw_dr_disagreement_sd_units':
            results.get('dr_policy_value', {}).get('ipw_dr_disagreement_sd_units'),
        'evalue_point':         results.get('evalue', {}).get('evalue_point'),
        'evalue_ci_limit':      results.get('evalue', {}).get('evalue_ci_limit'),
    }


def _write(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def generate_checked(llm, llm_model, prompt, phase, policy=None, best=None,
                     alpha=1, attempts=3):
    """
    Generate a report and validate it against the pre-computed input
    (utils.report_checks); a report failing a check is regenerated, up to
    ``attempts`` times. Returns the first passing report (or the last one) and
    the check results of every attempt.
    """
    log = []
    for i in range(attempts):
        report = _strip_fence(ask_llm(llm, llm_model, prompt))
        row = audit_report(report, prompt, phase, policy=policy, best=best, alpha=alpha)
        row["attempt"] = i + 1
        row["passed"] = report_passes(row)
        log.append(row)
        if row["passed"]:
            break
        print(f"[report check] phase {phase}, attempt {i + 1} failed: "
              f"{ {k: v for k, v in row.items() if v is False} }")
    return report, log


def _strip_fence(text):
    """The prompts ask for a single markdown code block; unwrap it."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip() + "\n"


def _section(report, number):
    """Text of section '## <number>.' of a report, or None."""
    lines, out, inside = report.splitlines(), [], False
    for line in lines:
        if line.startswith("## "):
            if inside:
                break
            inside = line[3:].lstrip().startswith(f"{number}.")
        if inside:
            out.append(line)
    return "\n".join(out).strip() or None


def study_slug(cfg):
    """Name of the results sub-folder: the config's folder name."""
    base = os.path.basename(os.path.normpath(cfg.get("_base_dir") or "")) or "study"
    return base


def write_summary(path, cfg, table, references, selection, best, results,
                  d=None, paired=None, sel_sens=None, bal_tab=None, run_info=None):
    """Human-readable digest of both phases (the numbers used in the paper)."""
    f3 = lambda v, s="+.3f": "--" if v is None else format(v, s)
    ci = lambda lo, hi, s=".4f": f"[{f3(lo, s)}, {f3(hi, s)}]"
    L = [f"# {cfg['name']}", ""]
    if run_info:
        parts = ", ".join(f"{k}: n = {v['n']} (treated {v['n_treated']}, control "
                          f"{v['n_control']})" for k, v in run_info["partitions"].items())
        L += [f"Partitions: {parts}.", "",
              f"Common propensity model: {run_info['propensity_model']}; clipping "
              f"{run_info['propensity_clip']}.", ""]
        if run_info.get("propensity_tuning"):
            L += ["Propensity tuning (outcome-blind): " + ", ".join(
                f"depth {c['max_depth']}: {c['max_smd_weighted_cv']:.3f}"
                for c in run_info["propensity_tuning"]["candidates"])
                + f"; chosen max_depth = {run_info['propensity_tuning']['chosen_max_depth']}.", ""]
    L += ["## Phase 1: evaluation split", "",
          "| Model | Eligible | PV (IPW) | 95% CI | SE | ESS | RMSE0/s0 | RMSE1/s1 | "
          "RATE | p | PV (DR) | DR 95% CI | DR SE | delta | E-value |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in table.iterrows():
        elig = not (r["degenerate_policy"] or r["poor_factual_fit"])
        dd = (d or {}).get(name, {})
        drd = dd.get("dr_policy_value", {})
        L.append(f"| {name} | {'yes' if elig else 'no'} | {f3(r['policy_value'], '.4f')} | "
                 f"{ci(r['policy_value_ci_lower'], r['policy_value_ci_upper'])} | "
                 f"{f3(dd.get('policy_value_se'), '.4f')} | {f3(dd.get('policy_value_ess'), '.0f')} | "
                 f"{f3(r['rmse_ratio_t0'], '.3f')} | {f3(r['rmse_ratio_t1'], '.3f')} | "
                 f"{f3(r['rate'], '+.4f')} | {f3(r['rate_p_value'], '.3f')} | "
                 f"{f3(r['dr_policy_value'], '.4f')} | "
                 f"{ci(drd.get('dr_policy_value_ci_lower'), drd.get('dr_policy_value_ci_upper'))} | "
                 f"{f3(drd.get('dr_policy_value_se'), '.4f')} | "
                 f"{f3(r['ipw_dr_disagreement_sd_units'], '.3f')} | {f3(r['evalue_point'], '.3f')} |")
    L += ["", f"Max weighted SMD (common propensity, evaluation split): "
          f"{f3(table['max_smd_weighted'].iloc[0], '.3f')}.", ""]
    for name, dd in (d or {}).items():
        nat = dd.get("native_propensity_sensitivity")
        if nat:
            L.append(f"Native-propensity sensitivity, {name}: PV = {f3(nat['policy_value'], '.4f')} "
                     f"{ci(nat['policy_value_ci_lower'], nat['policy_value_ci_upper'])}, "
                     f"SMDw max = {f3(nat['max_smd_weighted'], '.3f')}, share outside "
                     f"[0.05, 0.95] = {nat['share_outside_overlap']:.3f}.")
    L += ["", "Reference rules (evaluation split): " + "; ".join(
        f"{k} = {v['value']:.4f} {ci(v['ci_lower'], v['ci_upper'])}"
        for k, v in references.items()), "",
        f"Selected model M* = **{best}** (runner-up: {selection['runner_up']}); "
        f"status: {selection['selection_status']}; RATE agrees with policy value: "
        f"{selection['rate_agrees_with_policy_value']}.", ""]
    if paired:
        L += ["Paired bootstrap differences PV(M*) - PV(model), evaluation split:", "",
              "| Model | Difference | 95% CI | Significant |", "|---|---|---|---|"]
        L += [f"| {m} | {f3(v['difference'], '+.4f')} | {ci(v['ci_lower'], v['ci_upper'], '+.4f')} | "
              f"{v['significant']} |" for m, v in paired.items()]
        L.append("")
    if sel_sens:
        L += ["Selection under alternative rules: " + "; ".join(
            f"{k}: {v}" for k, v in sel_sens.items()), ""]
    p = results
    L += ["## Phase 2: policy split (M* fixed)", "", "| Quantity | Value |", "|---|---|"]
    rows = [
        ("ATE (AIPW, Wald CI)", f"{f3(p['ate'], '+.4f')} {ci(p['ate_ci_lower'], p['ate_ci_upper'], '+.4f')}"),
        ("ATE bootstrap CI (sensitivity)", ci(p['ate_ci_lower_boot'], p['ate_ci_upper_boot'], '+.4f')),
        ("Control-arm mean", f3(p['baseline_outcome_control'], '.4f')),
        ("RATE, CI, p", f"{f3(p['rate'], '+.4f')} {ci(p['rate_ci_lower'], p['rate_ci_upper'], '+.4f')}, p = {f3(p['rate_p_value'], '.3f')}"),
        ("CATE high-benefit", f"{f3(p['cate_high'].get('cate'), '+.4f')} {ci(p['cate_high'].get('cate_ci_lower'), p['cate_high'].get('cate_ci_upper'), '+.4f')} (n = {p['cate_high'].get('n')})"),
        ("CATE low-benefit", f"{f3(p['cate_low'].get('cate'), '+.4f')} {ci(p['cate_low'].get('cate_ci_lower'), p['cate_low'].get('cate_ci_upper'), '+.4f')} (n = {p['cate_low'].get('n')})"),
        ("Treatment rate", f"{p['current_treat_rate']:.3f} -> {p['model_policy_treat_rate']:.3f} (delta r = {p['delta_r_treat']:+.3f})"),
        ("Delta V (IPW), CI", f"{f3(p['delta_v'], '+.4f')} {ci(p['delta_v_ci_lower'], p['delta_v_ci_upper'], '+.4f')}, direction {p['delta_v_direction']}, significant {p['delta_v_significant']}"),
        ("Delta V (DR)", f3(p['delta_v_dr'], '+.4f')),
        ("delta (|V_IPW - V_DR| / sd(Y))", f3(p['ipw_dr_disagreement_sd_units'], '.3f')),
        ("SMDw max", f3(p['balance']['max_smd_weighted'], '.3f')),
        ("Share outside [0.05, 0.95]", f"{p['share_outside_overlap']:.4f}"),
        ("E-value (point / CI limit)", f"{p['evalue'].get('evalue_point')} / {p['evalue'].get('evalue_ci_limit')}"),
        ("Gate A", f"{p['actionability_gate']}  {p['actionability_gate_components']}"),
        ("Value flag V", str(p['value_flag'])),
        ("Gate A with bootstrap ATE CI (sensitivity)", str(p['actionability_gate_bootstrap_ate_ci'])),
    ]
    if "crossfit_sensitivity" in p:
        cf = p["crossfit_sensitivity"]
        rows += [("Cross-fitted ATE (sensitivity)", f"{f3(cf['ate'], '+.4f')} {ci(cf['ate_ci_lower'], cf['ate_ci_upper'], '+.4f')}"),
                 ("Cross-fitted Delta V (DR)", f"{f3(cf['delta_v_dr'], '+.4f')} {ci(cf['delta_v_dr_ci_lower'], cf['delta_v_dr_ci_upper'], '+.4f')}, delta = {f3(cf['ipw_dr_disagreement_sd_units'], '.3f')}"),
                 ("Gate A with cross-fitted AIPW (sensitivity)", str(p['actionability_gate_crossfit']))]
    if "entropy_balancing_sensitivity" in p:
        e = p["entropy_balancing_sensitivity"]
        rows += [("Entropy balancing: ATE", f"{f3(e['ate'], '+.4f')} {ci(e['ate_ci_lower'], e['ate_ci_upper'], '+.4f')}"),
                 ("Entropy balancing: Delta V (IPW)", f"{f3(e['delta_v'], '+.4f')} {ci(e['delta_v_ci_lower'], e['delta_v_ci_upper'], '+.4f')}, Delta V (DR) {f3(e['delta_v_dr'], '+.4f')}, delta = {f3(e['ipw_dr_disagreement_sd_units'], '.3f')}"),
                 ("Entropy balancing: SMDw max / share outside [0.05, 0.95]", f"{f3(e['max_smd_weighted'], '.3f')} / {f3(e['share_outside_overlap'], '.4f')}"),
                 ("Entropy balancing: gate A / value flag V", f"{e['actionability_gate']} / {e['value_flag']}  {e['actionability_gate_components']}")]
    c = p["contrasts_vs_reference_rules"]
    rows += [(f"PV(M*) - PV({k})", f"{f3(v['difference'], '+.4f')} {ci(v['ci_lower'], v['ci_upper'], '+.4f')}")
             for k, v in c.items()]
    t = p["toc_at_subgroup_quantile"]
    rows.append((f"TOC(u = {t['u']}) (RATE matching the subgroups)",
                 f"{f3(t['toc'], '+.4f')} {ci(t['ci_lower'], t['ci_upper'], '+.4f')}"))
    b = p["blp_calibration"]
    if b.get("applicable"):
        rows.append(("BLP calibration beta_2 (1 = calibrated)",
                     f"{f3(b['beta_2'], '+.3f')} {ci(b['beta_2_ci_lower'], b['beta_2_ci_upper'], '+.3f')}, p = {f3(b['beta_2_p_value'], '.3f')}"))
    w = p["weights"]
    rows.append(("ESS of ATE weights (treated / control)",
                 f"{w['ate_weights_treated']['ess']:.0f} of {w['ate_weights_treated']['n']} / "
                 f"{w['ate_weights_control']['ess']:.0f} of {w['ate_weights_control']['n']}; "
                 f"max weight {w['ate_weights_treated']['max']:.1f} / {w['ate_weights_control']['max']:.1f}"))
    rows.append(("Policy concordance (ESS of concordant weights)",
                 f"{w['n_concordant']} concordant, {w['n_discordant']} discordant; "
                 f"ESS {w['policy_weights_concordant']['ess']:.0f}"))
    L += [f"| {a} | {b_} |" for a, b_ in rows]
    L += ["", "Gate under alternative thresholds (one criterion varied at a time):", ""]
    for k, v in p["gate_threshold_sensitivity"].items():
        L.append(f"- {k}: " + ", ".join(f"{t_} -> A = {a}" for t_, a in v.items()))
    if bal_tab is not None:
        sw = bal_tab["smd_weighted"]
        L += ["", f"Weighted SMD over {len(sw)} covariate columns (policy split): "
              f"median {sw.median():.3f}, 90th percentile {sw.quantile(0.9):.3f}, "
              f"max {sw.max():.3f}; {(sw > 0.10).sum()} above 0.10, "
              f"{(sw > 0.25).sum()} above 0.25 (full table: balance_policy_split.csv)."]
    _write(path, "\n".join(L) + "\n")


def _fmt(v, spec="+.3f"):
    return "n/a" if v is None else format(v, spec)


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------

# Fields kept out of the LLM input: diagnostics used by the paper and the
# sensitivity analyses, which the interpretive rules do not cover.
PROMPT_EXCLUDE_EVAL = ("qini_rate", "qini_rate_p_value", "tau_risk_dr",
                       "policy_value_se", "policy_value_ess",
                       "policy_value_n_concordant")
PROMPT_EXCLUDE_POLICY = ("weights", "contrasts_vs_reference_rules",
                         "toc_at_subgroup_quantile", "blp_calibration",
                         "gate_threshold_sensitivity", "crossfit_sensitivity",
                         "entropy_balancing_sensitivity",
                         "delta_v_dr_ci_lower", "delta_v_dr_ci_upper")


def entropy_balance_propensity(X, T):
    """
    Entropy balancing for the ATE (Hainmueller, 2012): within each arm, the
    weights closest to uniform (in Kullback-Leibler divergence) whose weighted
    covariate means equal the pooled means. Returned as the implied propensity
    score (treated: g = 1 / w, control: g = 1 - 1 / w, with the weights of each
    arm scaled to sum to n), so that every IPW/AIPW quantity and every gate
    input can be recomputed with it unchanged. Only the observed arm's
    propensity enters those quantities, so the implied score is sufficient.
    """
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    X = np.asarray(X, dtype=float)
    keep = X.std(axis=0) > 0
    Z = (X[:, keep] - X[:, keep].mean(axis=0)) / X[:, keep].std(axis=0)
    T = np.asarray(T).astype(int)
    n, g = len(T), np.empty(len(T))
    target = Z.mean(axis=0)
    ridge = 1e-4  # keeps the dual finite when exact balance is infeasible
    for arm in (0, 1):
        Za = Z[T == arm] - target
        Za = Za[:, Z[T == arm].std(axis=0) > 0]
        f = lambda lam: logsumexp(Za @ lam) + 0.5 * ridge * lam @ lam
        jac = lambda lam: Za.T @ np.exp(Za @ lam - logsumexp(Za @ lam)) + ridge * lam
        res = minimize(f, np.zeros(Za.shape[1]), jac=jac, method="BFGS",
                       options={"gtol": 1e-8, "maxiter": 5000})
        w = np.exp(Za @ res.x - logsumexp(Za @ res.x)) * n
        g[T == arm] = 1.0 / w if arm == 1 else 1.0 - 1.0 / w
    # Weights below 1 imply scores outside (0, 1); the evaluator's clipping to
    # [0.01, 0.99] then applies, as for any other propensity model.
    return np.clip(np.nan_to_num(g, nan=0.5), 1e-6, 1 - 1e-6)


def tau_hat(pred):
    """The model's effect estimate: its own 'tau_hat' if it returns one
    (DR-Learner: final-stage regression), otherwise y_1_hat - y_0_hat."""
    if pred.get('tau_hat') is not None:
        return np.asarray(pred['tau_hat'], dtype=float)
    return np.asarray(pred['y_1_hat']) - np.asarray(pred['y_0_hat'])


def induced_policy(pred, evaluator):
    """pi_M = 1{b_hat > 0}, with tau_hat rounded as in the evaluator."""
    tau = np.round(tau_hat(pred), evaluator.tau_decimals) + 0.0
    return (evaluator.benefit_sign * tau > 0).astype(float)


def paired_policy_differences(policies, best, Y, T, g, evaluator, seed=42):
    """
    Paired bootstrap of PV(pi_best) - PV(pi_m) on one partition: every
    replicate resamples the same units for all candidates, so the interval
    reflects the covariance of the two estimates (unlike overlapping marginal
    intervals).
    """
    g = np.clip(g, *evaluator.propensity_clip)
    n = Y.size
    pts = {m: _pv(pol, g, Y, T)["hajek"] for m, pol in policies.items()}
    rng = np.random.default_rng(seed)
    draws = {m: [] for m in policies if m != best}
    for _ in range(evaluator.n_bootstrap):
        i = rng.integers(0, n, size=n)
        if not (T[i] == 1).any() or not (T[i] == 0).any():
            continue
        vb = _pv(policies[best][i], g[i], Y[i], T[i])["hajek"]
        for m in draws:
            draws[m].append(vb - _pv(policies[m][i], g[i], Y[i], T[i])["hajek"])
    out = {}
    for m, dr in draws.items():
        lo, hi = _ci(dr, evaluator.bootstrap_ci_alpha)
        out[m] = {"difference": pts[best] - pts[m], "ci_lower": lo, "ci_upper": hi,
                  "significant": None if lo is None else bool(lo * hi > 0)}
    return out


def selection_sensitivity(d, direction):
    """M* under alternative, pre-specified selection rules (R2 #13, #14, #16a)."""
    better_low = direction == "adverse"
    def pick(key, low, kappa=None, getter=None):
        rows = []
        for name, r in d.items():
            if r["degenerate_policy"]:
                continue
            k = r["factual_fit_threshold"] if kappa is None else kappa
            if (r["rmse_ratio_t0"] or 0) > k and (r["rmse_ratio_t1"] or 0) > k:
                continue
            v = getter(r) if getter else r.get(key)
            if v is not None:
                rows.append((v, name))
        if not rows:
            return None
        return (min if low else max)(rows)[1]
    return {
        "primary (IPW policy value)": pick("policy_value", better_low),
        "DR policy value": pick(None, better_low,
                                getter=lambda r: r["dr_policy_value"]["dr_policy_value"]),
        "RATE (AUTOC) first": pick("rate", False),
        "RATE (Qini) first": pick("qini_rate", False),
        "DR tau-risk (min)": pick("tau_risk_dr", True),
        "IPW policy value, kappa = 0.95": pick("policy_value", better_low, kappa=0.95),
        "IPW policy value, kappa = 1.05": pick("policy_value", better_low, kappa=1.05),
    }


def crossfit_sensitivity(best, params, cfg, train, policy, pol_po, evaluator,
                         folds=5):
    """
    Cross-fitted AIPW (Chernozhukov et al., 2018) for M*'s model family on the
    pooled D_tr and D_po: the outcome and propensity models used for each
    policy-partition unit are fitted on the folds that exclude it. D_ev, used
    for selection, is not touched. Reports the cross-fitted ATE and DR policy
    contrast with Wald intervals and the gate recomputed with them.
    """
    (Xtr, Ttr, Ytr), (Xpo, Tpo, Ypo) = train, policy
    X = np.vstack([Xtr, Xpo]); T = np.concatenate([Ttr, Tpo]); Y = np.concatenate([Ytr, Ypo])
    is_po = np.r_[np.zeros(len(Ytr), bool), np.ones(len(Ypo), bool)]
    mu0, mu1, g = (np.full(len(Y), np.nan) for _ in range(3))
    kf = KFold(n_splits=folds, shuffle=True, random_state=cfg["split"]["seed"])
    for tr_idx, te_idx in kf.split(X):
        te_idx = te_idx[is_po[te_idx]]
        if te_idx.size == 0:
            continue
        model = build_model(best, params, propensity_model=make_propensity(cfg))
        fit_model(model, best, params, X[tr_idx], T[tr_idx], Y[tr_idx])
        pr = model.predict(X[te_idx])
        mu0[te_idx], mu1[te_idx] = pr['y_0_hat'], pr['y_1_hat']
        g[te_idx] = make_propensity(cfg).fit(X[tr_idx], T[tr_idx]).predict_proba(X[te_idx])[:, 1]
    mu0, mu1, g0 = mu0[is_po], mu1[is_po], g[is_po]
    gc = np.clip(g0, *evaluator.propensity_clip)
    psi = (mu1 - mu0) + Tpo / gc * (Ypo - mu1) - (1 - Tpo) / (1 - gc) * (Ypo - mu0)
    z, n = evaluator.ci_z, len(Ypo)
    ate, se = float(psi.mean()), float(psi.std(ddof=1) / np.sqrt(n))
    mu_pi = np.where(pol_po == 1, mu1, mu0)
    e = np.where(pol_po == 1, gc, 1 - gc)
    phi = mu_pi + (Tpo == pol_po) / e * (Ypo - mu_pi)
    dv = phi - Ypo
    dv_dr, dv_se = float(dv.mean()), float(dv.std(ddof=1) / np.sqrt(n))
    return {"folds": folds, "ate": ate, "ate_ci_lower": ate - z * se,
            "ate_ci_upper": ate + z * se,
            "ate_significant": bool((ate - z * se) * (ate + z * se) > 0),
            "pv_dr": float(phi.mean()), "delta_v_dr": dv_dr,
            "delta_v_dr_ci_lower": dv_dr - z * dv_se,
            "delta_v_dr_ci_upper": dv_dr + z * dv_se}


def love_plot(Xb_df, T, g, clip, path):
    """Absolute SMD per covariate before and after weighting; returns the table."""
    gc = np.clip(g, *clip)
    w = np.where(T == 1, 1 / gc, 1 / (1 - gc))
    Xv = Xb_df.to_numpy(dtype=float)
    tab = pd.DataFrame({"covariate": Xb_df.columns, "smd_unweighted": _smd(Xv, T),
                        "smd_weighted": _smd(Xv, T, w)}).dropna()
    tab = tab.sort_values("smd_unweighted").reset_index(drop=True)
    draw_love_plot(tab, path)
    return tab


def _love_plot_rows(tab):
    """
    Rows shown in the Love plot. The two indicators of a two-level nominal
    covariate are complements and have the same absolute SMD, so only one is
    kept: the "Yes" level, labelled by the covariate name, or else the first
    level in sorted order.
    """
    tab = tab.copy()
    tab["base"] = tab["covariate"].str.split("=", n=1).str[0]
    tab["level"] = tab["covariate"].str.split("=", n=1).str[1]
    keep, label = [], []
    for _, r in tab.iterrows():
        if pd.isna(r["level"]):
            keep.append(True); label.append(r["covariate"]); continue
        levels = sorted(tab.loc[tab["base"] == r["base"], "level"])
        if len(levels) != 2:
            keep.append(True); label.append(r["covariate"]); continue
        kept = "Yes" if "Yes" in levels else levels[0]
        keep.append(r["level"] == kept)
        label.append(r["base"] if set(levels) == {"Yes", "No"} else r["covariate"])
    tab["label"] = label
    return tab[keep].reset_index(drop=True)


def draw_love_plot(tab, path):
    """Draw the Love plot from a balance table (as in balance_policy_split.csv)."""
    tab = _love_plot_rows(tab).sort_values("smd_unweighted").reset_index(drop=True)
    h = max(2.6, 0.15 * len(tab) + 0.9)
    fig, ax = plt.subplots(figsize=(4.6, h))
    yy = np.arange(len(tab))
    ax.scatter(tab["smd_unweighted"], yy, s=16, label="unweighted", marker="o",
               facecolors="none", edgecolors="#555555")
    ax.scatter(tab["smd_weighted"], yy, s=16, label="IPW-weighted", color="#1f5fa8")
    for x in (0.10, 0.25):
        ax.axvline(x, ls="--", lw=0.8, color="#999999")
    ax.set_yticks(yy)
    # "$" would start matplotlib mathtext (e.g. income levels such as "$25-50k")
    ax.set_yticklabels([s.replace("$", r"\$") for s in tab["label"]], fontsize=7)
    ax.set_ylim(-0.7, len(tab) - 0.3)
    ax.set_xlim(left=0)
    ax.set_xlabel("absolute standardized mean difference", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def run_pipeline(cfg, df=None, output_dir=None, llm="none", llm_model=None, crossfit=True):
    """
    Run Phase 1 and Phase 2 (and optionally the LLM reports).

    Parameters
    ----------
    cfg : dict
        Configuration, as returned by :func:`load_config`.
    df : pandas.DataFrame, optional
        The data. When omitted it is read from ``cfg["data"]``.

    Returns
    -------
    dict with keys ``evaluation`` (per-model Phase 1 metrics), ``selection``,
    ``selected_model``, ``policy`` (Phase 2 metrics) and ``models`` (fitted).
    ``output_dir`` defaults to results/<config folder name>.
    """
    if output_dir is None:
        output_dir = os.path.join("results", study_slug(cfg))
    os.makedirs(output_dir, exist_ok=True)
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    if df is None:
        if not cfg.get("data"):
            raise ValueError("no data: pass df= or set 'data' in the config")
        df = read_table(cfg["data"])

    y_spec = cfg["outcome"]
    evaluator = CausalEvaluator(problem_name=cfg["name"],
                                outcome_type=y_spec.get("type", "binary"),
                                outcome_direction=y_spec.get("direction", "adverse"),
                                n_bootstrap=cfg["n_bootstrap"],
                                **cfg["evaluator"])

    # ---- Data -------------------------------------------------------------
    print("\n### Data")
    X, T, Y, covariates = prepare_data(df, cfg)
    print(f"X shape: {X.shape}")
    print(f"Treatment rate: {T.mean():.3f}")
    print(f"Outcome mean: {Y.mean():.3f}")
    problem_description = fill_placeholders(cfg["problem_description"], X, T, Y)
    data_description = fill_placeholders(cfg["data_description"], X, T, Y)

    splits = split_data(X.values, T, Y, cfg)
    trainX, trainT, trainY = splits["train"]
    testX, testT, testY = splits["eval"]
    policyX, policyT, policyY = splits["policy"]
    # Balance diagnostics use the covariates with nominal ones expanded into
    # indicators; the same split (same seed and stratification) keeps the
    # rows aligned with the model inputs.
    Xb = balance_frame(df.reset_index(drop=True), cfg, covariates)
    bsplits = split_data(Xb.values, T, Y, cfg)
    for k in splits:
        assert np.array_equal(splits[k][1], bsplits[k][1]) and \
            np.array_equal(splits[k][2], bsplits[k][2]), "balance split misaligned"
    Xb_tr = bsplits["train"][0]
    testX_named = pd.DataFrame(bsplits["eval"][0], columns=Xb.columns)
    policyX_named = pd.DataFrame(bsplits["policy"][0], columns=Xb.columns)
    print(f"Split sizes (train/eval/policy): "
          f"{len(trainY)}/{len(testY)}/{len(policyY)}")

    # ---- Common propensity model -------------------------------------------
    tuning_log = None
    if cfg.get("propensity_tuning"):
        cfg = {**cfg}
        cfg["propensity"], tuning_log = tune_propensity(cfg, trainX, trainT, Xb_tr)
        print("Propensity tuning:", tuning_log)
    propensity_params = {**DEFAULT_PROPENSITY, **(cfg.get("propensity") or {})}
    run_info = {
        "name": cfg["name"],
        "data": cfg.get("data"),
        "treatment": cfg["treatment"], "outcome": cfg["outcome"],
        "covariates": covariates,
        "split": cfg["split"],
        "partitions": {k: {"n": int(len(v[2])), "n_treated": int(v[1].sum()),
                           "n_control": int((v[1] == 0).sum())}
                       for k, v in splits.items()},
        "n_bootstrap": cfg["n_bootstrap"],
        "bootstrap_seed": 42,
        "propensity_model": {"type": "RandomForestClassifier", **propensity_params},
        "propensity_tuning": tuning_log,
        "propensity_clip": list(evaluator.propensity_clip),
        "models": {}, "llm": {"provider": llm, "model": llm_model},
    }

    # ---- Phase 1: train on D_tr, evaluate on D_ev --------------------------
    model_specs = resolve_models(cfg)
    run_info["models"] = model_specs
    # Common propensity g_hat, fitted once on D_tr. Every candidate is ranked
    # and every Phase 2 quantity is computed with this single g_hat, so
    # differences in policy value reflect the induced policy and not the
    # assignment model. Models that also estimate g natively (Dragonnet,
    # C-XGBoost (treg)) get their native-g policy value as a sensitivity
    # analysis only.
    prop_model = make_propensity(cfg).fit(trainX, trainT)
    g_ev = prop_model.predict_proba(testX)[:, 1]
    g_po = prop_model.predict_proba(policyX)[:, 1]

    fitted, d, pol_ev = {}, {}, {}
    for name, params in model_specs.items():
        print(f"\n### {name}")
        start = time.time()
        model = build_model(name, params, propensity_model=make_propensity(cfg))
        fit_model(model, name, params, trainX, trainT, trainY)
        fitted[name] = model
        pred = model.predict(testX)
        d[name] = evaluator.evaluation_metrics(
            y_pred_0=pred['y_0_hat'],
            y_pred_1=pred['y_1_hat'],
            tau_pred=pred.get('tau_hat'),
            propensity=g_ev,
            X=testX_named, Y=testY, T=testT,
            random_state=42,
        )
        if base_model_name(name, params) in NATIVE_PROPENSITY_MODELS:
            nat = evaluator.evaluation_metrics(
                y_pred_0=pred['y_0_hat'], y_pred_1=pred['y_1_hat'],
                tau_pred=pred.get('tau_hat'),
                propensity=pred['propensity_score'],
                X=testX_named, Y=testY, T=testT, random_state=42)
            d[name]["native_propensity_sensitivity"] = {
                "note": "policy value under the model's own propensity head; "
                        "sensitivity only, not used for ranking",
                "policy_value": nat["policy_value"],
                "policy_value_ci_lower": nat["policy_value_ci_lower"],
                "policy_value_ci_upper": nat["policy_value_ci_upper"],
                "max_smd_weighted": nat["balance"]["max_smd_weighted"],
                "share_outside_overlap": nat["share_outside_overlap"]}
        pol_ev[name] = induced_policy(pred, evaluator)
        save_histogram(pred, name, plots_dir)
        r = d[name]
        print(f"Fit + evaluation time: {time.time() - start:.1f}s")
        print("Poor factual fit: ", r['poor_factual_fit'])
        print("Degenerate policy:", r['degenerate_policy'])
        print("Policy value:", round(r['policy_value'], 3))
        print(f"RMSE_0: {round(r['rmse_t0'], 3)} | RMSE_1: {round(r['rmse_t1'], 3)}")

    # Constant reference rules (treat-all and treat-none by IPW with the
    # common propensity; current practice by the observed mean, as in Phase 2).
    references_ci = evaluator.reference_policies(g_ev, testY, testT, random_state=42)
    references = {k: v["value"] for k, v in references_ci.items()}
    print("\n### Reference policies (evaluation split)")
    for k, v in references_ci.items():
        print(f"{k:17s}: {v['value']:.3f} [{v['ci_lower']:.3f}, {v['ci_upper']:.3f}]")

    print("\n### Evaluation/Analysis")
    table = pd.DataFrame({k: extract_row(v) for k, v in d.items()}).T
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(table)
    table.to_csv(os.path.join(output_dir, "phase1_evaluation.csv"))
    with open(os.path.join(output_dir, "phase1_evaluation.json"), "w") as f:
        json.dump({"models": d, "reference_policies": references_ci}, f, indent=2)

    selection = CausalEvaluator.select_best_model(d)
    best = selection["selected_model"]
    sel_sens = selection_sensitivity(d, evaluator.outcome_direction)
    eligible = [m for m, r in d.items() if r["eligible_for_ranking"]]
    paired = (paired_policy_differences({m: pol_ev[m] for m in eligible}, best,
                                        testY, testT, g_ev, evaluator)
              if best is not None else {})
    with open(os.path.join(output_dir, "phase1_selection.json"), "w") as f:
        json.dump({"selected_model": best,
                   "selection_status": selection["selection_status"],
                   "runner_up": selection["runner_up"],
                   "rate_agrees_with_policy_value":
                       selection["rate_agrees_with_policy_value"],
                   "paired_differences_vs_selected": paired,
                   "selection_sensitivity": sel_sens}, f, indent=2)
    print("\nSelection status:", selection["selection_status"])
    print("Selected model M*:", best, "| runner-up:", selection["runner_up"])
    print("RATE agrees with policy value:", selection["rate_agrees_with_policy_value"])
    if best is None:
        raise SystemExit("No eligible model; Phase 2 cannot run.")

    # ---- Phase 1 LLM report -------------------------------------------------
    ranking = selection["ranking"]
    elig_rank = ranking[ranking["eligible"]].sort_values("rank")
    prompt_selection = {
        "selected_model": best,
        "runner_up": selection["runner_up"],
        "selection_status": selection["selection_status"],
        "rate_agrees_with_policy_value": selection["rate_agrees_with_policy_value"],
        "highest_rate_model": str(elig_rank.sort_values("rate", ascending=False)
                                  .iloc[0]["model"]),
        "eligible_ranking": [str(m) for m in elig_rank["model"]],
    }
    prompt = build_evaluation_prompt(
        problem_description=problem_description,
        data_description=data_description,
        model_results={m: {k: v for k, v in r.items() if k not in PROMPT_EXCLUDE_EVAL}
                       for m, r in d.items()},
        selection=prompt_selection)
    _write(os.path.join(output_dir, "phase1_prompt.txt"), prompt)
    if llm != "none":
        print(f"\n### Model evaluation analysis ({llm}: {llm_model})")
        report, run_info["llm_checks_phase1"] = generate_checked(
            llm, llm_model, prompt, 1, best=best)
        _write(os.path.join(output_dir, "phase1_report.md"), report)
        print(report)

    # ---- Phase 2: policy development with M* on D_po ------------------------
    print(f"\n### Policy making analysis ({best})")
    # Subgroup cut-offs are fixed on D_ev (quantiles of M*'s benefit score
    # there) and only applied on D_po, as specified in the paper.
    pred_ev = fitted[best].predict(testX)
    tau_ev = np.round(tau_hat(pred_ev), evaluator.tau_decimals)
    b_ev = evaluator.benefit_sign * tau_ev
    q = evaluator.subgroup_quantile
    thresholds = (float(np.quantile(b_ev, q)), float(np.quantile(b_ev, 1 - q)))

    pred = fitted[best].predict(policyX)
    results = evaluator.policy_metrics(
        y_pred_0=pred['y_0_hat'],
        y_pred_1=pred['y_1_hat'],
        tau_pred=pred.get('tau_hat'),
        propensity=g_po,
        X=policyX_named, Y=policyY, T=policyT,
        random_state=42, benefit_thresholds=thresholds,
    )
    if crossfit:
        cf = crossfit_sensitivity(best, model_specs[best], cfg, splits["train"],
                                  splits["policy"], induced_policy(pred, evaluator),
                                  evaluator)
        comp = dict(results["actionability_gate_components"])
        comp["ate_ci_excludes_zero"] = cf["ate_significant"]
        comp["policy_value_signs_agree"] = bool(results["delta_v_ipw"] * cf["delta_v_dr"] >= 0)
        sd_y = float(np.std(policyY, ddof=1))
        delta_cf = abs(results["delta_v_ipw"] - cf["delta_v_dr"]) / sd_y if sd_y > 0 else None
        cf["ipw_dr_disagreement_sd_units"] = delta_cf
        comp["dr_discrepancy_within_threshold"] = bool(
            delta_cf is not None and delta_cf <= evaluator.dr_disagreement_threshold)
        cf["gate_components"] = comp
        results["crossfit_sensitivity"] = cf
        results["actionability_gate_crossfit"] = int(all(comp.values()))
    # Balance remedy as a sensitivity analysis: entropy-balancing weights on
    # D_po replace g_po and EVERY gate input is recomputed with them.
    g_eb = entropy_balance_propensity(policyX_named.values, policyT)
    eb = evaluator.policy_metrics(
        y_pred_0=pred['y_0_hat'], y_pred_1=pred['y_1_hat'], propensity=g_eb,
        tau_pred=pred.get('tau_hat'),
        X=policyX_named, Y=policyY, T=policyT,
        random_state=42, benefit_thresholds=thresholds)
    results["entropy_balancing_sensitivity"] = {
        k: eb.get(k) for k in (
            "ate", "ate_ci_lower", "ate_ci_upper", "delta_v", "delta_v_ci_lower",
            "delta_v_ci_upper", "delta_v_significant", "delta_v_dr",
            "share_outside_overlap", "actionability_gate",
            "actionability_gate_components", "value_flag")}
    results["entropy_balancing_sensitivity"].update({
        "max_smd_weighted": eb["balance"]["max_smd_weighted"],
        "ipw_dr_disagreement_sd_units": eb.get("ipw_dr_disagreement_sd_units"),
        # ESS and maximum of the entropy-balancing ATE weights, by arm
        "weights": eb.get("weights")})
    bal_tab = love_plot(policyX_named, policyT, g_po, evaluator.propensity_clip,
                        os.path.join(plots_dir, "love_plot.png"))
    bal_tab.to_csv(os.path.join(output_dir, "balance_policy_split.csv"), index=False)
    with open(os.path.join(output_dir, "phase2_policy.json"), "w") as f:
        json.dump({"selected_model": best, **results}, f, indent=2)

    print(f"ATE: {_fmt(results['ate'])} "
          f"[{_fmt(results['ate_ci_lower'])}, {_fmt(results['ate_ci_upper'])}]")
    print(f"RATE: {_fmt(results['rate'])} (p = {_fmt(results['rate_p_value'], '.3f')})")
    print(f"CATE high: {_fmt(results['cate_high'].get('cate'))} | "
          f"CATE low: {_fmt(results['cate_low'].get('cate'))}")
    print(f"Delta r_treat: {_fmt(results['delta_r_treat'])} "
          f"({results['current_treat_rate']:.3f} -> "
          f"{results['model_policy_treat_rate']:.3f})")
    print(f"Delta V (IPW): {_fmt(results['delta_v'])} "
          f"[{_fmt(results['delta_v_ci_lower'])}, {_fmt(results['delta_v_ci_upper'])}]"
          f" | Delta V (DR): {_fmt(results['delta_v_dr'])}")
    print(f"max SMD_w: {_fmt(results['balance']['max_smd_weighted'], '.3f')} | "
          f"E-value: {results['evalue'].get('evalue_point')} / "
          f"{results['evalue'].get('evalue_ci_limit')}")
    print("Actionability gate:", results['actionability_gate'],
          results['actionability_gate_components'])

    # ---- Phase 2 LLM report -------------------------------------------------
    prompt = build_policy_prompt(
        problem_description=problem_description,
        model_results={k: v for k, v in results.items() if k not in PROMPT_EXCLUDE_POLICY},
        alpha=int(bool(cfg["actionable"])))
    _write(os.path.join(output_dir, "phase2_prompt.txt"), prompt)
    write_summary(os.path.join(output_dir, "summary.md"), cfg, table, references_ci,
                  selection, best, results, d=d, paired=paired, sel_sens=sel_sens,
                  bal_tab=bal_tab, run_info=run_info)
    if llm != "none":
        print(f"\n### Policy report ({llm}: {llm_model})")
        alpha = int(bool(cfg["actionable"]))
        report, run_info["llm_checks_phase2"] = generate_checked(
            llm, llm_model, prompt, 2, policy=results, alpha=alpha)
        _write(os.path.join(output_dir, "phase2_report.md"), report)
        print(report)
        # The gate is enforced here, not left to the LLM: Section 3 is used
        # only when the effective gate is 1; otherwise Section 4 (redirect),
        # or a fixed statement when the report has none.
        effective = int(alpha == 1 and results["actionability_gate"] == 1)
        header = (f"# Recommendations: {cfg['name']}\n\n"
                  f"Selected model: {best}. Actionability gate A = "
                  f"{results['actionability_gate']}, structural alpha = "
                  f"{alpha}. Generated by {llm} ({llm_model}).\n\n")
        if effective:
            rec = _section(report, 3) or "(no recommendations section in the report)"
        else:
            failed = [k for k, v in results["actionability_gate_components"].items() if not v]
            rec = _section(report, 4) or (
                "## 4. Redirect\n\nRecommendations are withheld: the actionability "
                f"gate is not satisfied (failing criteria: {', '.join(failed) or 'alpha = 0'}).")
            header += "Recommendations were withheld; the redirect section follows.\n\n"
        _write(os.path.join(output_dir, "recommendations.md"), header + rec + "\n")

    with open(os.path.join(output_dir, "run_info.json"), "w") as f:
        json.dump(run_info, f, indent=2, default=str)

    print(f"\nAll outputs written to: {os.path.abspath(output_dir)}")
    return {"evaluation": d, "selection": selection, "selected_model": best,
            "policy": results, "models": fitted}


def main():
    # Reports may contain non-ASCII characters; avoid crashes on consoles with
    # a legacy code page (e.g. cp1252 on Windows) or when output is redirected.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="path to the JSON config")
    ap.add_argument("--data", default=None,
                    help="data file or URL; overrides 'data' in the config")
    ap.add_argument("--output-dir", default=None,
                    help="output folder (default: results/<config folder name>)")
    ap.add_argument("--n-bootstrap", type=int, default=None,
                    help="bootstrap replications; overrides the config")
    ap.add_argument("--llm", choices=["none", "openai", "anthropic"], default=None,
                    help="provider for the LLM interpretive layer (default: "
                         "LLM_PROVIDER in .env, else none; prompts are always saved)")
    ap.add_argument("--llm-model", default=None,
                    help="LLM model id (default: OPENAI_MODEL / ANTHROPIC_MODEL in "
                         ".env, else gpt-4.1 / claude-sonnet-5-5)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.data:
        cfg["data"] = args.data
    if args.n_bootstrap is not None:
        cfg["n_bootstrap"] = args.n_bootstrap

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    llm, llm_model = llm_from_env(args.llm, args.llm_model)

    run_pipeline(cfg, output_dir=args.output_dir, llm=llm, llm_model=llm_model)


if __name__ == "__main__":
    main()
