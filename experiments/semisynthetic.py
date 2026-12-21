"""
Semi-synthetic validation with known potential outcomes.

The real covariates X and the real treatment assignment T of the 401(k) data
are kept, so the confounding and overlap structure is that of the real study;
only the outcomes are simulated (as in Wendling et al., 2018, and the ACIC
data challenges), from

    Y(0) = mu0(X) + eps,   Y(1) = Y(0) + tau(X),   eps ~ N(0, sigma^2),

in units of US$10,000. Because mu0 and tau are known, the true value of every
induced policy is known. For each scenario and replication the full pipeline
is run (new random split and new noise) and the script records

  * whether Phase 1 selects the candidate whose induced policy has the highest
    true value on D_ev, and the regret of the selected one;
  * the true policy contrast of M*'s rule on D_po,
        Delta_V_true = mean_i (pi(x_i) - t_i) * tau(x_i),
    against the decision D = 1{A = 1 and V = 1} (adopt the induced rule);
  * false positives (D = 1 although Delta_V_true <= 0) and the detection
    rate when Delta_V_true > 0.

    python experiments/semisynthetic.py --reps 25

Writes results/semisynthetic/semisynthetic.csv and semisynthetic.md.
"""
import argparse
import contextlib
import copy
import glob
import io
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import (induced_policy, load_config, prepare_data, read_table,  # noqa: E402
                  run_pipeline, split_data)

SIGMA = 3.0   # noise SD, US$10,000; the real net_tfa SD is about 6.4


def standardise(v):
    return (v - v.mean()) / v.std()


def scenarios(df):
    inc, age, educ = (standardise(df[c].astype(float).values) for c in ("inc", "age", "educ"))
    pira, hown = df["pira"].astype(float).values, df["hown"].astype(float).values
    mu0 = 1.0 * inc + 0.5 * age + 0.2 * educ + 0.8 * pira + 0.3 * hown
    return mu0, {
        # most households gain, low-income households lose
        "heterogeneous benefit": 0.8 + 0.8 * inc,
        # qualitative heterogeneity with average effect near zero
        "crossing effects": 1.2 * inc,
        # treatment has no effect: no rule can beat current practice
        "null effect": np.zeros_like(inc),
        # treatment harms everyone
        "uniform harm": np.full_like(inc, -0.6),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="examples/k401/config.json")
    ap.add_argument("--reps", type=int, default=25)
    ap.add_argument("--n-bootstrap", type=int, default=200)
    ap.add_argument("--scenarios", nargs="*", default=None)
    ap.add_argument("--rep-start", type=int, default=0,
                    help="first replication index (replications rep-start .. rep-start+reps-1)")
    ap.add_argument("--exclude-models", nargs="*", default=[],
                    help="candidate models left out (e.g. Dragonnet, for run time)")
    ap.add_argument("--part", default=None,
                    help="write semisynthetic_part<PART>.csv only; combine with --merge")
    ap.add_argument("--merge", action="store_true",
                    help="combine the part files into semisynthetic.csv/.md")
    args = ap.parse_args()

    base = load_config(args.config)
    base["models"] = {m: v for m, v in base["models"].items() if m not in args.exclude_models}
    real = read_table(base["data"]).reset_index(drop=True)
    mu0, taus = scenarios(real)
    names = args.scenarios or list(taus)
    out_dir = os.path.join("results", "semisynthetic")
    os.makedirs(out_dir, exist_ok=True)
    T = real[base["treatment"]["column"]].astype(int).values
    out_csv = os.path.join(out_dir, f"semisynthetic_part{args.part}.csv" if args.part
                           else "semisynthetic.csv")
    if args.merge:
        parts = sorted(glob.glob(os.path.join(out_dir, "semisynthetic_part*.csv")))
        order = {n: i for i, n in enumerate(taus)}
        res = pd.concat([pd.read_csv(f) for f in parts])
        res = res.sort_values(["scenario", "rep"], key=lambda c: c.map(order) if c.name == "scenario" else c)
        res.to_csv(os.path.join(out_dir, "semisynthetic.csv"), index=False)
        for f in parts:
            os.remove(f)
        reps = res.groupby("scenario").size().max()
        write_summary(res, reps, out_dir)
        return
    rows = []
    for sc in names:
        tau = taus[sc]
        for rep in range(args.rep_start, args.rep_start + args.reps):
            rng = np.random.default_rng(10_000 + rep)
            y = mu0 + rng.normal(0, SIGMA, size=len(T)) + T * tau
            df = real.copy()
            df["y_sim"] = y * 10_000
            cfg = copy.deepcopy(base)
            cfg["outcome"] = {"column": "y_sim", "type": "continuous",
                              "direction": "beneficial"}
            cfg["split"] = {**cfg["split"], "seed": 500 + rep}
            cfg["n_bootstrap"] = args.n_bootstrap
            with tempfile.TemporaryDirectory() as tmp, \
                    contextlib.redirect_stdout(io.StringIO()):
                out = run_pipeline(cfg, df=df, output_dir=tmp, crossfit=False)
            # Recover the partitions (same seed and stratification as the run).
            X, Tv, Yv, _ = prepare_data(df, cfg)
            idx = split_data(np.arange(len(Tv)).reshape(-1, 1), Tv, Yv, cfg)
            ev, po = idx["eval"][0].ravel(), idx["policy"][0].ravel()
            ev_X, po_X = X.values[ev], X.values[po]
            from main import CausalEvaluator
            ev_obj = CausalEvaluator(outcome_type="continuous",
                                     outcome_direction="beneficial")
            true_val = {}
            for m, r in out["evaluation"].items():
                if not r["eligible_for_ranking"]:
                    continue
                pol = induced_policy(out["models"][m].predict(ev_X), ev_obj)
                true_val[m] = float(np.mean(mu0[ev] + pol * tau[ev]))
            best = out["selected_model"]
            oracle = max(true_val, key=true_val.get)
            pol_po = induced_policy(out["models"][best].predict(po_X), ev_obj)
            dv_true = float(np.mean((pol_po - T[po]) * tau[po])) * 10_000
            p = out["policy"]
            rows.append({
                "scenario": sc, "rep": rep, "selected_model": best, "oracle_model": oracle,
                "selection_hit": best == oracle,
                "regret": (true_val[oracle] - true_val[best]) * 10_000,
                "true_ate": float(np.mean(tau[po])) * 10_000,
                "ate": p["ate"], "ate_ci_lower": p["ate_ci_lower"],
                "ate_ci_upper": p["ate_ci_upper"],
                "ate_covers_truth": p["ate_ci_lower"] <= float(np.mean(tau[po])) * 10_000
                                    <= p["ate_ci_upper"],
                "delta_v": p["delta_v"], "delta_v_true": dv_true,
                # DR contrast with current practice (reported, not gated)
                "delta_v_dr": p.get("delta_v_dr"),
                "delta_v_dr_ci_lower": p.get("delta_v_dr_ci_lower"),
                "delta_v_dr_ci_upper": p.get("delta_v_dr_ci_upper"),
                "value_flag_dr": int((p.get("delta_v_dr_ci_lower") or 0) > 0),
                "gate_A": p["actionability_gate"], "value_flag_V": p["value_flag"],
                "adopt": int(p["actionability_gate"] == 1 and p["value_flag"] == 1),
            })
            r = rows[-1]
            print(f"{sc} rep {rep}: M* = {best} (oracle {oracle}), A = {r['gate_A']}, "
                  f"V = {r['value_flag_V']}, dV_true = {dv_true:.0f}", flush=True)
            pd.DataFrame(rows).to_csv(out_csv, index=False)

    if not args.part:
        write_summary(pd.DataFrame(rows), args.reps, out_dir)


def write_summary(res, reps, out_dir):
    L = ["# Semi-synthetic validation (401(k) covariates and assignment, simulated outcomes)", "",
         f"{reps} replications per scenario; noise SD = {SIGMA * 10_000:.0f} US$.", "",
         "| Scenario | Selection hit | Median regret | ATE coverage | A = 1 | V = 1 | "
         "Adopt (A=1, V=1) | True Delta V > 0 | False adoptions | Adoptions when true Delta V > 0 | "
         "DR Delta V > 0 significant |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for sc, g in res.groupby("scenario", sort=False):
        pos, neg = g[g.delta_v_true > 0], g[g.delta_v_true <= 0]
        L.append(
            f"| {sc} | {g.selection_hit.mean():.2f} | {g.regret.median():.0f} | "
            f"{g.ate_covers_truth.mean():.2f} | {g.gate_A.mean():.2f} | "
            f"{g.value_flag_V.mean():.2f} | {g.adopt.mean():.2f} | {len(pos)}/{len(g)} | "
            f"{int(neg.adopt.sum())}/{len(neg)} | {int(pos.adopt.sum())}/{len(pos)} | "
            f"{g.value_flag_dr.mean():.2f} |")
    neg_all = res[res.delta_v_true <= 0]
    pos_all = res[res.delta_v_true > 0]
    L += ["", f"Overall: false adoption rate P(adopt | true Delta V <= 0) = "
          f"{neg_all.adopt.mean() if len(neg_all) else float('nan'):.3f} "
          f"({int(neg_all.adopt.sum())}/{len(neg_all)}); detection rate "
          f"P(adopt | true Delta V > 0) = "
          f"{pos_all.adopt.mean() if len(pos_all) else float('nan'):.3f} "
          f"({int(pos_all.adopt.sum())}/{len(pos_all)})."]
    with open(os.path.join(out_dir, "semisynthetic.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
