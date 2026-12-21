"""
Repeated-split stability analysis.

Re-runs the whole pipeline (training, Phase 1 selection, Phase 2) over many
random 60/20/20 partitions and records, per split, the selected model, the
gate A, the value flag V and the key diagnostics. No LLM is called.

    python experiments/repeated_splits.py --config examples/k401/config.json --n-splits 50

Writes results/<study>/repeated_splits.csv and repeated_splits.md.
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
from main import load_config, read_table, run_pipeline, study_slug  # noqa: E402


def one_split(cfg, df, seed, n_bootstrap):
    c = copy.deepcopy(cfg)
    c["split"] = {**c["split"], "seed": int(seed)}
    c["n_bootstrap"] = n_bootstrap
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        out = run_pipeline(c, df=df, output_dir=tmp, crossfit=False)
    p = out["policy"]
    return {
        "seed": seed,
        "selected_model": out["selected_model"],
        "selection_status": out["selection"]["selection_status"],
        "gate_A": p["actionability_gate"],
        "value_flag_V": p["value_flag"],
        "ate": p["ate"], "ate_significant": p["ate_significant"],
        "delta_v": p["delta_v"], "delta_v_significant": p["delta_v_significant"],
        "delta_v_direction": p["delta_v_direction"],
        "delta_v_dr": p["delta_v_dr"],
        "delta_v_dr_ci_lower": p["delta_v_dr_ci_lower"],
        "delta_v_dr_ci_upper": p["delta_v_dr_ci_upper"],
        "delta_v_dr_significant": bool(p["delta_v_dr_ci_lower"] > 0
                                       or p["delta_v_dr_ci_upper"] < 0),
        "delta": p["ipw_dr_disagreement_sd_units"],
        "smd_w_max": p["balance"]["max_smd_weighted"],
        "share_outside_overlap": p["share_outside_overlap"],
        "rate": p["rate"], "rate_significant": p["rate_significant"],
        **{f"gate_{k}": v for k, v in p["actionability_gate_components"].items()},
    }


def summarise(df, name):
    q = lambda s: f"{s.median():.4g} [{s.quantile(0.05):.4g}, {s.quantile(0.95):.4g}]"
    L = [f"# Repeated splits: {name}", "",
         f"{len(df)} random 60/20/20 splits (seeds {df.seed.min()}-{df.seed.max()}).", "",
         "Selected model: " + ", ".join(f"{m} {c}/{len(df)}"
                                        for m, c in df.selected_model.value_counts().items()), "",
         f"Gate A = 1: {df.gate_A.sum()}/{len(df)}; value flag V = 1: "
         f"{df.value_flag_V.sum()}/{len(df)}; A = 1 and V = 1: "
         f"{int(((df.gate_A == 1) & (df.value_flag_V == 1)).sum())}/{len(df)}.", "",
         "Failing gate criteria (count of splits): " + ", ".join(
             f"{c[5:]} {int((~df[c].astype(bool)).sum())}"
             for c in df.columns if c.startswith("gate_") and c != "gate_A"), "",
         "Median [5th, 95th percentile] across splits:", "",
         f"- ATE: {q(df.ate)} (significant in {int(df.ate_significant.sum())}/{len(df)})",
         f"- Delta V: {q(df.delta_v)} (significant in "
         f"{int(df.delta_v_significant.fillna(False).astype(bool).sum())}/{len(df)})",
         f"- Delta V (DR): {q(df.delta_v_dr)} (significant in "
         f"{int(df.delta_v_dr_significant.sum())}/{len(df)}; significant in the "
         f"same direction as Delta V (IPW) in "
         f"{int((df.delta_v_dr_significant & df.delta_v_significant.fillna(False).astype(bool) & (np.sign(df.delta_v_dr) == np.sign(df.delta_v))).sum())}/{len(df)})",
         f"- delta: {q(df.delta)}",
         f"- max weighted SMD: {q(df.smd_w_max)}",
         f"- RATE: {q(df.rate)} (significant in "
         f"{int(df.rate_significant.fillna(False).astype(bool).sum())}/{len(df)})"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-splits", type=int, default=50)
    ap.add_argument("--n-bootstrap", type=int, default=200)
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--exclude-models", nargs="*", default=[],
                    help="candidate models left out (e.g. Dragonnet, for run time)")
    ap.add_argument("--part", default=None,
                    help="write repeated_splits_part<PART>.csv only, so that seed "
                         "ranges can run in parallel; combine them with --merge")
    ap.add_argument("--merge", action="store_true",
                    help="combine the part files into repeated_splits.csv/.md")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["models"] = {m: v for m, v in cfg["models"].items() if m not in args.exclude_models}
    out_dir = os.path.join("results", study_slug(cfg))
    os.makedirs(out_dir, exist_ok=True)
    if args.merge:
        parts = sorted(glob.glob(os.path.join(out_dir, "repeated_splits_part*.csv")))
        res = pd.concat([pd.read_csv(f) for f in parts]).sort_values("seed")
        res.to_csv(os.path.join(out_dir, "repeated_splits.csv"), index=False)
        for f in parts:
            os.remove(f)
        with open(os.path.join(out_dir, "repeated_splits.md"), "w", encoding="utf-8") as f:
            f.write(summarise(res, cfg["name"]))
        print(summarise(res, cfg["name"]))
        return
    df = read_table(cfg["data"])
    out_csv = os.path.join(out_dir, f"repeated_splits_part{args.part}.csv" if args.part
                           else "repeated_splits.csv")
    rows = []
    for k in range(args.n_splits):
        seed = args.first_seed + k
        rows.append(one_split(cfg, df, seed, args.n_bootstrap))
        r = rows[-1]
        print(f"seed {seed}: M* = {r['selected_model']}, A = {r['gate_A']}, "
              f"V = {r['value_flag_V']}", flush=True)
        res = pd.DataFrame(rows)
        res.to_csv(out_csv, index=False)
    if args.part:
        return
    with open(os.path.join(out_dir, "repeated_splits.md"), "w", encoding="utf-8") as f:
        f.write(summarise(res, cfg["name"]))
    print(summarise(res, cfg["name"]))


if __name__ == "__main__":
    main()
