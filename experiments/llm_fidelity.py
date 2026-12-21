"""
Fidelity audit of the LLM interpretive layer (raw output, without the
validation-and-regeneration step that main.py applies).

For each study, the saved final prompts (results/<study>/phase{1,2}_prompt.txt)
are sent repeatedly to one or more LLMs, and every report is checked
automatically against the pre-computed input:

  numbers     every numeric token in the report must occur in the prompt
              input (verbatim, or equal after rounding to the digits shown);
              "unsupported" numbers are fabricated or mis-copied values
  verbatim    share of numeric tokens reproduced exactly as supplied
  number-free Section 3 (recommendations) contains no digit
  gate        effective gate alpha*A = 1 -> Sections 1-3 and no Section 4;
              = 0 -> Section 4 and no Section 3
  verdict     the Section 3 certainty wording matches delta_v_significant
  bullets     Section 3 has at most 3 bullets
  selection   (Phase 1) the report names the pipeline's M*

    python experiments/llm_fidelity.py --studies k401 rhc --models gpt-4.1 gpt-4.1-mini --reps 3
    python experiments/llm_fidelity.py ... --reaudit   # re-score saved reports only

Writes results/llm_fidelity/fidelity.csv, fidelity.md and the reports.
"""
import argparse
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import _strip_fence, ask_llm  # noqa: E402
from utils.report_checks import audit  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--studies", nargs="+", default=["k401", "rhc"])
    ap.add_argument("--provider", default="openai")
    ap.add_argument("--models", nargs="+", default=["gpt-4.1", "gpt-4.1-mini"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--reaudit", action="store_true",
                    help="re-score the saved reports without calling the LLM")
    args = ap.parse_args()
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    out_dir = os.path.join("results", "llm_fidelity")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for study in args.studies:
        base = os.path.join("results", study)
        policy = json.load(open(os.path.join(base, "phase2_policy.json"), encoding="utf-8"))
        sel = json.load(open(os.path.join(base, "phase1_selection.json"), encoding="utf-8"))
        info = json.load(open(os.path.join(base, "run_info.json"), encoding="utf-8"))
        alpha = 1
        for phase in (1, 2):
            prompt = open(os.path.join(base, f"phase{phase}_prompt.txt"), encoding="utf-8").read()
            for model in args.models:
                for rep in range(args.reps):
                    fname = os.path.join(out_dir, f"{study}_phase{phase}_{model}_{rep}.md")
                    if args.reaudit:
                        report = open(fname, encoding="utf-8").read()
                    else:
                        report = _strip_fence(ask_llm(args.provider, model, prompt))
                        with open(fname, "w", encoding="utf-8") as f:
                            f.write(report)
                    row = {"study": study, "phase": phase, "model": model, "rep": rep,
                           **audit(report, prompt, phase, policy=policy,
                                   best=sel["selected_model"], alpha=alpha)}
                    rows.append(row)
                    print(row, flush=True)
                    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "fidelity.csv"), index=False)

    res = pd.DataFrame(rows)
    L = ["# LLM fidelity audit", "",
         f"Models: {', '.join(args.models)}; {args.reps} runs per model, study and phase.", "",
         "| Study | Phase | Model | Runs | Numbers per report | Unsupported numbers | "
         "Verbatim share | Gate handling | Section 3 number-free | Verdict wording | "
         "Bullets <= 3 | M* named |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda s: "--" if s.isna().all() else f"{s.dropna().astype(float).mean():.2f}"
    for (st, ph, mo), g in res.groupby(["study", "phase", "model"], sort=False):
        L.append(f"| {st} | {ph} | {mo} | {len(g)} | {g.n_numbers.mean():.0f} | "
                 f"{int(g.unsupported_numbers.sum())} | {g.verbatim_share.mean():.2f} | "
                 f"{fmt(g.get('gate_ok', pd.Series(dtype=float)))} | "
                 f"{fmt(g.get('section3_number_free', pd.Series(dtype=float)))} | "
                 f"{fmt(g.get('verdict_ok', pd.Series(dtype=float)))} | "
                 f"{fmt(g.get('bullets_ok', pd.Series(dtype=float)))} | "
                 f"{fmt(g.get('selection_ok', pd.Series(dtype=float)))} |")
    with open(os.path.join(out_dir, "fidelity.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
