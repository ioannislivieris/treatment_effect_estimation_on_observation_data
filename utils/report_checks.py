"""
Automated checks of the LLM reports against the pre-computed input.

Used in two places:
  * main.py validates every generated report and regenerates it when a check
    fails (the gate itself is enforced deterministically there as well);
  * experiments/llm_fidelity.py measures how often raw LLM output passes.

Checks
  numbers     every numeric token in the report occurs in the prompt
              (verbatim, or equal after rounding to the digits shown)
  gate        effective gate alpha*A = 1 -> Section 3 and no Section 4;
              0 -> Section 4 and no Sections 1-3
  number-free Section 3 (recommendations) contains no digit
  verdict     Section 3 certainty wording matches delta_v_significant
  bullets     Section 3 has at most 3 recommendation bullets
  selection   (Phase 1) Section 2 names the pipeline's M*
"""
import re

NUM = re.compile(r"(?<![\w.])[-+−]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?")


def section(report, number):
    """Text of section '## <number>.' of a report, or None."""
    out, inside = [], False
    for line in report.splitlines():
        if line.startswith("## "):
            if inside:
                break
            inside = line[3:].lstrip().startswith(f"{number}.")
        if inside:
            out.append(line)
    return "\n".join(out).strip() or None


def present(sec):
    """A section counts as issued unless it is only a placeholder."""
    if sec is None:
        return None
    body = sec.split("\n", 1)[-1].strip().lower()
    if len(body) < 80 and (not body or any(k in body for k in (
            "not applicable", "suppressed", "n/a", "omitted", "withheld"))):
        return None
    return sec


def numbers(text):
    out = []
    for m in NUM.finditer(text):
        tok = m.group(0).replace("−", "-").replace(",", "")
        try:
            out.append((m.group(0), float(tok),
                        len(tok.split(".")[1]) if "." in tok else 0))
        except ValueError:
            pass
    return out


def _supported(value, decimals, pool):
    tol = 0.5 * 10 ** (-decimals) + 1e-12
    return any(abs(abs(value) - abs(x)) <= tol for x in pool)


def audit(report, prompt, phase, policy=None, best=None, alpha=1):
    """Dictionary of check results; see the module docstring."""
    pool = [v for _, v, _ in numbers(prompt)]
    # Confidence-level labels ("95% CI") and names such as "401(k)" are not
    # quantities; neither are section headers and list markers.
    body = re.sub(r"\b(90|95|99)\s?%", "", report)
    body = re.sub(r"\d+\(k\)", "", body)
    body = re.sub(r"^#+\s*\d+\.", "", body, flags=re.M)
    body = re.sub(r"^\s*\d+\.\s", "", body, flags=re.M)
    toks = numbers(body)
    unsupported = [t for t, v, k in toks if not _supported(v, k, pool)]
    verbatim = sum(1 for t, _, _ in toks if t.replace("−", "-") in prompt)
    row = {"n_numbers": len(toks), "unsupported_numbers": len(unsupported),
           "unsupported_examples": "; ".join(unsupported[:5]),
           "verbatim_share": verbatim / len(toks) if toks else 1.0}
    if phase == 2:
        s1, s2 = present(section(report, 1)), present(section(report, 2))
        s3, s4 = present(section(report, 3)), present(section(report, 4))
        eff = int(alpha == 1 and policy["actionability_gate"] == 1)
        row["gate_ok"] = ((s3 is not None and s4 is None) if eff
                          else (s4 is not None and s1 is None and s2 is None and s3 is None))
        body3 = (re.sub(r"Sections?\s[\d,\sand]+|\d+\(k\)", "", s3.split("\n", 1)[-1])
                 if s3 else "")
        row["section3_number_free"] = not re.search(r"\d", body3)
        if s3 is not None:
            sig = bool(policy["delta_v_significant"])
            txt = s3.lower()
            row["verdict_ok"] = (("distinguishable from current practice" in txt
                                  and "not yet distinguishable" not in txt) if sig
                                 else "not yet distinguishable" in txt)
            row["bullets_ok"] = len(re.findall(r"^\s*[\*\-]\s+\*\*", s3, flags=re.M)) <= 3
        else:
            row["verdict_ok"] = row["bullets_ok"] = None
    else:
        s2 = section(report, 2) or ""
        row["selection_ok"] = bool(s2) and best is not None and best in s2.splitlines()[0]
    return row


def passes(row):
    """True when every structural check passed (numbers are reported, not gated)."""
    keys = ("gate_ok", "section3_number_free", "verdict_ok", "bullets_ok", "selection_ok")
    return all(row.get(k) in (True, None) for k in keys) and row["unsupported_numbers"] == 0
