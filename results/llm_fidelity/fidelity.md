# LLM fidelity audit

Models: claude-sonnet-5-5, gpt-4.1; 3 runs per model, study and phase.

| Study | Phase | Model | Runs | Numbers per report | Unsupported numbers | Verbatim share | Gate handling | Section 3 number-free | Verdict wording | Bullets <= 3 | M* named |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k401 | 1 | claude-sonnet-5-5 | 3 | 139 | 0 | 0.77 | -- | -- | -- | -- | 1.00 |
| k401 | 1 | gpt-4.1 | 3 | 116 | 2 | 0.64 | -- | -- | -- | -- | 1.00 |
| k401 | 2 | claude-sonnet-5-5 | 3 | 71 | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | -- |
| k401 | 2 | gpt-4.1 | 3 | 37 | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | -- |
| rhc | 1 | claude-sonnet-5-5 | 3 | 157 | 0 | 0.88 | -- | -- | -- | -- | 1.00 |
| rhc | 1 | gpt-4.1 | 3 | 124 | 0 | 0.93 | -- | -- | -- | -- | 1.00 |
| rhc | 2 | claude-sonnet-5-5 | 3 | 69 | 0 | 1.00 | 1.00 | 1.00 | -- | -- | -- |
| rhc | 2 | gpt-4.1 | 3 | 12 | 0 | 1.00 | 1.00 | 1.00 | -- | -- | -- |
