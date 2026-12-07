# Dev winner, written before any held-out answer was graded (2026-12-03, about 2:13 PM Central)

AI first-pass grades (Claude) on the 55 dev questions and the 16 in-domain refusal-check questions.
Rules from docs/judging.md; cause codes as in artifacts/judging/iter1_dev_ai_grades.json.

| Arm | Dev correct (of 42 answerable) | Dev partial or wrong | In-domain partial or wrong | In-domain declined (of 16) | Handled correctly, dev + in-domain (of 71) |
|---|---|---|---|---|---|
| base, default  | 25 | 9 | 3 (Dec 1 run) | 8 (Dec 1 run) | — |
| base, focused  | 29 | 5 | 5 | 7 | 52 |
| base, focused2 | 26 | 6 | 2 | 8 | 53 |
| v4, default    | 25 | 9 | 3 (Dec 1 run) | 8 (Dec 1 run) | — |
| v4, focused    | 28 | 5 | 6 | 6 | 50 |
| v4, focused2   | 26 | 6 | 1 | 9 | 54 |

Neither variant wins on every rule. "focused" answers 2–3 more dev questions correctly, but on the
in-domain refusal check it is worse than the default prompt (more partial or wrong answers, fewer
declines), mostly from its forced "Yes/No" opening. "focused2" has fewer partial-or-wrong answers in
total (base 8 vs. 10, v4 7 vs. 11), declines at least as often as the default prompt on the in-domain
check, and handles more of the 71 questions correctly for both models.

**Winner: focused2.** The rule says no worse on refusals including in-domain, and only focused2 meets
that. Held-out grading covers the default prompt and focused2 only, for both models.
