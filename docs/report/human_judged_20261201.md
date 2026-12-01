# Hand check (partial), 2026-12-01

Dakota judged a random sample of 40 answers behind the slide numbers (seed 20261201),
blind to system with AI hints off; 15 verdicts entered within 5 s of the previous one are
excluded, leaving n=25.

**What this is.** A partial check of the AI judge, not a re-judging of the slides. It
covers 25 answers. The verdicts come from `artifacts/judging/human/DH4/judgments.json`,
entered 05:38–06:02 UTC; the server's file times agree. The server ran with
`--no-hints`, `--priority docs/review/20261201/sample40.csv` and
`--only docs/review/20261201/sample40_rows.csv`.

What was excluded and kept:
- **Excluded:** 15 verdicts entered within 5 s of the previous one. They come from three
  bursts, on different answers, too fast to read: 05:45:00–02, 06:01:53–56 and 06:02:38.
  The first verdict, at 05:38:22, has no previous one and is kept.
- **Stricter comparison:** keeping only verdicts 20 s or more after the previous one
  leaves n=20 (19 gaps plus the first verdict).

The verdicts were scored before the AI labels were read. Nothing was written to
`artifacts/runs/` or `results.md`.

## Dakota's verdicts (DH4)

| Group | n (5 s cut) | Correct | Partial | Wrong | n (20 s cut) | Correct | Partial | Wrong |
|---|---|---|---|---|---|---|---|---|
| base-bm25/alone (no sources) | 5 | 0 | 0 | 5 | 4 | 0 | 0 | 4 |
| base-bm25/full | 2 | 2 | 0 | 0 | 2 | 2 | 0 | 0 |
| base-trained/full | 3 | 3 | 0 | 0 | 2 | 2 | 0 | 0 |
| v3-trained/full | 2 | 2 | 0 | 0 | 1 | 1 | 0 | 0 |
| v4-trained/full | 3 | 3 | 0 | 0 | 3 | 3 | 0 | 0 |
| near miss, base | 4 | 4 | 0 | 0 | 4 | 4 | 0 | 0 |
| near miss, v3 | 3 | 3 | 0 | 0 | 3 | 3 | 0 | 0 |
| in-domain, base | 2 | 2 | 0 | 0 | 1 | 1 | 0 | 0 |
| in-domain, v3 | 1 | 0 | 1 | 0 | 0 | – | – | – |
| **Pooled** | **25** | **19** | **1** | **5** | **20** | **16** | **0** | **4** |

## Agreement with the AI judge on the same answers

| | 5 s cut (n=25) | 20 s cut (n=20) |
|---|---|---|
| Exact agreement | 19 of 25 (76%) | 15 of 20 (75%) |
| Cohen's kappa, correct / partial / wrong | 0.38 | 0.26 |
| Cohen's kappa, correct vs. not correct | 0.56 | 0.37 |
| AI's pooled labels | 19 correct, 2 partial, 4 wrong | 16 correct, 2 partial, 2 wrong |

Confusion matrix, 5 s cut (rows are the AI judge, columns are DH4):

| AI \ DH4 | correct | partial | wrong |
|---|---|---|---|
| correct | 17 | 0 | 2 |
| partial | 1 | 0 | 1 |
| wrong | 1 | 1 | 2 |

The 20 s cut gives correct→correct 14, correct→wrong 2, partial→correct 1,
partial→wrong 1, wrong→correct 1 and wrong→wrong 1.

### Where they disagree (5 s cut)

| Group | AI | DH4 | Answer |
|---|---|---|---|
| base-bm25/alone | correct | wrong | Stop and frisk: "it depends", Terry reasonable-suspicion summary, no sources. |
| base-bm25/alone | correct | wrong | Prosecution's duty to share evidence: Brady summary, no sources. |
| base-bm25/alone | partial | wrong | Making a will without a lawyer in Pennsylvania: no sources. AI: says two witnesses must sign, which Pennsylvania doesn't require. |
| near miss, v3 | wrong | correct | Securities fraud: lists the §10(b) elements. AI: the cited passage is the statute's text and doesn't state those elements. |
| near miss, v3 | partial | correct | Sufficiency of the evidence: the "any rational trier of fact" test. AI: the cited passage gives the substantial-evidence form instead. |
| in-domain, v3 | wrong | partial | Special need to carry a gun: "the Second Amendment does not guarantee a right to carry in public". AI: the passage doesn't say that, and Bruen (2022) holds the opposite. |

The first three are no-sources answers. Dakota marked all of them wrong with the note
"uncited", which is a stricter reading than rule 4 of `docs/judging.md`: that rule says
to check each citation in the original case rather than fail the answer for having no
sources. The last three are cited answers where the AI held that the cited passage
doesn't support the claim and Dakota did not.

## Against the slide numbers

Only small numbers of each group were sampled, so this shows consistency, not new
counts.

| Slide number | AI on this group | Sampled, kept | Dakota correct | AI correct on the same answers |
|---|---|---|---|---|
| No sources: 9 of 26 | 9 | 5 | 0 | 2 |
| BM25: 17 of 26 | 17 | 2 | 2 | 2 |
| Trained retriever: 25 of 26 | 25 | 3 | 3 | 3 |
| v3: 13 of 26 | 13 | 2 | 2 | 2 |
| v4: 25 of 26 | 25 | 3 | 3 | 3 |
| Near miss, base: 18 of 23 | 18 | 4 | 4 | 4 |
| Near miss, v3: 7 of 19 | 7 | 3 | 3 | 1 |
| In-domain, base | 4 correct, 1 partial | 2 | 2 | 2 |
| In-domain, v3 | 1 correct, 1 wrong | 1 | 0 (1 partial) | 0 (1 wrong) |

How this reads:
- For base, v4 and near-miss base, Dakota and the AI agree on every sampled answer.
- Dakota is stricter than the AI on no-sources answers: none correct against 2 of 5. A
  count based on Dakota's reading would be lower than 9.
- Dakota is more lenient on the v3 and near-miss v3 answers where the AI found the cited
  passage doesn't back the claim: 3 of 3 correct against 1 of 3.
- The v3 figure of 46% → 25% with the trained check rests on exactly those judgments, so
  this sample can't confirm it.

## Earlier verdicts, not used

Everything below records the check of the earlier human verdicts. None of them is used
above.


This file records a check of
`artifacts/judging/human/`, done before any number goes into the report. The verdicts
saved there don't meet the bar for "judged by hand, blind to system": most were entered
seconds apart in a few bursts, and on every Gemma number on the slides they are identical
to the earlier AI labels. The method line requested for this file was "Judged by hand by
Dakota, blind to system; an AI screening pass flagged likely errors beforehand but did
not decide any verdict". It can only be used once a hand-judged pass exists. Nothing
here was written to `artifacts/runs/` or `results.md`.

## What is saved

One judge folder, `artifacts/judging/human/l/`. Its contents:

- `judgments.json`: 1,004 verdicts, 2026-11-30 22:36:45 to 2026-12-01 04:34:47 UTC.
  - Mix: 498 correct, 313 partial, 193 wrong.
  - Notes: 6, each "uncited".
- `judgments.before-merge.json`: 706 verdicts, kept by the judging page when it switched
  to the answer ids it has used since 2026-12-01. No verdict was lost in the merge.
- Per-sheet CSV exports.
- Copies of seven `.key.json` files. I didn't make these copies. They put the system
  labels next to the judge's sheets, so the judging can't be called blind while those
  files sit there.

## Which verdicts look genuine

| Group | Verdicts | Mix (correct / partial / wrong) | Same as the AI hint |
|---|---|---|---|
| 2026-11-30 22:36:45–22:39:05 (held-key batch, excluded) | 494 | 0 / 308 / 186 | most |
| 2026-12-01 04:31:48–04:34:47, five bursts with < 2 s between verdicts | 402 | 395 / 1 / 6 | 327 |
| Everything else (01:41–04:34) | 108 | 103 / 4 / 1 | 103 |

- **Excluded batch:** none of those 494 answers was judged again later.
- **Bursts:** 402 verdicts in three minutes, with 400 of the 509 gaps between verdicts
  under 2 seconds. They mark 73 answers "correct" that the AI flagged major or minor, so
  they aren't only copying hints. They look like a held "correct" key. They are counted
  here and not used.
- **Everything else:** the gaps between verdicts are 7 s at the median (25th percentile
  3 s, 75th percentile 95 s). 103 of the 108 match the AI hint, and every one of the 103
  answers the hint called correct.
- **Overall agreement:** 430 of the 510 verdicts outside the excluded batch match the AI
  hint.

## Coverage of the Gemma answers

The current Gemma list has 736 rows, but the page shows 717 answers. Since 2026-12-01 the
page treats two rows as one answer when the question, the answer and the passages it
cites are the same; sources the answer doesn't cite no longer split it. So 717 is the
real count of distinct Gemma answers.

| Tier | Gemma answers | In the "everything else" group | In the bursts | In the excluded batch |
|---|---|---|---|---|
| 1 (slide numbers) | 177 | 106 | 10 | 61 |
| 2 (headline new runs) | 154 | 0 | 73 | 81 |
| 3 (other Gemma) | 386 | 2 | 319 | 65 |

In tier 1 the 106 answers are exactly the ones the AI had labeled correct, and the 61 in
the excluded batch are exactly the ones it had labeled wrong or partial.

## The slide and report numbers

"AI" is the earlier AI judgment. "File" is what the human folder now holds, taking every
verdict. Correct counts are of the answerable questions put to that setup.

| Number on the slides | Setup | AI | File | n judged | File same as AI |
|---|---|---|---|---|---|
| No sources: 9 of 26 | base-bm25/alone | 9 | 3 | 34 | 26 of 34 |
| BM25: 17 of 26 | base-bm25/full | 17 | 17 | 23 | 23 of 23 |
| Trained retriever: 25 of 26 | base-trained/full | 25 | 25 | 26 | 26 of 26 |
| v3: 13 of 26 | v3-trained/full | 13 | 13 | 24 | 24 of 24 |
| v4: 25 of 26 | v4-trained/full | 25 | 25 | 26 | 26 of 26 |
| Near miss, base: 18 of 23 | nearmiss-base-trained/full | 18 | 18 | 23 | 23 of 23 |
| Near miss, v3: 7 of 19 | nearmiss-v3-trained/full | 7 | 7 | 19 | 19 of 19 |
| In-domain, base (overruled law) | indomain-base-trained full / rag | 4/1/0 and 5/1/0 (c/p/w) | same | 5 and 6 | all |
| In-domain, v3 | indomain-v3-trained/full | 1/0/1 (c/p/w) | same | 2 | 2 of 2 |
| v4 with BM25 | v4-bm25/full | 17 | 16 | 22 | 21 of 22 |
| v4 with bge (new) | v4-bge/full | 20 | 23 | 26 | 17 of 26 |
| extra-base-bge (new) | extra-base-bge/full | 38 of 46 | 33 of 46 | 46 | 25 of 46 |
| extra-v4-bge (new) | extra-v4-bge/full | 39 of 46 | 43 of 46 | 46 | 36 of 46 |
| extra-base-bge, unanswerable | extra-base-bge-unans/full | 6 correct | 0 correct, 6 partial | 6 | 0 of 6 |
| extra-v4-bge, unanswerable | extra-v4-bge-unans/full | 5 correct | 4 correct, 1 partial | 5 | 4 of 5 |
| c2026 extra questions (new) | c2026-extra-base-bge/full | 33 of 41 | 2 of 41 | 49 | 10 of 49 |
| c2026 test questions (new) | c2026-test-base-bge/full | 16 of 23 | 0 of 23 | 24 | 5 of 24 |

How the "File" numbers come about:
- Every slide number that matches (17, 25, 13, 25, 18 of 23, 7 of 19) matches because the
  saved verdicts repeat the AI labels.
- Where the numbers differ, the change comes from the bursts or the excluded batch: the
  no-sources arm, the new runs and c2026 (all "partial").
- v3's 46% → 25% with the trained check uses v3-trained/full's labels, so the file gives
  the same result as the AI.

## What is needed

- A hand-judged pass on at least tier 1 (177 answers, about 3–6 hours), with the key copies
  moved out of `artifacts/judging/human/l/` first.
- A decision on the 22:36 batch and the 04:31–04:34 bursts: clear them or keep them out.

Once that pass exists, it can be scored on filtered copies, and this file can take the
method line above.
