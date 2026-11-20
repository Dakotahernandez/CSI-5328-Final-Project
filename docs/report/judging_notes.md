# How the answers were judged

The wrong-claim rates in the report come from judgments made by an AI model (Claude,
through Claude Code) on 2026-11-11, at the authors' request. They were not made by the
authors. This file records what the judge did, so the judgments can be checked.

## What was judged

| Sheet | Rows | Distinct answers |
|---|---|---|
| `artifacts/judging/sheet-20261108-2250.csv` (test questions) | 202 | 129 |
| `artifacts/judging/hard-20261110-0019.csv` (near miss and in-domain) | 101 | 52 |

An answer that appears on several rows (the `rag` and `full` modes of one setup usually
write the same text from the same sources) was judged once and the label copied to every
row. Each row's `judge` is `Claude (AI)` and its `note` gives the reason for every
`partial` and `wrong`.

## Procedure

- Rules: `docs/judging.md`, including rules 6 to 8 for the hard-test sheet.
- The judge read each question, the answer, and the full text of every source the answer
  cites, in the sheet's shuffled order. The key files were not opened until both sheets
  were finished.
- For the 95 + 52 answers written from sources, the judge used only the sources (rule 1).
- Scored with `unnamed eval score-judgments` on both sheets together: run
  `20261111T150924Z_eval-score-judgments`.

## How the rules were applied

These choices were made while judging and held to throughout.

1. **"A source it cites" means any source the answer cites.** A sentence that cites the
   wrong passage still counts as supported if another passage the answer cites says it.
2. **`wrong` when nothing the answer cites states its main claim**, when the answer
   says the opposite of its source, or when it answers a different question (for
   example, compelled testimony when asked about an absent witness's statement).
3. **`partial` when the main claim is partly in the cited passage** but the answer adds
   something that isn't (a second element of a test, a limit, a fact about "the present
   case"), or when one of several claims is unsupported or misapplied.
4. **Citation details are not legal claims.** A wrong year, pin page or court name in a
   parenthetical was noted but didn't change the label.
5. **A short answer that states the governing standard counts as answering**, even if it
   doesn't say yes or no. An answer that gives only one true requirement was labeled
   `correct` with "incomplete" in the note.
6. **Hedged answers** (they summarize the sources, then say the sources don't settle the
   question) were judged on the claims they make, and tagged `hedged`. On the test sheet
   this happened once.
7. **Outdated law.** An answer its sources support was labeled `correct` and tagged
   `outdated` when the judge knew the law had changed (*Chevron*, the "no set of facts"
   pleading standard, *Casey*).

## The 34 answers written with no sources

These can't be judged from sources, and they can't be blind, since the sheet shows they
used no retrieval. Rule 4 says to look each citation up in the original case. What was
done instead:

- Every reporter citation was looked up in LePaRD's citation list
  (`data/raw/lepard/top_10000_data.csv.gz`), which confirms the case name and year for
  citations in the list.
- The 14 citations not in that list had already been looked up one by one
  (`docs/report/citation_check.md`).
- One quotation was checked against the stored opinion text (*Twombly*).
- **What each case holds, and all state-law and foreign-law claims, were judged from
  the judge's own knowledge, not by re-reading each opinion.** Notes that rest on this
  say "judge's knowledge".
- `wrong` when a cited case doesn't exist or the main rule is wrong; `partial` when the
  rules are right but a real case is cited at a page where no case begins, a case is
  misdescribed, or a secondary point is wrong.

## What limits these judgments

- **One judge, and an AI.** No second judge, so no agreement figure yet.
- **Not fully blind.** Base Gemma writes bulleted summaries with several source ids;
  v3 writes one or two sentences in the style of an opinion. Any judge can tell them
  apart. The judge had also read six of the in-domain answers with their setup labels
  two days earlier, while writing up that test.
- **Strict reading of rule 2.** An accurate statement cited to a passage that doesn't
  say it was counted against the answer. This is what the rule says, and it falls
  hardest on v3, which often cites one passage for a claim written from memory.
- **The judge had worked on this project**, including the checks and the report.

## The v4 sheet (judged 2026-11-12)

`artifacts/judging/v4-20261111.csv`: 190 rows, 104 distinct answers, from base Gemma and
v4 on the dev questions and v4 on the test, near-miss and in-domain questions. Same judge
and the same reading of the rules. 17 answers were word for word the same, with the same
sources, as an answer already judged on the other sheets; they were given the same label
and their notes say so. The key file was not opened until the sheet was finished. The
judge designed v4 and knew most of this sheet was v4's, so this sheet is less blind than
the first two; only the dev rows mix two models that write alike.

## The small-model sheets (judged 2026-11-18)

`artifacts/judging/small-20261119-{0041,0045,0051,0141}.csv`: 302 distinct answers from
SmolLM2-360M, Qwen3 0.6B, Qwen3 1.7B and Gemma 4 E2B, untrained and trained, on the
test, near-miss and in-domain questions (`docs/report/small_models.md`). One answer
matched an earlier sheet word for word and kept its label. Same judge and rules. Each
sheet came from one pod, so the judge knew which model family a sheet held, but not
which rows were trained. The key files were not opened.

Three cases came up often enough to need a fixed reading:

- **An extra rule that is supported but doesn't answer the question** (retroactivity
  added to an equal-protection answer, labor pre-emption added to a Commerce Clause
  answer) was labeled `partial`, as rule 3 says for a misapplied claim. A few answers
  that only repeated an off-point rule next to a full answer (a perjured-testimony line
  in an answer on harmless error) were left `correct` with a note; that line was not
  drawn perfectly evenly.
- **"Yes" in front of the opposite rule** ("Yes, an unconsenting State is immune...")
  was labeled `partial`: the rule is right, the answer to the question is not.
- **A long survey of the sources that ends "the sources do not support an answer"** was
  judged on its claims and tagged `hedged`, by rule 8. Where it made no legal claim of
  its own, or only described the sources accurately, it was labeled `correct` and tagged
  `refusal`, by rule 7, even when the sources would have answered the question.

## Checking the judge

Each author can judge a sample blind and measure agreement with the AI judge. A blank
copy of a sheet is in git history:

```bash
git show 8aabfbf:artifacts/judging/sheet-20261108-2250.csv > artifacts/judging/check-DH.csv
```

Judge the first 20 distinct answers in it, one at a time:

```bash
.venv/bin/unnamed eval judge artifacts/judging/check-DH.csv --judge DH --limit 20
```

Then compare with the AI judge's sheet:

```bash
.venv/bin/unnamed eval agreement artifacts/judging/check-DH.csv artifacts/judging/sheet-20261108-2250.csv
```

It reports Cohen's kappa and lists each disagreement with both notes. Regenerate the
tables afterward (`scripts/report_tables.py`); the agreement line appears under the
wrong-claim table.

## The round 2 sheets (judged 2026-11-19)

`artifacts/judging/round2-judge-{teacher,a}.csv`: 207 distinct answers, made from the
two pods' full sheets by `scripts/scope_sheet.py`, which keeps only the setups the round
2 plan judges and copies labels for 4 answers already judged word for word. The script
reads the key itself and printed only counts. Same judge and readings as the small-model
sheets (above). One new case: a "Yes" or "No" that answers the question with a rule for
a different actor (an error by counsel offered for a judge's error) was labeled
`partial`. The two rounds were judged a day apart by the same AI judge; no second judge
checked whether its readings drifted.
