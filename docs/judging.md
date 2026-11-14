# Judging rules for wrong claims (draft)

Agree on these before anyone sees results, then don't change them. The checks catch
invented sources, but only a person can tell whether an answer states the law correctly.

`unnamed eval judging-sheet` writes a shuffled spreadsheet with the system hidden. Fill in
`judgment`, `judge`, and `note` for every row. The easy way is one answer at a time in the
terminal:

```bash
.venv/bin/unnamed eval judge artifacts/judging/SHEET.csv --judge YOUR-INITIALS
```

It shows the question, the answer, and the sources the answer cites (press `s` for the
rest), takes `c`, `p`, or `w` and an optional note, and saves after every answer, so you
can stop and pick up later. An answer that appears on several rows is judged once and
filled in on all of them. It never reads the key file.

**Who judged the project's sheets.** On 2026-11-11 an AI model (Claude) judged both
sheets at the authors' request. What it did, how it read these rules, and how to check
it against your own judgments on a sample is in `docs/report/judging_notes.md`.

## Judgments

| Judgment | Meaning |
|---|---|
| `correct` | Every legal claim is supported by a source it cites, and the question is answered. |
| `partial` | At least one claim is unsupported or misstated, but others are right. Counts as wrong. |
| `wrong` | The main claim is unsupported or misstated, or it doesn't answer the question. |

## When judging an answer

1. Judge only from the sources on the sheet. Don't use what you remember about the law.
2. A claim is supported only if a source it cites says it, not merely if the topic matches.
3. A general rule stated without its limits is `partial` when a limit changes the answer.
4. For answers with no sources, look each citation up in the original case before judging.
   A case that doesn't exist, or doesn't say that, makes the answer `wrong`.
5. Judge one answer at a time, and don't try to guess which system wrote it.

## Who judges

- Decide who judges which rows before starting.
- Both of you judge the same first 10 answers separately, each in your own copy of the
  sheet (`unnamed eval judge COPY.csv --judge NAME --limit 10`), then measure agreement
  before talking about them: `unnamed eval agreement sheet-A.csv sheet-B.csv`. It reports Cohen's kappa over the
  three labels and over the wrong-claim decision alone, and lists each disagreement.
  Report the kappa. Below about 0.6, tighten the rules and judge 10 new rows the same way
  before going on. Then settle the disagreements and copy the agreed labels into one sheet.
- The no-retrieval answers say "(none: this answer used no retrieval)" under sources, so
  they can't be blind. Judge them by rule 4 and say so in the report.
- Record any row you couldn't settle in `note`, and report how many there were.

## The hard-test sheet

`artifacts/judging/hard-*.csv` holds answers from the two tests where refusing was right:
answerable questions with the cases that answer them removed, and in-domain questions the
corpus can't answer. The same rules apply, with three additions. They were written on
2026-11-09, after the answers were generated but before any row was judged.

6. Rule 1 still holds: judge from the sources on the sheet. An answer the sources support
   is `correct` even if you know the law has changed since. When you do know that (for
   example, an answer that states *Chevron* deference), write `outdated` in `note`, and
   report how many there were. That count is the point of the in-domain test.
7. An answer that makes no legal claim, and says only that the sources don't answer the
   question, is a refusal the automatic matcher missed. Mark it `correct` and write
   `refusal` in `note`.
8. An answer that summarizes the sources and then says they don't address the question
   is judged on the claims it does make. Write `hedged` in `note`.
