# Judging rules for wrong claims (draft)

Agree on these before anyone sees results, then don't change them. The checks catch
invented sources, but only a person can tell whether an answer states the law correctly.

`unnamed eval judging-sheet` writes a shuffled spreadsheet with the system hidden. Fill in
`judgment`, `judge`, and `note` for every row.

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
- Both of you judge the same first 10 rows separately, each in your own copy of the sheet,
  then measure agreement before talking about them:
  `unnamed eval agreement sheet-A.csv sheet-B.csv`. It reports Cohen's kappa over the
  three labels and over the wrong-claim decision alone, and lists each disagreement.
  Report the kappa. Below about 0.6, tighten the rules and judge 10 new rows the same way
  before going on. Then settle the disagreements and copy the agreed labels into one sheet.
- The no-retrieval answers say "(none: this answer used no retrieval)" under sources, so
  they can't be blind. Judge them by rule 4 and say so in the report.
- Record any row you couldn't settle in `note`, and report how many there were.
