# Answer judging page

A local web page for judging the blind answer sheets by hand, one answer at a time.

```bash
python3 tools/judge_ui/serve.py      # opens http://localhost:8765
```

No install needed (Python standard library only). Type your initials in **Judge**, then
judge with the keyboard. Press `?` on the page for the rules and every key.

| Key | Does |
|---|---|
| `1` / `2` / `3` (or `c` / `p` / `w`) | correct / partial / wrong, then the next unjudged answer |
| `o` `r` `h` | toggle the outdated / refusal / hedged note tag (before the judgment) |
| `n` | type a note (Enter saves) |
| `←` `→` | previous / next answer · `u` next unjudged · `x` clear |
| `s` | show the retrieved sources the answer doesn't cite |
| `a` | show or hide the AI first-pass hint |
| `y` (or **Agree with AI**) | give the answer the AI verdict shown on screen, plus its note tags, then the next unjudged answer |

**What it reads.** Every sheet in `artifacts/judging/*.csv`. It never reads a
`.key.json`, so it can't show which system wrote an answer. The same answer on several
rows or sheets is judged once and fills every row.

**AI first pass.** Shown as a hint above the answer, and hidden with `a`. It comes from
`artifacts/judging/<sheet>-aiflags.csv` (`item, ai_verdict, flag, reason`) where one
exists, otherwise from the AI's own `judgment`/`note` columns on older sheets (`wrong`
shows as a major flag, `partial` as minor). It is re-read whenever the page is reloaded.
**Flagged first** puts AI-flagged major errors first. An optional `note` column holds
the AI's tags (`outdated`, `refusal`, `hedged`, ...). When an answer is on several sheets
with AI passes, the newest sheet's pass is shown.

**Agree with AI** (added 2026-12-01). The `y` key and the **Agree with AI** button set
the verdict to the AI verdict on screen (old sheets' `incorrect` counts as `wrong`,
`refused_ok` as `correct`) and copy the AI's note tags if you haven't typed a note. They
only work while the AI hint is visible, so they do nothing after `a` hides it or under
`--no-hints`, where the button is hidden. A held-down key never judges. Every saved
verdict in `judgments.json` now records how it was made: `"via"` is `own`, `agree_ai` or
`near` (the `=` key), and `"ai_verdict"` is the AI verdict that was on screen, if any.
Count `agree_ai` verdicts before reporting the judging as independent of the AI. The
page before this change is kept as `index.before-agree.html`.

**Order.** `docs/review/20261201/priority.csv` (columns: tier, sheet path, row id) is the
default queue, tier by tier; the Sheet menu also offers each tier, all sheets, or one
sheet. Use another file with `--priority PATH`.

**Where judgments go.** Saved to disk after every key press:
`artifacts/judging/human/<JUDGE>/judgments.json`, plus each touched sheet written again as
`artifacts/judging/human/<JUDGE>/<sheet>.csv` in the original columns (`judgment`,
`judge`, `note` filled in). The original sheets and AI columns are never changed. Score
a finished sheet with its original key:

```bash
.venv/bin/unnamed eval score-judgments artifacts/judging/human/DH/SHEET.csv artifacts/judging/SHEET.key.json
.venv/bin/unnamed eval agreement artifacts/judging/human/DH/SHEET.csv artifacts/judging/human/JS/SHEET.csv
```

If the server stops, the page keeps unsaved judgments in the browser and sends them when
it is back.
