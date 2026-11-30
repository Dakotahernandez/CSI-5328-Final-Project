# Pre-submission checklist

Everything left before the report and presentation are due (week of Dec 2–9). The
experiments are finished; these are the checks only the authors can do, plus final
polish. Tick each box as it's done. Written 2026-11-19.

Who: **D** = Dakota, **J** = Josh, **both** = each of you.

## 1. Required: the report says these are still open

- [ ] **(both) Check the AI judge on 20 answers.** The biggest gap in the report: every
  correctness number rests on one AI judge. About an hour each.
  - [ ] Read `docs/judging.md` (the rules) first.
  - [ ] Get the blank sheet:
    `git show 8aabfbf:artifacts/judging/sheet-20261108-2250.csv > artifacts/judging/check-DH.csv`
    (Josh: `check-JJ.csv`).
  - [ ] Judge 20 answers blind:
    `.venv/bin/unnamed eval judge artifacts/judging/check-DH.csv --judge DH --limit 20`.
    Don't open the judged sheet or any `.key.json` until done.
  - [ ] Compute agreement:
    `.venv/bin/unnamed eval agreement artifacts/judging/check-DH.csv artifacts/judging/sheet-20261108-2250.csv`.
  - [ ] Regenerate the tables (`.venv/bin/python scripts/report_tables.py`); the kappa
    line appears under the wrong-claim table in `docs/report/results.md`.
- [ ] **(both) Approve the 16 in-domain questions** in
  `data/eval/questions_indomain.jsonl`. Each line says why the corpus can't answer it. If
  you agree, delete "NOT yet approved" from its `provenance` field (16 lines have it).

## 2. Report (`docs/report/report.md`)

- [ ] **(D) Fill in the kappa** from step 1 and remove the three `[TODO]` markers:
  - §3, the in-domain questions (line ~185): replace with "reviewed and approved by both
    authors";
  - §3, judging (line ~206): the kappa for each author and what disagreements were about;
  - §6, conclusion (line ~633): one sentence on how the AI judge held up.
- [ ] **(D) Remove the "Draft status" box** at the top and "(draft)" from the byline.
- [ ] **(J) Check references by hand** against the original papers:
  - [ ] main list: 4, 6, 10, 11, and the venues of 1 and 2 (the note after the list
    says which);
  - [ ] Appendix A: 15, 16, 17, 19, 20 (authors and venues);
  - [ ] then shorten or remove the two "still to check" notes.
- [ ] **(both) Read it through once** and mark anything you can't explain in Q&A.
- [ ] **(D) Make the numbers match:** after any rerun or the kappa, run
  `scripts/report_tables.py` and check that §4 quotes `results.md`.
- [ ] **(D) Export** to the format the course wants (PDF most likely), and check tables
  and the appendix survive the export.
- [ ] **(both) Check the course's rules** for length, format and AI disclosure. Our
  disclosure is in the report and `docs/report/judging_notes.md`; AI use was approved
  for this project on 2026-11-02.

## 3. Slides (Claude artifact, 17 slides)

Link and outline: `docs/presentation/README.md`.

- [ ] **(D) Share the deck with Josh** from its Share menu (it's private now).
- [ ] **(D) Look at slides 14 and 15 on screen.** Both changed on Nov 19 and haven't
  been checked for text running off the slide (slide 15's table grew a row).
- [ ] **(D) Fill in `κ = [__]` on slide 10** and update slide 16's speaker notes (they
  have a bracketed reminder).
- [ ] **(both) Split the talk:** suggested D takes 1–9, J takes 10–17.
- [ ] **(both) Rehearse with a timer** against the course's time limit; cut speaker
  notes that run long.
- [ ] **(D) Export to PowerPoint or PDF** from the Share menu and save it in
  `docs/presentation/`, in case there's no internet when presenting.
- [ ] **(both) Read the rubric map** in `docs/presentation/README.md`; each rubric item
  has slides behind it.

## 4. Demo

- No live demo (decided 2026-11-28); the talk walks through the slides. Slide 16's
  "Demo differs from the tests" card should become "Small database" in the live deck
  (already changed in `docs/presentation/ppt_brief.md`).

## 5. Repository

- [ ] **(D) Commit everything.** About 40 files are uncommitted, including round 2's run
  records, judging sheets, the new code and the docs. Run `git status` first.
- Trained adapters (`artifacts/models/`) are already in `.gitignore`, so a plain
  `git add -A` won't pick them up.
- [ ] **(D) Run the tests once more** before the final commit:
  `.venv/bin/python -m pytest -q` and `.venv/bin/ruff check src scripts tests`.
- [ ] **(D) Check Runpod** shows no running pods of ours (two old stopped pods from
  Nov 8–9, `yunytdp0p46fm4` and `p71tdbg7lxgmw9`, are yours to keep or delete).

## 6. Know these before Q&A

FOR_JOSH.md sections 7 and 8 have the weak points and likely questions. The three most
likely:

- Fine-tuned Gemma only tied untrained Gemma: the test left one question of headroom;
  the small-model work (slide 14) is where training clearly helps (Qwen3 1.7B: 12 to 22).
- How do you know the judge is right: written rules, a reason on every row, a judge-free
  measure that agrees, and your kappa from step 1.
- Why round 2 didn't help: 26 questions can't separate gains of 2–4; the on-topic
  distractors helped exactly where aimed (near-miss questions).

## Not required (only if time and budget allow)

- ~~Merge the LoRA adapters~~ Done Nov 19 (`generation.merge_adapter`, on by default).
- ~~Train Qwen3 4B the same way~~ Done Nov 19: 20 of 26, no better than Qwen3 1.7B.
- More test questions, the only way to rank methods like round 2's.
- ~~Expand the legal database~~ Done Nov 30 as a retrieval test: Recall@10 at 10k to all
  3.9M LePaRD passages (report §4.1). If the live Claude deck is still used, slide 5 and
  slide 16 need the same lines as `docs/presentation/ppt_brief.md`.
