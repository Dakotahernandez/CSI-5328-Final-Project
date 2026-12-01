# Josh: catching up on the project

Everything you need to understand the project, explain it in the presentation, and do
your part before it's due. Read this first, then `docs/report/report.md` (the draft
report, about 25 minutes). Every number below comes from `docs/report/results.md`, which
is generated from the run records in `artifacts/runs/`.

Written 2026-11-18; updated 2026-11-19 with the small-model work (5.10, 5.11), Qwen3 4B, and merged adapters. The
proposal's timeline puts the report and presentation in the week
of Dec 2–9.

---

## 1. The project in one paragraph

Language models invent legal citations that look real. In *Mata v. Avianca* (2023),
lawyers were sanctioned for filing a brief with cases ChatGPT made up. We built a legal
question-answering system that is supposed to avoid that: it **retrieves** real passages
from court opinions, has **Gemma 4** answer only from those passages (or refuse), and
**checks** that every citation and quote in the answer is really in what was retrieved.
We trained the retriever, trained Gemma, built the checks, and measured how often each
setup produces wrong or invented claims.

## 2. What we promised (the approved proposal)

The proposal (`docs/proposal/proposal.pdf`) is approved and can't change. It promised:

| Promised | Status |
|---|---|
| A retriever trained on judges' citations (LePaRD) | Done; the clearest win |
| Gemma 4 trained on legal text (CLERC) to answer from passages and refuse without them, following RAFT | Done, in four versions (v1–v4) |
| Automatic checks that block invented citations and quotes | Done, plus a fifth piece we added: a *trained* check |
| Our own ~50 plain-language questions, some unanswerable | 57 questions (43 answerable, 14 not), plus 16 harder ones |
| Baselines: Gemma with no retrieval, standard RAG, BM25 keyword search | Done |
| Metrics: fake-citation rate, wrong-claim rate, refusal rate, Recall@10 | All measured |
| "If wrong claims do not fall, training did not help" | We can answer this honestly (section 5) |

Everything below stays inside that proposal. The parts we added (harder refusal tests,
the v4 fix, the trained check) are extensions of the same contributions, not a new
project.

## 3. How the system works

```
question ──► retriever ──► 10 passages ──► Gemma 4 ──► answer ──► checks ──► shown, or blocked
             (trained)                    (trained)              (rules + trained)
```

1. **Retriever.** Turns the question and all 10,000 passages into vectors and returns
   the 10 closest. Trained so that "the text before a judge quoted something" lands near
   "the passage the judge quoted".
2. **Answer model.** Gemma 4 E4B (a 4-billion-parameter open model from Google) gets the
   question and the 10 passages, each with an id like `[6182418_23]`. It must cite ids,
   or reply exactly "The sources do not support an answer."
3. **Rule-based checks.** Plain code, no model. An answer is blocked unless it cites at
   least one retrieved passage, and every passage id, reporter citation
   (`384 U.S. 436`), short form (`384 U.S. at 444`), case name (`X v. Y`, `In re X`), and
   quotation in it appears in the retrieved text.
4. **Trained support check** (added Nov 14, off by default). A small classifier that
   scores whether each sentence actually says what the passage it cites says.

There is also a plain GUI (React, deliberately bare 1990s-style HTML) and a command line
(`unnamed ask "..."`).

## 4. The data

| Data | What it is | Used for |
|---|---|---|
| **LePaRD** | Millions of places where a judge quoted an earlier opinion. We use the 10,000 most-cited passages (from 4,976 cases, mostly Supreme Court, ending in 2016) and about 2 million citing contexts. | The passage collection, and the retriever's training pairs |
| **CLERC** | Federal opinions, each paired with the paragraph that came next and excerpts of the cases that paragraph cites | Gemma's training examples |
| **Our questions** (`data/eval/questions.jsonl`) | 57 plain-language questions, each answerable one labeled with the cases that answer it. Split once: 23 dev (for choosing), 34 test (scored once). | Testing the whole system |
| **In-domain unanswerable** (`data/eval/questions_indomain.jsonl`) | 16 federal questions the corpus can't answer: law decided after 2016 (e.g. *Loper Bright*, *Dobbs*), topics it doesn't cover, and two false premises ("Why did the Court overturn *Miranda*?") | A harder refusal test |

The corpus ending in 2016 matters later: the system can confidently state law that has
since been overruled.

## 5. What we found, in order

### 5.1 Training the retriever worked (the clearest result)

Recall@10 = how often the passage the judge actually cited is in the top 10 results, on
5,000 held-out citing opinions.

| Retriever | Recall@10 (test) |
|---|---|
| MiniLM, untrained | 0.183 |
| BM25 keyword search | 0.262 |
| MiniLM, trained | 0.361 |
| **BGE base, trained with hard negatives (final)** | **0.451** |

- **Hard negatives** (training against close-but-wrong passages, mined from the first
  trained retriever) gave most of the gain.
- The larger model (BGE, 110M parameters, against MiniLM's 22M) added a little more,
  about the size of the noise.
- Combining with BM25 made every model worse.
- Caveat: the answer experiments used the first trained MiniLM; the BGE upgrade came
  after them.
- **At full scale (Nov 30).** Same 5,000 queries, but with LePaRD's next most-quoted
  passages added, up to all 3.9 million (report §4.1, "At full scale"):

  | Passages | BGE (final) | BM25 |
  |---|---|---|
  | 10,000 | 0.449 | 0.262 |
  | 100,000 | 0.215 | 0.116 |
  | 1,000,000 | 0.085 | 0.046 |
  | 3,919,280 | 0.054 | 0.033 |

  Every retriever drops about eightfold, but BGE stays 1.6–1.9× BM25 at every size. Only
  the exact passage the judge cited counts, so the drop overstates the harm somewhat.
  The answer tests all used the 10,000 passages, so they're unchanged.

### 5.2 The rule-based checks catch every invented source

`scripts/stress_checks.py` plants fakes in 3,000 sets of real passages. The checks
caught every invented citation, short form, case name and altered quote (3,000 of 3,000
each), passed every genuine quote, and wrongly rejected 8 of 3,000 genuine passages.

### 5.3 Without sources, Gemma invents citations (the *Mata* failure)

With no retrieval, base Gemma answered every question, including all 8 unanswerable
ones. It wrote 38 reporter citations; we looked up the 14 not in LePaRD's list by hand
(`docs/report/citation_check.md`). At least 7 of the 38 were wrong: 4 point to a page
where no case begins, and 3 put a real, famous case (*Carroll*, *Ross*, *Ex parte Young*)
at the wrong volume and page.

### 5.4 With sources, Gemma cited only what it was given

On the 34 test questions, no setup with retrieval cited anything outside its sources: 0
of about 830 citations, even with the checks turned off. So the rule-based checks had
almost nothing to block in practice. Their value is as a guarantee (5.2), not a measured
improvement.

### 5.5 Training Gemma: four versions

We fine-tuned Gemma with **LoRA** (small trainable adapter matrices on the attention
layers; the base model stays frozen) following **RAFT**: 80% of training examples show
the cited excerpts among distractor passages with a real answer as the target, and 20%
show only distractors with the refusal as the target. Each version fixed what the
previous one got wrong:

| Version | Training targets | What went wrong |
|---|---|---|
| v1 | Court paragraphs, keeping only sentences that pass the checks | Learned to answer with citations and no explanation |
| v2 | Same, dropping targets with under 25 words of explanation | Trained on chunks of opinion, used on short questions, so it stopped before citing and got blocked |
| v3 | Same, with a plain question (written by base Gemma) as the input | Answered, but often with claims its sources don't contain (below) |
| **v4** | **Base Gemma's own answers, kept only if grounded** | Fixed |

### 5.6 Passing the checks is not being right: v3 got *worse*

Every answer shown was judged for wrong claims: correct, partial (counts as wrong), or
wrong. A claim counts as supported only if a source the answer cites says it.

| Setup (full system, test) | Correct, of 26 answerable | Wrong-claim rate of answers shown |
|---|---|---|
| Base Gemma, no sources | 9 | 68% |
| Base Gemma, BM25 | 17 | 26% |
| **Base Gemma, trained retriever** | **25** | **4%** |
| v3, trained retriever | 13 | 46% |
| v3, BM25 | 8 | 62% |

- **v3 against base Gemma:** base Gemma was right on 12 questions where v3 was not,
  never the reverse (exact McNemar test, p < 0.001).
- **Why v3 failed:** trained on court prose, it learned to *sound* like an opinion: "We
  have held that ... *Case*, 123 U.S. 456, 460 (1990) [id]". The id is real, so the
  checks pass, but the passage often doesn't say what the sentence claims.
- **Proof the cause is the training targets:** only 37% of a court paragraph's content
  words are in the excerpts it cites. The same measure on answers gives base Gemma 0.87
  and v3 0.71.
- **The trained retriever helps on correctness too:** with base Gemma, 25 correct
  answers against 17 with BM25 (p = 0.008).

### 5.7 v4 fixed it

v4 changes only the training targets. Base Gemma answers each training prompt, and its
answer becomes a target only if it:

- passes the checks;
- cites no distractor;
- doesn't hedge;
- has every sentence share at least 60% of its content words with the passages it cites.

When base Gemma refuses because the real excerpts don't answer the question, that is
kept as a refusal example. Of 2,375 prompts, 892 answers were kept and 755 were
refusals.

| Setup | Correct, of 26 answerable |
|---|---|
| Base Gemma, trained retriever | 25 |
| v3, trained retriever | 13 |
| **v4, trained retriever** | **25** |

- **v4 against v3:** 12 questions to 0, p < 0.001.
- **v4 against base Gemma:** no difference. v4 learns from base Gemma's grounded
  answers, and with the trained retriever there was one question of headroom, so it
  couldn't beat it.
- **The honest headline:** *what* the model is trained on decided whether it stayed
  grounded.

### 5.8 Harder refusal tests

| Test | What happened |
|---|---|
| **Unrelated sources** (each question gets another question's search results) | Both models refused all 136 times |
| **Near miss** (the cases that answer are removed, so the sources stay on topic) | Base Gemma still answered 23 of 26, but 18 were judged correct: our answer key missed cases that also answer. v3 was correct on 7, v4 on 18. |
| **In-domain unanswerable** (16 questions) | Declined: v3 14, v4 13, base Gemma 10–11 (not significant). Asked whether courts defer to agencies, the models stated *Chevron* deference, correctly cited, though *Loper Bright* overruled it in 2024. |

So the checks guarantee a source is real and retrieved, not that the law is still good.
Each answer now shows the year of its newest source as a warning.

### 5.9 The trained support check (the newest piece)

This goes after what the rules miss: a real passage cited for something it doesn't say.
Per answer it computes 14 features: word overlap, word-pair overlap, embedding
similarity, and similarity to the closest passage sentence, each as the lowest and the
mean over the answer's sentences; plus sentence counts and four question-fit
similarities. Then it trains classifiers to predict "judged correct".

| Method | Uses the judge's labels | AUC (0.5 = guessing) |
|---|---|---|
| Word overlap alone | no | 0.62 |
| One-class SVM on supported sentence pairs | no | 0.67 |
| Gaussian mixture on unlabeled answers | no | 0.59 |
| Neural network (16 hidden units, Adam) | yes | 0.65 |
| Kernel SVM (RBF) | yes | 0.66 |
| Linear SVM | yes | 0.71 |
| **Logistic regression (the check)** | yes | **0.73** |

- **Testing:** cross-validated with each question's answers held out together, on 459
  judged answers.
- **Simple models won:** with 459 examples, the linear models beat the kernel SVM and
  the network, which overfit.
- **Effect as a check:** v3's wrong-claim rate drops from 46% to 25% for one correct
  answer lost.
- **Where it fails:** it does nothing for base Gemma or v4. Their few errors restate a
  passage faithfully but apply it to a different question, which similarity can't
  detect.

### 5.10 Smaller models trained on Gemma's answers (distillation)

Because base E4B already gets 25 of 26, we used it as a *teacher*: E4B answered 5,000
training prompts, the v4 filters kept 1,951 grounded answers and refusals, and four
smaller open models were trained on them with LoRA. Judged, test questions (correct of
26, and the share of answers with a wrong claim):

| Model | Untrained | Trained | Wrong claims, trained |
|---|---|---|---|
| Gemma 4 E4B (teacher) | 25 | v4: 25 | 4% |
| Gemma 4 E2B | 19 | 19 | 17% |
| **Qwen3 1.7B** | 12 | **22** (p = 0.013) | **15%** |
| Qwen3 0.6B | 0 | 12 | 48% |
| SmolLM2-360M | 0 | 5 | 79% |

- **Here training clearly matters:** Qwen3 1.7B goes from 12 to 22, within three of the
  teacher (not a significant gap) at half its size. This is our best answer to "does
  fine-tuning help?".
- **The smallest models learn the format, not the law:** they cite real passages and
  pass the checks, but most of their answers are wrong.
- **The automatic measures overstated the students:** Qwen3 1.7B looked identical to
  the teacher until the answers were judged.
- **Bigger didn't help:** Qwen3 4B trained the same way got 20 of 26 (20% wrong claims),
  no better than Qwen3 1.7B's 22.
- Full record: `docs/report/small_models.md`; report §4.5; slide 14.

### 5.11 Round 2: trying to make them better (didn't work)

From a literature review (report Appendix A), three changes, each added to the last,
on Qwen3 1.7B and 0.6B: (A) LoRA on every layer, (B) on-topic distractor passages in
training, (C) DPO on the student's own answers that the checks reject. We also scored
MiniCheck, a small published fact-checker, on our judged answers.

| Correct of 26 | Round 1 | A | B | C |
|---|---|---|---|---|
| Qwen3 1.7B | **22** | 20 | 18 | 17 |
| Qwen3 0.6B | 12 | **16** | 12 | 11 |

- **No change beat round 1, and no difference is significant.** Round 1's Qwen3 1.7B
  is still the best small model.
- **The one clear effect matched its aim:** on-topic distractors made Qwen3 1.7B better
  when the answer's own cases were missing (14 correct against 11).
- **DPO did nothing measurable;** most of its pairs taught the student to answer more.
- **MiniCheck** ranks answers about as well as our trained check (AUC 0.725 against
  0.73) without needing any labels, so it wasn't added to the system.
- Plan and results: `docs/training-log.md`, "Round 2 plan" and after.

## 6. How the project maps to the course

Worth saying in the presentation, since it's a graduate AI course:

| Lecture | Where it shows up |
|---|---|
| 1: distributions, MLE | Wilson intervals on every rate; exact McNemar tests (binomial) for paired comparisons |
| 2: data cleansing, imbalance | The whole v1→v4 story is target cleaning; wrong claims are the minority class in the support check |
| 3: logistic regression | The support check itself |
| 4: SVMs, one-class SVM | Linear, RBF-kernel, and one-class SVMs in the support check |
| 5–6: neural networks, optimizers | Retriever fine-tuning (contrastive loss, in-batch and hard negatives); LoRA fine-tuning with AdamW; the small network in the support check |
| 7: GMM, EM | The Gaussian mixture baseline for the support check |
| 8: transformers, LLMs | The retriever (MiniLM, BGE) and the generator (Gemma 4) |
| Beyond the lectures | Knowledge distillation into smaller students (5.10); DPO preference tuning and a literature review of methods (5.11) |

## 7. What's weak (know this before Q&A)

- **Small test set.** 34 test questions, one training seed. Even 26 of 26 has a 95%
  interval of 87–100%. Gaps of two or three questions mean nothing.
- **The answers were judged by an AI model (Claude), not by us.** It judged about 790
  distinct answers (285 for Gemma, 302 for the small models, 207 for round 2) from
  shuffled sheets with the setup hidden, over several days, so its readings may have
  drifted between rounds. That's disclosed in the
  report (`docs/report/judging_notes.md`). We still owe our own check of a sample (your
  job, section 9). The trained support check learns from these labels, so it learns
  that judge.
- **v4 isn't a clean held-out result.** The test questions had been used before v4 was
  designed. No test question is in its training data.
- **The answer key favors retrievers.** It was drafted from cases the retrievers found,
  so "relevant case retrieved: 100%" is optimistic. The Recall@10 benchmark (5.1) is the
  unbiased comparison.
- **Old law passes.** Nothing in the corpus marks a case as overruled.
- **Adapters are now merged by default** (`generation.merge_adapter`, Nov 19): answers
  about 24% faster, but every reported result was measured unmerged. To reproduce one
  exactly, add `--set generation.merge_adapter=false`.
- **The demo isn't the measured system.** The GUI defaults to the newer BGE retriever,
  and on a Mac it runs an untrained 4-bit Gemma.

## 8. Questions you'll likely get, and the answers

- **"Fine-tuned Gemma only tied untrained Gemma. Why fine-tune?"**
  - The test left one question of headroom, so no generator could show a gain.
  - The finding is that the training targets decide groundedness. Court text made it
    worse (13 of 26); grounded targets restored it (25).
  - Also, the retriever is fine-tuned too, and that was the biggest win.
- **"Why not just use GPT-4 / a bigger model?"**
  - The proposal is about an open model we can train.
  - The failure we found (real citation, wrong claim) is the same one commercial tools
    show: 17–33% hallucination in the Stanford study we cite.
- **"How do you know the judge is right?"**
  - It applied written rules (`docs/judging.md`) to the cited passages, and its reason
    is recorded on every row.
  - A judge-free measure (word support) tells the same story.
  - Our own sample check gives the agreement number (section 9).
- **"What's AUC 0.73 actually buy you?"**
  - It halves v3's wrong claims at the cost of 1 correct answer.
  - It's useless on base Gemma and v4. That is the limit of similarity-based checking.
- **"Why not just train a bigger student?"**
  - We did: Qwen3 4B, trained the same way, got 20 of 26 with 20% wrong claims, no better
    than Qwen3 1.7B's 22 (not significant either way). It was the most cautious student
    (declined 12 of the 16 questions the corpus can't answer) but tended to pad correct
    answers with rules that don't apply.
- **"So can a small model replace Gemma?"**
  - Qwen3 1.7B trained on Gemma's answers gets 22 of 26 against Gemma's 25, but makes
    about four times as many wrong claims (15% against 4%). Good enough for a cheap
    demo, not to replace the teacher.
- **"Why didn't round 2 help?"**
  - With 26 questions, gains of 2–4 can't be told from noise; none were significant.
  - On-topic distractors made the teacher refuse much more, so the student learned
    caution from fewer answers: better on the hard near-miss questions, worse on the
    plain ones.
  - DPO's pairs were mostly "the student refused where the teacher answered", so it
    pushed toward answering, not toward being right.
- **"Does it scale? 10,000 passages is tiny."**
  - We tested it: with all 3.9 million LePaRD passages, Recall@10 falls from 0.45 to
    0.05 for our retriever and from 0.26 to 0.03 for BM25. Ours stays ahead at every
    size, so training's gain holds.
  - Recall credits only the exact passage the judge cited; with millions of quotations,
    other passages state the same rule, so the real drop in usefulness is smaller.
  - Speed isn't the problem: searching all 3.9 million takes under 2 ms per query on a GPU.
  - We didn't rerun the answer tests at full size (no time to rejudge), so those results
    are for the 10,000-passage database.
- **"What would you do next?"**
  - A check that reads the question and the passage together (a cross-encoder or an
    entailment model) instead of comparing them from a distance.
  - A record of overruled cases.

## 9. What you need to do

The full list for both of us, with boxes to tick, is `docs/CHECKLIST.md`. Yours:

In order of importance:

1. **Judge 20 answers blind, then report agreement with the AI judge.** This is the
   biggest open TODO in the report. About an hour. From the project folder:

   ```bash
   git show 8aabfbf:artifacts/judging/sheet-20261108-2250.csv > artifacts/judging/check-JJ.csv
   ```

   ```bash
   .venv/bin/unnamed eval judge artifacts/judging/check-JJ.csv --judge JJ --limit 20
   ```

   ```bash
   .venv/bin/unnamed eval agreement artifacts/judging/check-JJ.csv artifacts/judging/sheet-20261108-2250.csv
   ```

   Read `docs/judging.md` first; it has the rules. The `git show` line gets the blank
   sheet from before the AI judged it. The tool shows one answer at a time and saves as
   you go. Dakota does the same with `check-DH.csv`. Don't look at the judged sheet or
   the `.key.json` until you're done.
2. **Review the 16 in-domain questions** in `data/eval/questions_indomain.jsonl`.
   - Each line says why the corpus can't answer it.
   - If you agree, remove "NOT yet approved" from its `provenance` field.
   - The report has a TODO waiting on this.
3. **Read the report and mark anything you can't explain.** You'll be asked about it.
   Also check references 4, 6, 10 and 11, and the venues of 1 and 2, against the
   originals (the report lists which are unverified).
4. **Split the presentation with Dakota.** The slides are a private Claude artifact:
   - 17 slides, with speaker notes; outline, and which slides cover each item of the
     grading rubric, in `docs/presentation/README.md`.
   - Dakota has to share it with you from its Share menu.
   - A natural split: Dakota takes slides 1–9 (problem, system, data, retrieval,
     training, checks, answers); you take 10–17 (judged results, hard tests, old law,
     trained check, small models, efficiency, limits, conclusions), or the other way
     round.
   - Slide 10 has a `κ = [__]` placeholder for the number from step 1, and slide 16's
     speaker notes have a reminder to say how it came out.
   - Slides 14 and 15 were changed on Nov 19 and haven't been checked on screen; look
     at both for text running off the slide.

## 10. Running it yourself (optional)

You don't need to run anything to present it. If you want to:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e '.[embed,api,rag,dev]'
.venv/bin/unnamed init
.venv/bin/unnamed data download
.venv/bin/unnamed data load
.venv/bin/python -m pytest
```

- **What isn't in git:** the trained models (`artifacts/models/`) and the raw data
  (about 10 GB). Ask Dakota for:
  - `retriever_bge_hn` (418 MB)
  - `retriever` (87 MB)
  - `generator_v4` (65 MB)
  - `support_check` (8 KB)
- **To ask questions on a Mac:** run compressed Gemma with `llama-server` (about 5 GB;
  see the README's "Answer questions").
- **Training:** needs a GPU. We rented Runpod pods (section 11).
- **The judging and the tables need no GPU.** Neither does
  `.venv/bin/python scripts/support_check.py`, which retrains the support check in
  about three minutes.

## 11. Where things are

| Path | What |
|---|---|
| `docs/report/report.md` | The draft report |
| `docs/report/results.md` | Every results table, generated by `scripts/report_tables.py`; never edit by hand |
| `docs/training-log.md` | Dated record of every run: what, where, settings, cost, results |
| `docs/judging.md` | The judging rules |
| `docs/report/judging_notes.md` | How the AI judge applied them, and how to check it |
| `docs/report/citation_check.md` | The 14 hand-checked citations |
| `docs/presentation/README.md` | Slide outline and link |
| `docs/report/small_models.md` | The small-model and round 2 experiments in full |
| `src/unnamed/` | The code: `rag/` retrieval and answering, `verify/` the checks, `train/` training, `eval/` scoring, `api/` the GUI backend, `cli.py` the `unnamed` command |
| `scripts/` | One-off runs: pod scripts, `stress_checks.py`, `support_check.py`, `report_tables.py` |
| `data/eval/` | Our questions |
| `artifacts/runs/` | One JSON record per experiment, with the exact settings and code version |
| `artifacts/judging/` | The judged sheets and their answer keys (Gemma, v4, small models, round 2) |

**GPU time.** All on rented Runpod pods (A40, A100, A6000, RTX PRO 6000), Nov 6–19, at
$0.59 to $2.49 an hour. The Gemma runs (Nov 6–12) cost about $1–3 each. The small-model
runs (Nov 18–19) used several pods at once; Qwen3 4B cost about $1 (one A40, under 2 hours); round 2 alone cost about $22 (two A100s for about 5 hours), about $8 of
it idle time while results waited to be copied back. Each run, its cost, and
why are in `docs/training-log.md`.

## 12. Glossary

- **RAG:** retrieval-augmented generation. Search first, then answer from what was
  found.
- **Recall@10:** share of queries where the right passage is in the top 10 results.
- **BM25:** classic keyword search, the baseline retriever.
- **Hard negatives:** close-but-wrong passages used in training so the retriever learns
  fine distinctions.
- **LoRA:** fine-tuning by training small adapter matrices beside frozen weights. Cheap,
  and the base model is unchanged.
- **RAFT:** a recipe for training a model to answer from given documents among
  distractors, and to refuse when none help.
- **Wrong-claim rate:** share of shown answers judged partial or wrong.
- **McNemar test:** compares two setups on the same questions, counting only the
  questions where they disagree.
- **Wilson interval:** a confidence interval for a rate that behaves well with small
  counts.
- **AUC:** chance that a randomly chosen good answer scores higher than a bad one. 0.5
  is guessing, 1.0 is perfect.
- **Source support:** share of a sentence's content words that appear in the passage it
  cites. Crude, but needs no judge.

One more thing: much of the build was done with Claude (AI tools were confirmed allowed
for the project on Nov 2). The report says plainly that the wrong-claim judgments are
an AI's, which is why your sample check matters.
