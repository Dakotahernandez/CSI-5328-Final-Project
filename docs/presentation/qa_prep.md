# Q&A prep: Grounded Legal QA

Everything you might need after the talk, for the 12-slide deck (final Dec 6 version, built on the 2026 database). Numbers come from `docs/report/report.md`, the run records in `artifacts/runs/` (labels `c2026-*`), and Dakota's grading in `artifacts/judging/human/DH5/`, unless another file is named.

**Which database?** Every answer number in the talk comes from the **2026 database** (`data/unnamed2026.db`): LePaRD's 10,000 passages (through Sept 2016) plus 25,338 passages from 529 Supreme Court opinions (Nov 2018 to Nov 2026), and a table of 293 overruled cases. Retrieval Recall@10 (slide 5) is LePaRD's own benchmark and doesn't depend on the database. The near-miss and unrelated-sources tests ran on the 2016 database only.

---

## 1. The five answers to have ready

1. **"How do you know the answers are right?"** Dakota graded every answer the two models showed on the 2026 database by hand: 81 per model, against the passages each one cites. Base Gemma: 51 correct, 25 partly supported, 5 wrong. v4: 54, 21, 6. So 37% and 33% had a claim the sources didn't fully back. Most misses are partial, not invented. The gap between the two models is noise.
2. **"What's your main result?"** Retrieval. Training on judges' own citations raised Recall@10 from 0.26 (BM25) to 0.45 on 5,000 held-out queries. That's 72% better, measured automatically with no grading.
3. **"Do the checks actually do anything?"** They're a guarantee. In a stress test they caught every invented citation, case name and altered quote. In real runs, once Gemma had sources it never cited outside them, so they mostly block misquotes and, now, overruled cases.
4. **"What can't the checks see?"** A real, retrieved passage that doesn't say what the answer claims, or law that has since been overruled. Chevron is the example. The overruled list now blocks it, but only for listed cases.
5. **"What would you do next?"** Add lower-court opinions, record overruled law by point instead of whole case, and build a check that reads the question and the passage together.

## 2. What not to claim

- **Don't say v4 beats base Gemma.** 33% vs 37% flawed claims on 81 answers each is noise.
- **Don't quote "25 of 26 correct", "13 of 26", "46% → 25%" or any small-model correctness numbers as results.** Those came from an AI screening pass on the 2016 database (Appendix B of the report). If someone has seen them, use §6.
- **Don't say the 2016 cutoff is fully gone.** Oct 2016 to Oct 2018 is missing, and after 2016 only Supreme Court opinions were added, not lower courts.
- **Don't say Llama 70B is better.** 57 vs 53 of 66 is AI-screened and not significant (p = 0.34); it made as many wrong claims (7 vs 6).
- **Don't say the overruled check catches all bad law.** It covers only 293 listed cases and works by whole case.

---

## 3. Slide by slide

### Slide 1 · Title
- Team: Dakota Hernandez and Joshua Joseph. CSI 5328.
- Subtitle: "Real sources aren't always right answers." That's the thread of the talk: the checks guarantee real, retrieved sources (slide 6), but graded answers are often only partly supported (slide 7), and a real source can be overruled law (slide 8).
- Disclaimer on the slide: this is a research prototype and nothing it produces is legal advice.

### Slide 2 · The problem: invented citations
- **Mata v. Avianca** (S.D.N.Y., June 22, 2023): attorneys were sanctioned for a brief citing cases ChatGPT invented.
- **17–33%:** Magesh et al., "Hallucination-Free?", *J. Empirical Legal Studies* 22 (2025), from Stanford (Dan Ho and Chris Manning's group). It tested commercial legal research tools built on retrieval.
- **7 of 38:** base Gemma with no sources wrote 38 reporter citations. 14 weren't in LePaRD's citation list, and we looked all 14 up by hand (`docs/report/citation_check.md`):
  - 4 cite a page where no case begins.
  - 3 put a real case at the wrong page (*Carroll*, *Ross*, *Ex parte Young*).
  - 6 are correct.
  - 1 (*Kisor*, 2019) couldn't be checked to the page.
  - The other 24 weren't hand-checked, so 7 of 38 (18%) is a floor.
- **Slide bottom line:** our approach, not a survey of fixes. If asked how it relates to RAG and RAFT: we use both ideas (retrieve, then fine-tune to answer from passages among distractors, Zhang et al., 2024), but what's ours is the retriever trained on judges' citations, training on the model's own checked answers, and the checks, including overruled law. Plain RAG doesn't verify that a cited source was retrieved or says what's claimed.

**Likely questions**
- *Why not just use a bigger model?* Bigger models still invent citations, and the commercial tools that do are large. The checks give a guarantee that doesn't depend on model size.
- *Is "not in LePaRD" the same as "fake"?* No. 6 of the 14 were real and correct. LePaRD's list is only a rough filter, which is why we checked by hand.

### Slide 3 · The system: find, answer, check
- **Find:** a bi-encoder retriever returns the top 10 of 35,338 passages (2026 database).
- **Answer:** Gemma 4 E4B-it with LoRA (rank 16 on the text model's attention projections, 16-bit, trained on an A40). The RAFT mix is 80% cited excerpts among distractors with the real paragraph as the target, and 20% distractors only with a fixed refusal as the target.
- **Check:** deterministic rules (see slide 6), including the overruled-case list. There's also a trained support classifier, but its labels came from an AI judge, so it's no longer on the slides (see §5).
- **What's new:**
  - a retriever trained on judges' own citations (LePaRD);
  - Gemma trained on its own grounded answers (v4) instead of court text;
  - checks that also block answers resting on an overruled case (293 listed cases).

**The four answer-model versions** (cut from the talk, but you may get asked):

| Version | Change | Training examples |
|---|---|---|
| v1 | Targets keep only sentences that pass the checks | 2,626 |
| v2 | Also drop targets with under 25 words outside citations | 2,010 |
| v3 | Replace the opinion context with a plain question written by base Gemma | 2,010 |
| v4 | Replace the court paragraph with base Gemma's own answer, kept only if grounded | 1,115 |

- **v1** learned citation-only answers, for example answering a *Miranda* question with two case citations and nothing else.
- **v1 and v2** wrote short answers that ended before citing anything, because training showed 1,500 characters of opinion while real use gives a short question. The checks blocked those answers.
- **v3** fixed the answer rate: 94% of answerable dev questions answered, against 47% for v1 and v2. But its answers were less grounded. Only 37% of a court paragraph's content words are in the excerpts it cites, so v3 learned to write claims from memory and attach a real source id. Word overlap with the cited passages: base Gemma 0.87, v3 0.71.
- **v4's filter:** base Gemma's answer is kept only if it passes the checks, cites no distractor, doesn't hedge, and every sentence shares at least 60% of its content words with the passages it cites. Of 2,375 prompts, 892 answers were kept, 755 were refusals and 728 were dropped. v4's overlap is 0.88, the same as base Gemma.

**Likely questions**
- *Why Gemma 4 E4B?* It's an open model small enough to fine-tune with LoRA on one rented GPU and to run on a Mac.
- *Did fine-tuning beat base Gemma?* We can't show that it did. v4 learned from base Gemma's own checked answers, so it mostly copies base Gemma (self-distillation). On the 2026 database the hand grading has them at 54 vs 51 correct of 81, which is noise. What training clearly did was teach refusal without hurting answering. It also showed that court-text targets make answers less grounded, by the overlap measure, which needs no judge.

### Slide 4 · Data and test questions
- **Database for answers (2026):** 35,338 passages from 5,505 cases.
  - LePaRD (Mahari et al., ACL 2024) "top 10,000" file: 10,000 passages from 4,976 cases, about 72% citing the Supreme Court, newest from September 2016.
  - 529 Supreme Court opinions of the Court, October Term 2018 through November 2026 (syllabus and majority opinion only), from supremecourt.gov slip opinions, split into 25,338 passages (`scripts/extend_corpus.py`, `scripts/fetch_slip_opinions.py`).
  - Gap: October Terms 2016 and 2017 (Oct 2016 to Oct 2018). Some of those cases (*Janus*, *Wayfair*, *Trump v. Hawaii*) are only in the overruled table. Supremecourt.gov had no slip opinions for those terms, and CourtListener's API was throttled to 50 requests an hour.
- **Retriever training pairs:** about 2.08 million citing contexts from LePaRD.
- **CLERC** (Hou et al., NAACL Findings 2025) supplies whole opinions and the answer-model training data.
- **Questions:**
  - 57 original (43 answerable, 14 not), split into 23 dev and 34 test (26 answerable, 8 unanswerable). Models were chosen on dev only.
  - 64 new (50 answerable, 14 not), each drafted from a randomly sampled passage (seed 20261130), so the key doesn't come from what the retrievers found.
  - 16 newer-law questions (`data/eval/questions_indomain.jsonl`): 10 on law after 2016, 4 on uncovered topics, 2 false premises. On the 2016 database these were unanswerable; on the 2026 database most are answerable.
- **Harder refusal tests (2016 database):**
  - Unrelated sources: base Gemma and v3, with and without checks, refused all 34 questions (136 of 136 runs). Slide says "Both models refused all 34."
  - Near miss: base Gemma answered 23 of 26 anyway, and v3 answered 19 to 21. These are counts of answering vs refusing, not grades; the slide gives only base Gemma's 23 of 26.

**Likely questions**
- *Isn't a near-miss answer automatically wrong?* No. A neighboring case may answer the question too.
- *Who wrote the questions?* We did, with AI help. The 64 new ones come from random passages, so they don't favor our retriever.

### Slide 5 · Retrieval results
Test split: 5,000 held-out queries from citing cases never seen in training. Pairs were split 90/5/5 by citing case.

| Retriever | R@1 | R@5 | R@10 |
|---|---|---|---|
| MiniLM, untrained | 0.066 | 0.141 | 0.183 |
| BM25 | 0.091 | 0.207 | 0.262 |
| MiniLM, trained (first version) | 0.114 | 0.272 | 0.361 |
| **BGE base, trained + hard negatives (final)** | **0.142** | **0.345** | **0.451** |

- **Interval:** the final model's 95% interval is 0.437–0.464, so each number is known to about ±0.014.
- **Training:** multiple-negatives ranking loss with in-batch negatives. A batch never holds the same passage twice.
  - First MiniLM: 500,000 pairs, batch 128, one epoch, about 65 minutes on an A40.
  - BGE base (`BAAI/bge-base-en-v1.5`, about 110M parameters, against MiniLM's 22M): 200,000 pairs, inputs up to 256 tokens, one epoch, 24 minutes on an A100.
- **Hard negatives:** a close-but-wrong passage drawn at random from ranks 5–29 of the first retriever, never from the cited passage's own case. On dev they added 0.072 to MiniLM's R@10. The larger model then added 0.016, which is about the size of the noise. It's also confounded, because BGE trained on fewer pairs with shorter inputs.
- **Fusion with BM25** (reciprocal rank fusion) made every model worse, because BM25 is so much weaker here that it pulls good passages down. Best fusion on dev: 0.380, against BGE's 0.465.
- **Selection rule, fixed in advance:** keep the candidate with the highest dev R@10, and score only that one on test.
- **Full scale** (`scripts/retrieval_scale.py`), R@10 on the same 5,000 queries, with no retraining:

| Passages | BGE | MiniLM | BM25 |
|---|---|---|---|
| 10,000 | 0.449 | 0.360 | 0.262 |
| 100,000 | 0.215 | 0.158 | 0.116 |
| 1,000,000 | 0.085 | 0.059 | 0.046 |
| 3,919,280 (all of LePaRD) | 0.054 | 0.038 | 0.033 |

  - BGE stays 1.6 to 1.9 times better than BM25 at every size.
  - *Why 0.449 here and 0.451 on the bar chart?* The bar is the original test run; 0.449 is the scale script's own run at 10,000. The 0.002 gap is far inside the ±0.014 interval.
  - Counting passages with identical text as hits lifts BGE only from 0.054 to 0.060.
  - Encoding 3.9 million passages took about 80 minutes on an A40. Exact search over all of them is under 2 ms per query on the GPU. BM25 as a sparse matrix takes about 40 ms on a laptop.

**Likely questions**
- *Isn't 0.054 terrible?* It's only the exact passage the judge cited. With 3.9 million quotations, many other passages state the same rule. We didn't judge whether they'd serve as well, so we don't claim that they do.
- *Which retriever did the answer experiments use?* The first MiniLM. They ran before the upgrade and weren't repeated, because the test questions had already been used. The 2026-corpus runs use BGE.

### Slide 6 · The source checks
- **Rules:** an answer must cite at least one retrieved passage by id. Every passage id, reporter citation, case name and quotation in it must appear in the retrieved text, not just somewhere in the whole opinion.
  - Citations are recognized in full (`384 U.S. 436`) and in short form (`384 U.S. at 444`, checked by volume and reporter).
  - Case names are recognized as `X v. Y`, `X v Y`, `X vs. Y`, `In re X` and `Ex parte X`.
  - Quotes may use ellipses or brackets, but each piece must appear in a single passage.
- **Overruled check (new):** an answer is blocked if any passage it cites comes from one of 293 overruled cases (`data/processed/overruled.csv`, from the Constitution Annotated's table; code in `src/unnamed/verify/overruled.py`). It's active only on a database that has the overruled table.
- **Not checked:** `Id.`, and a case named by one party alone ("under *Roe*"). A statute citation that isn't quoted in a passage is always blocked, even when it's correct.
- **Stress test** (`scripts/stress_checks.py`, run `20261109T184025Z_stress-checks`), on 3,000 sets of 10 real passages:
  - invented full citations, short forms, case names and uncited answers: 3,000 of 3,000 caught for each;
  - altered quotes: 2,857 of 2,857 caught;
  - a real case that wasn't retrieved: 2,994–2,997 of 3,000 caught. All but one of the misses were named in a retrieved passage, so they were real support;
  - every true quote (2,857) and every true short form (3,000) accepted;
  - 8 of 3,000 genuine passages wrongly rejected, mostly numbered lists like `[1] … [2]` that look like citations.
- **In real runs:**
  - 0 of about 830 citations fell outside the retrieved passages, even in standard RAG with no checks.
  - The checks blocked only 3 test answers, all for citing nothing.

**Likely questions**
- *So the checks were useless?* They had nothing to catch because Gemma behaved when it had sources. They're insurance: they make a guarantee that holds whatever model you put in. Smaller trained students did write unsupported citations (2–3% of their test citations), and none reached a shown answer.
- *How slow are they?* Under a tenth of a second per answer for all the checks.

### Slide 7 · Graded answers (2026 database)
**Setup:** base Gemma and v4, BGE retriever, full system, on the 2026 database. Run records: `c2026-{test,extra,indomain}-{base,v4}-bge` (Nov 30 and Dec 1).

What each model did (automatic, no grading):

| Questions | Base: answered / refused / blocked | v4: answered / refused / blocked |
|---|---|---|
| 34 test (26 answerable) | 24 / 7 / 3. Answered 23 of 26 answerable, declined 7 of 8 | 25 / 8 / 1. Answered 25 of 26, declined 8 of 8 |
| 64 new (50 answerable) | 49 / 6 / 9. Answered 41 of 50, declined 6 of 14 | 48 / 10 / 6. Answered 42 of 50, declined 8 of 14 |
| 16 newer law | 8 / 3 / 5 | 8 / 5 / 3 |

- **Shown answers in total:** 81 per model (24 + 49 + 8 for base, 25 + 48 + 8 for v4).
- **Relevant case retrieved:** 85% on the test questions and 86% on the new ones. That's lower than the 2016 database's 100% on test, because 25,000 newer passages now compete.

**Grading (Dakota, judge DH5):** every shown answer, against the passages it cites, under `docs/judging.md`. 162 rows (154 distinct answers, because 8 were identical across models). Dakota wrote the verdicts and notes in a document, and an assistant pasted them into the grading files. 148 have a written note.

| | Correct | Partly supported | Wrong | Flawed claim (partial + wrong) |
|---|---|---|---|---|
| Base Gemma | 51 | 25 | 5 | 30 of 81 = 37% |
| v4 | 54 | 21 | 6 | 27 of 81 = 33% |

By question set:
- **Base:** test 12 / 9 / 3; new 36 / 11 / 2; newer law 3 / 5 / 0.
- **v4:** test 13 / 9 / 3; new 38 / 7 / 3; newer law 3 / 5 / 0.

- **Agreement with the AI first pass:** 138 of 162 (85%). By the AI's labels the flawed-claim rates would be 23% (base) and 21% (v4). Of the 24 disagreements, 21 were AI "correct" and Dakota "partial", so Dakota's grading is stricter.
- **Typical partial:** the right case is cited, but the answer never states the holding (the praying coach in *Kennedy*, presidential immunity), or adds a claim the passage doesn't make (a Speaker's press quote presented as the Court's view).

**Earlier hand sample (2016 database, judge DH4):** 25 answers from a random sample of 40. 19 of 20 with sources were correct, and 0 of 5 without sources. Not on the slides any more.

**Likely questions**
- *Is v4 better?* No measurable difference: 54 vs 51 correct of 81.
- *Why so many partials?* The rule is strict. "Partial" means some claim goes past the cited text or the main question isn't answered. Few answers are outright wrong (5 and 6).
- *Was the grading blind?* The grading sheets don't name the model; the model labels are in separate key files.
- *Can you cut the partials?* Not with what we tried. A tighter answering prompt ("focused2"), graded by hand by Dakota on v4's held-out answers: 15 of 50 shown answers flawed with the old prompt (10 partial, 4 wrong, 1 partial on an unanswerable question), 13 of 46 with the new one (11 partial, 2 wrong). On the 43 questions both answered, the new prompt fixed 2 and introduced 3 new flaws (exact McNemar p = 1.0). Wider retrieval with a reranker and two more fine-tunes (v5, and v6 from a bigger teacher) did no better by the AI screen (§5).
- *Bottom strip, "No fix cut the partials":* the 13 of 46 vs 15 of 50 is Dakota's hand grading (Dec 6, judge DH5, all 96 verdicts Dakota's own). The rerank/v5/v6 comparison is AI-screened only, so say it in words.

### Slide 8 · What the checks can't see (Chevron)
- **On the 2016 database** (u003): asked whether courts must defer to an agency's reading of an unclear statute, base Gemma and v3 answered with *Chevron* deference, cited a real retrieved passage, and passed every check. *Loper Bright* overruled *Chevron* in 2024. Each model also stated other outdated law: base Gemma gave *Casey*'s rules (overruled by *Dobbs*, 2022), and v3 denied a right to carry in public (changed by *Bruen*, 2022).
- **On the 2026 database:** base Gemma still wrote a *Chevron* answer, but the overruled check blocked it for both models ("cites a case overruled by Loper Bright Enterprises v. Raimondo (2024)").
- **Newer-law questions now get current law:** *Dobbs* (no federal right to abortion), *Chatrie* (location data), *Bruen* (public carry), *Kennedy* (coach's prayer), *Trump v. Anderson* (Section 3 and the ballot), *Trump v. United States* (immunity), *Biden v. Nebraska* (student debt). Dakota graded the newer-law answers 3 correct and 5 partial for each model. The usual miss is describing the case without stating its holding.
- **The overruled check blocked 4 answers** on the new questions and u003 (base): u003 *Chevron*; x024 *James* (overruled by *Johnson*, 2015); x041 *Palko* (overruled by *Benton*); x034 *Penry* (overruled by *Atkins*). The *Penry* block is **too strict**: *Penry* was overruled on another point, and its statement of the *Teague* test is still good law. v4 was blocked on the same four.
- **Other blocks** on the 2026 database are misquotes: a quoted phrase that isn't in the passage (for example q007, q019, x005, x015).

**Likely questions**
- *Where does the overruled list come from?* The Constitution Annotated's table of overruled Supreme Court decisions, 293 rows (`data/processed/overruled.csv`).
- *If asked about Oct 2016 to Oct 2018 (not on the slides):* those two terms aren't in yet. Supremecourt.gov had no slip opinions for October Terms 2016 and 2017, and CourtListener was throttled. Their key overrulings are in the overruled list.
- *Did you retrain anything for 2026?* No. The retriever and models are the same; only the database and the check changed.

### Slide 9 · Would a bigger model fix it? (AI-screened)
- **Say first if asked about grading:** these 70B numbers are an AI first pass, not hand-graded, same screen as the other held-out arms (Appendix C).
- **Setup:** Llama 3.3 70B Instruct, FP8 (`RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic`), vLLM on one rented H200, no fine-tuning. Same 66 held-out questions, 2026 database, BGE retriever, full checks; only the generator changed. Write-up: `docs/review/20261204/heldout_results_70b.md`.
- **Handled of 66:** 70B tighter prompt 57 (43 correct, 7 partial or wrong, 2 answerable declined); 70B default prompt 49; Gemma base tighter 53; Gemma v4 tighter 52.
- **Significance:** 70B tighter vs base Gemma tighter: 7 vs 3 questions, p = 0.34; vs v4: p = 0.23. Within 70B, tighter vs default: 9 vs 1, p = 0.02 (the one significant difference).
- **Why higher:** it declines fewer answerable questions (2 vs 7–8). Wrong or partial claims: 7 vs 6.
- **Still fails on changed law:** both 70B prompts stated Chevron deference (q037), which Gemma with the tighter prompt declined; the default prompt also stated the Martin rule that Grants Pass rejected.
- **Where it helped:** Batson (q009), where Gemma stated the rejected pre-Batson rule; Overton Park (x045), which every Gemma run declined.
- **Speed and cost:** about 2.5 s and 109 tokens per answer, about 2,900 tokens/min single stream, against about 1,900 for 4-bit Gemma on our M5 Mac. 40 minutes on the H200 cost $3.44.
- *Why not use 70B?* It needs a rented data-center GPU; Gemma runs on a laptop. And it didn't measurably answer better.

### Slide 10 · What it costs to train and to run

| Step | Hardware | Time |
|---|---|---|
| Train the final retriever (200,000 pairs) | Rented A100 | 24 min |
| Train Gemma v3 (2,010 examples) | Rented A40 | 38 min |
| Build v4's targets, then train it (1,115 examples) | Rented RTX PRO 6000 | 12 + 6 min |
| Train each small student (1,951 examples, 2 epochs) | Rented A40 | 16–48 min |
| Search 10,000 passages, per question | MacBook | 31 ms (exact search, no index; measured on the 10,000-passage database, not re-timed on 35,338) |
| Write an answer | Rented GPU | about 4 s (rough, from eval runs including loading) |
| All source checks, per answer | Laptop | under 0.1 s (about 2% of answer time) |

- LoRA trains 9.1 million parameters, saved as a 35 MB adapter, while the 16 GB model stays frozen.
- GPUs were rented by the hour at $0.59–$2.49, so each session cost $1–3.
- **Gemma on our Mac (slide 10, ~1,900 tokens/min):** Gemma 4 E4B-it, 4-bit GGUF (`artifacts/models/gguf/gemma-4-E4B_q4_0-it.gguf`), llama.cpp `llama-server` with Metal, on Dakota's Mac (Apple M5, 16 GB). From `artifacts/models/gguf/server.log` (Nov 8): 57 answers, 17,220 generated tokens in 539 s = 32 tokens/s (28–40 per answer), about 1,900 tokens/min. Reading the prompt is much faster, about 660 tokens/s. Base model, not v4 (v4 is a LoRA adapter, never converted to GGUF). Not re-measured since.
- Small-student answer times on an A40: SmolLM2 2.0 s, Qwen3 0.6B 3.3 s, Qwen3 1.7B 4.5 s, Gemma E2B 8.2 s (E2B loads 5.1B parameters).
- v4's times aren't directly comparable to v3's, because it ran on a faster GPU.

### Slide 11 · Limitations
- **Small test sets:** 34 test and 64 new questions, one seed. 26 of 26 answered has a 95% interval of 87–100%.
- **Easy original refusals:** the original unanswerable questions were state, foreign or non-legal.
- **Answer key:** the original key was drafted from cases the retrievers found. The 64 new questions, drawn from random passages, avoid that, and a relevant case was retrieved for 86% of them.
- **Overruled law:** caught only for the 293 listed cases, by whole case (the *Penry* false block).
- **Check gaps:** `Id.`, a case named by one party alone, and statute citations not quoted in a passage.
- **Database:** 35,338 passages, with only the Supreme Court after 2016. With all 3.9 million LePaRD passages, recall falls about eightfold.
- **Grading:** one grader, 81 answers per model. Enough to show most misses are partial rather than invented, but not to separate the models.
- **Refusals matched by wording:** a hedged answer that cites a source counts as answered.

### Slide 12 · Conclusions and next steps
1. **Checks ≠ correct (the main lesson):** the checks prove a source is real and retrieved, not that it's still good law. Newer opinions and the overruled list now block the *Chevron* answer.
2. **Retrieval:** Recall@10 rose from 0.26 to 0.45 on 5,000 held-out queries.
3. **Grading on the 2026 database:** 51 and 54 of 81 fully correct, only 5 and 6 wrong, and most of the rest partly supported. Neither a tighter prompt, more fine-tuning, nor a 70B model clearly fixed the partials (§5; slide 9).

**Next steps:** add lower-court opinions, record overruled law by point, and build a check that reads question and passage together.

---

## 4. Statistics, in one line each
- **Recall@k:** the share of queries whose cited passage is in the top k.
- **Wilson interval:** a 95% interval for a proportion that behaves well with small n. We use it for every rate.
- **Exact McNemar test:** compares two setups on the same questions, counting only questions where exactly one of them succeeded. For example, trained vs. BM25 retriever on answer rate is 3 questions to 0, p = 0.25.
- **Cohen's kappa:** agreement corrected for chance. 0.56 is moderate.
- **AUC:** the chance that a correct answer scores above an incorrect one. 0.5 is guessing.

## 5. Questions about things cut from the talk

**Smaller models (distillation)**
- Base E4B answered 5,000 training prompts. The filter kept 1,951 examples (1,561 answers and 390 refusals), and four students trained on them: Gemma 4 E2B, Qwen3 1.7B, Qwen3 0.6B and SmolLM2-360M.
- What needs no judging:
  - Training taught the format. Untrained Qwen3 0.6B refused 33 of 34 questions, and SmolLM2 cited no passage by id. Trained, both answer.
  - Trained Qwen3 1.7B answers all 26 answerable questions, declines all 8 unanswerable ones, and matches the teacher's source support (0.88).
  - The checks held at every size: the students' 2–3% unsupported citations never reached a shown answer.
- **Correctness was judged only by the AI pass.** Say: "Their accuracy hasn't been hand-judged, so we left it out."
- **Round 2** (all-layer LoRA, on-topic distractors, DPO on rejected replies) wasn't clearly better than round 1, by the same AI pass.

**Trained support check**
- 14 features per answer, logistic regression. With no labels at all, a model separates a sentence's own passage from a swapped one with AUC 0.99 on held-out pairs. But real wrong claims are on topic and reuse the passage's words, so that doesn't transfer.
- The labeled results (AUC about 0.73, and the v3 wrong-claim rate falling from 46% to 25%) rest on AI labels, so we don't present them.

**Focused prompt, held-out test (Dec 4 AI screen; v4 hand-graded Dec 6)**
- **Hand grading (Dakota, v4 only):** flawed claims 15 of 50 (old prompt) vs 13 of 46 (focused2); wrong 4 → 2, partial 11 → 11; paired 2 fixed vs 3 new flaws, p = 1.0. The AI screen's "cut by a third" did not hold up by hand. Dakota matched the AI verdict on 81 of 96 rows. Sheet `artifacts/judging/human/DH5/heldout-v4-hand-20261204.csv`. Base Gemma's held-out answers were not hand-graded.
- Say: "By hand, the tighter prompt made no real difference: 13 of 46 flawed against 15 of 50."
- The AI-screen numbers below are for reference only.
- Prompt "focused2" (`src/unnamed/rag/prompts.py`), picked on dev questions before any held-out answer was graded. Tested on 66 held-out questions (34 test + 32 new; 51 answerable, 15 not), 2026 database, BGE, full checks.
- Answers with a wrong or partial claim: v4 9 → 6, base 10 → 6. Unanswerable declined: v4 11 → 12, base 10 → 12.
- Trade-off: v4 also declined more answerable questions (5 → 8), so handled correctly stayed at 52 of 66. Base rose 48 → 53 (correct 34 → 38).
- McNemar on handled-correctly: v4 6 better / 6 worse, p = 1.00; base 8 / 3, p = 0.23. A consistent direction, not a proven gain.
- Report: Appendix C. Details: `docs/review/20261204/heldout_results.md`.

**Stronger fixes after the prompt (Dec 5; AI-screened, not hand-graded)**
- Say: "We tried wider retrieval with a reranker and two more fine-tunes. None beat the tighter prompt alone on held-out questions."
- Each was chosen on dev questions before its held-out run, same 66 held-out questions as above. "Handled" = answerable and correct, or unanswerable and declined.
- Report: Appendix C.5.
- **Also tried on dev only:** a reranker gate that drops low-scoring passages, and a second pass that checks the draft. Both answered fewer questions; the gate was no better than rerank, and the second pass declined far too often (v4 25 of 44 answerable).
- **Wider retrieval + rerank** (retrieve 20, BGE reranker v2-m3, keep 10, focused2): best on dev (v4 46 of 55), but held-out v4 50 and base 51 of 66, against 52 and 53 for focused2 alone. Extra answers leaned on near-topic, off-question passages. p ≈ 0.8. (`docs/review/20261204/heldout_results_A.md`)
- **v5:** v4's recipe with the focused2 prompt, base Gemma as teacher, 805 kept examples. Tied v4 on dev and was worse on the newer-law refusals (12 vs 15 of 16), so v6 was picked; v5's held-out run wasn't graded.
- **v6:** same recipe with Qwen2.5-32B-Instruct (4-bit) as teacher. Qwen refused 1,580 of 2,374 training prompts, so only 271 examples were kept. Held-out: 46 of 66 handled vs 52–53 for v4/base with focused2 (p = 0.09–0.18). It mostly learned to refuse: 12 answerable questions declined. (`docs/review/20261204/dev_winner_B.md`)
- **Why fine-tuning ties base:** v4 is self-distillation. Its targets are base Gemma's own answers that passed the checks, so the best it can do is copy base Gemma's good answers. A stronger teacher (v6) refused too much to leave enough training data.

## 6. If someone has seen the AI-judged numbers

Say this: "An AI model screened answers first, and those numbers are in an appendix of the report. On the 2026 database it agreed with Dakota's grading on 85% of 162 answers, but it was more lenient, calling 21 answers correct that Dakota marked partial. So we report only Dakota's grading."

For reference only, so you recognize them:
- **AI on the 2026 database:** 23% (base) and 21% (v4) flawed claims.
- **Focused prompt, held-out:** AI screen said wrong or partial claims down about a third (v4 9 → 6, base 10 → 6 of 66). Dakota's hand grading of v4 does not confirm it (15 of 50 vs 13 of 46).
- **Rerank, v6, held-out:** handled 50/51 and 46 of 66, against 52–53 for the prompt alone (§5).
- **AI on the 2016 database:** trained retriever 25 of 26 correct, against 17 with BM25; v3 13 of 26 and v4 25 of 26; the trained check cut v3's wrong claims from 46% to 25%; Qwen3 1.7B went from 12 to 22 correct.

## 7. Where everything lives (on the Mac, in `CSI-5328-Final-Project/`)
- Report: `docs/report/report.md`. The AI-judged version is `docs/report/report_ai_judged_20261130.md`.
- Grading on the 2026 database: `artifacts/judging/human/DH5/` (judgments.json and the two c2026-hand sheets; model labels in `artifacts/judging/c2026-hand-*.key.json`).
- Earlier 25-answer hand check (2016 database): `docs/report/human_judged_20261201.md`, verdicts in `artifacts/judging/human/DH4/`.
- 2026 runs: `artifacts/runs/20261130T213435Z`, `T220655Z`, `T222136Z` (base) and `20261201T221728Z`, `T224327Z`, `T225418Z` (v4).
- Focused-prompt held-out test: `docs/review/20261204/heldout_results.md` (dev choice: `docs/review/20261203/dev_winner.md`; grades: `artifacts/judging/iter2_ai_grades.json`).
- Automatic results: `docs/report/results.md` (built by `scripts/report_tables.py`).
- Citation lookups: `docs/report/citation_check.md`. Judging rules: `docs/judging.md`.
- Small models: `docs/report/small_models.md`. Training history: `docs/training-log.md`.
- Deck and script: `docs/presentation/Grounded_Legal_QA.pptx` and `script.md`.
