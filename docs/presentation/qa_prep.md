# Q&A prep: Grounded Legal QA

Everything you might need after the talk, for the 11-slide deck. Numbers come from `docs/report/report.md` (Dec 1 version) and `docs/report/human_judged_20261201.md` unless another file is named.

**Pending (another thread is working on these, so don't quote them yet):**
- v4 Gemma run on the 2026 database (`c2026-*-v4-bge`).
- The new hand-judging round on the 2026-corpus answers (81 base Gemma answers, judge DH5, then a v4 sheet).

If asked about either: "That run is in progress. We'll have it in the final report."

---

## 1. The five answers to have ready

1. **"How do you know the answers are right?"** We judged a random sample by hand, blind to which system wrote each one. We kept 25 verdicts. 19 of the 20 answers written from retrieved sources were correct and 1 was partly correct. All 5 answers written without sources were wrong. That's too few to rank systems, so we don't.
2. **"What's your main result?"** Retrieval. Training on judges' own citations raised Recall@10 from 0.26 (BM25) to 0.45 on 5,000 held-out queries. That's 72% better, measured automatically with no judging.
3. **"Do the checks actually do anything?"** They're a guarantee, not a measured improvement. In a stress test they caught every invented citation, case name and altered quote. In real runs, once Gemma had sources it never cited outside them (0 of about 830 citations), so the checks had almost nothing to block.
4. **"What can't the checks see?"** A real, retrieved passage that doesn't say what the answer claims, or law that has since been overruled. Chevron is the example.
5. **"What would you do next?"** Judge more answers by hand so setups can be compared, build a check that reads the question and the passage together, and keep the overruled list by point of law instead of by whole case.

## 2. What not to claim

- **Don't say which model is most accurate.** The 25 hand-judged answers are spread over 9 setups, one to five each.
- **Don't quote "25 of 26 correct", "13 of 26", "46% → 25%" or any small-model correctness numbers as results.** Those came from the AI screening pass (Appendix B of the report), not from hand judging. If someone has seen them, use the answer in §6 below.
- **Don't say the 64 new questions were judged.** They have been run, but not judged.
- **Don't say the overruled check catches all bad law.** It covers only 293 listed cases, it works by whole case, and the October 2016 and 2017 Terms are missing.
- **Don't say the demo is the system we measured.** The answer experiments used the first MiniLM retriever and 16-bit Gemma. The GUI defaults to BGE, and the Mac demo runs untrained 4-bit Gemma.

---

## 3. Slide by slide

### Slide 1 · Title
- Team: Dakota Hernandez and Joshua Joseph. CSI 5328.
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
- **RAG:** retrieve sources, then answer from them. **RAFT** (Zhang et al., 2024): fine-tune the model to answer from documents shown among distractors, and to refuse when only distractors are shown.

**Likely questions**
- *Why not just use a bigger model?* Bigger models still invent citations, and the commercial tools that do are large. The checks give a guarantee that doesn't depend on model size.
- *Is "not in LePaRD" the same as "fake"?* No. 6 of the 14 were real and correct. LePaRD's list is only a rough filter, which is why we checked by hand.

### Slide 3 · The system: find, answer, check
- **Find:** a bi-encoder retriever returns the top 10 of 10,000 passages.
- **Answer:** Gemma 4 E4B-it with LoRA (rank 16 on the text model's attention projections, 16-bit, trained on an A40). The RAFT mix is 80% cited excerpts among distractors with the real paragraph as the target, and 20% distractors only with a fixed refusal as the target.
- **Check:** deterministic rules first (see slide 6). There's also a trained support classifier, but its results rest on AI labels, so the talk doesn't report them (see §6).
- **What's new:**
  - a retriever trained on judges' own citations (LePaRD);
  - Gemma trained on its own grounded answers (v4) instead of court text;
  - a trained check for a real source cited for the wrong claim.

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
- *Did fine-tuning beat base Gemma?* We can't show that it did. Base Gemma already answered well with sources, and our hand sample is too small to separate them. What training clearly did was teach refusal without hurting answering. It also showed that court-text targets make answers less grounded, by the overlap measure, which needs no judge.

### Slide 4 · Data and test questions
- **LePaRD** (Mahari et al., ACL 2024): pairs a cited passage with the text before a later judge quoted it. We used the "top 10,000" file:
  - 10,000 passages from 4,976 cases;
  - about 2.08 million citing contexts;
  - about 72% of rows cite the Supreme Court;
  - the newest opinion is from September 2016.
- **CLERC** (Hou et al., NAACL Findings 2025): supplies the whole opinions. All 4,976 cases matched, and 86% of passages (8,629) were located inside their opinion. Its generation split supplies the answer-model training data.
- **Questions:** 57 written by us (drafted with AI help from cases in our data, then reviewed and approved): 43 answerable, each labeled with its answering cases, and 14 unanswerable (state law, foreign law or non-legal). They were split once into 23 dev and 34 test (26 answerable, 8 unanswerable). Models were chosen on dev only.
- **64 new questions** (50 answerable, 14 not): each drafted from a randomly sampled passage (seed 20261130), so the answer key doesn't come from what the retrievers found. They've been run but not judged.
- **Three harder refusal tests:**
  1. *Unrelated sources:* each question gets another question's results, sharing no case. Both models refused all 34 questions with and without the checks: 136 of 136.
  2. *Near miss:* every labeled answering case is removed and the next results fill in. Base Gemma still answered 23 of 26. v3 answered 21 without the checks and 19 with them. There's no measurable difference (p = 0.62 and 0.22).
  3. *In-domain unanswerable:* 16 federal questions (`data/eval/questions_indomain.jsonl`): 10 on law after 2016 (for example *Loper Bright*), 4 on topics the corpus doesn't cover, and 2 false premises ("Why did the Supreme Court overturn *Miranda*?"). v3 declined 14 of 16. Base Gemma declined 10 without the checks and 11 with them (p = 0.12 and 0.25). Both declined both false premises.

**Likely questions**
- *Isn't a near-miss answer automatically wrong?* No. A neighboring case may answer the question too, because the key lists only the cases we labeled. That's why the hand sample counts near-miss answers as correct when their cited sources support them.
- *Who wrote the questions? Couldn't they be biased?* We did, with AI help, and the original answer key was drafted from cases the retrievers found, so it favors them. The 64 new questions, drawn from random passages, are meant to fix that.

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
- *How slow are they?* Under a tenth of a second per answer, together with the trained check.

### Slide 7 · Judged answers (hand check)
**How the judging was done**
- Dakota judged a random sample of **40** answers behind the slide numbers (seed 20261201), using the local judging page with the setup hidden and AI hints off on the server.
- Labels were correct, partial or wrong, under the rules in `docs/judging.md`. Strict rule: correct only if every claim is supported by a source the answer cites.
- **15 verdicts excluded** because they were entered within 5 seconds of the previous one, in three bursts, too fast to have been read. That leaves **n = 25**.
- A stricter cut (20 seconds or more between verdicts) leaves n = 20: 16 correct, 4 wrong. It's the same picture.
- Verdicts were scored before the AI labels were read.

**Results (n = 25)**

| | Answers | Correct | Partial | Wrong |
|---|---|---|---|---|
| Written from retrieved sources | 20 | 19 | 1 | 0 |
| Written without sources | 5 | 0 | 0 | 5 |

By setup:

| Setup | Judged | Correct / partial / wrong |
|---|---|---|
| Base, no sources | 5 | 0 / 0 / 5 |
| Base, BM25, full | 2 | 2 / 0 / 0 |
| Base, trained retriever, full | 3 | 3 / 0 / 0 |
| v3, trained retriever, full | 2 | 2 / 0 / 0 |
| v4, trained retriever, full | 3 | 3 / 0 / 0 |
| Base, near miss | 4 | 4 / 0 / 0 |
| v3, near miss | 3 | 3 / 0 / 0 |
| Base, in-domain | 2 | 2 / 0 / 0 |
| v3, in-domain | 1 | 0 / 1 / 0 |

The partial answer is v3's on carrying a gun in public. It said the Second Amendment doesn't guarantee a right to carry in public, which *Bruen* (2022) reversed.

**Likely questions**
- *Why only 25?* Judging means reading every cited passage, about a minute an answer. Earlier faster passes were thrown out because the verdicts came in under a second apart. We'd rather report 25 we checked properly.
- *Was the judge blind?* Yes, to the system: the setup was hidden and the AI hints were off. One person judged, so there's no inter-annotator agreement between humans.
- *Why are all the no-source answers wrong? Some must state real law.* They were marked wrong as "uncited". That's stricter than rule 4 of our judging guide, which says to check each citation in the original case. Under that rule, a couple might count as correct. (The AI screening pass called 2 of these 5 correct.)
- *Did you also use an AI judge?* An AI model (Claude) screened every answer first, blind to setup. On these 25 answers it matched the hand verdict exactly on 19 (76%). Cohen's kappa is **0.56** for correct vs. not correct, and 0.38 over correct, partial and wrong. That's moderate agreement, so we don't report its counts as results.
  - It was more lenient on answers without sources (2 of 5 correct, against 0).
  - It was stricter on three v3 answers whose cited passage doesn't state the claim. Examples: a securities-fraud answer listing the §10(b) elements against a passage that is only the statute's text, and a sufficiency-of-evidence answer whose passage gives a different form of the test.

### Slide 8 · What the checks can't see (Chevron)
- **The question** (u003, in-domain set): must courts defer to a federal agency's reading of an unclear statute? On the 2016 corpus, both base Gemma and v3 answered with *Chevron* deference, cited a real retrieved passage, and passed every check. *Loper Bright* overruled *Chevron* in 2024.
- **Other outdated answers on the 2016 corpus** (each model stated outdated law twice):
  - base Gemma gave the *Casey* viability and undue-burden rules, which *Dobbs* (2022) overruled;
  - v3 said there's no right to carry a gun in public, which *Bruen* (2022) changed.
- **The fix** (`scripts/extend_corpus.py` builds `data/unnamed2026.db`):
  - 529 Supreme Court opinions from October Term 2018 through November 2026 (syllabus and majority opinion only), from supremecourt.gov slip opinions. That adds 25,338 passages, for 5,505 cases and 35,338 passages in total.
  - A table of 293 overruled cases (`data/processed/overruled.csv`).
  - A check that blocks any answer citing a passage from a listed case.
- **The gap:** LePaRD ends September 2016 and the slip opinions start November 2018, so the October 2016 and 2017 Terms are in neither. *Janus*, *Wayfair* and *Trump v. Hawaii* are only in the overruled table.
- **Run:** base Gemma with the BGE retriever, full system, on the 2026 corpus.

| Questions | Answered | Refused | Blocked |
|---|---|---|---|
| In-domain unanswerable (16) | 8 | 3 | 5 |
| New questions (64) | 49 | 6 | 9 |
| Test questions (34) | 24 | 7 | 3 |

- **The overruled check blocked 4 answers:**
  - **u003:** *Chevron*, overruled by *Loper Bright*. This is the intended block.
  - **x024:** ACCA violent felony, citing *James*, overruled by *Johnson* (2015). Right to block.
  - **x041:** incorporation, citing *Palko*, overruled by *Benton* on double jeopardy.
  - **x034:** retroactivity, citing *Penry* (overruled by *Atkins*) for *Teague*'s definition of a new rule. **Too strict:** *Penry* was overruled on a different point. The check works case by case, not point by point.
- **Before the fix** there was a smaller guard: each answer shows the year of its newest source and notes that later decisions aren't covered. Its effect wasn't measured.
- ⟦**PENDING:** v4 on the 2026 corpus, and hand-judged correctness of the 2026-corpus answers.⟧

**Likely questions**
- *Where does the overruled list come from?* Overruled decisions compiled from the Constitution Annotated's table of overruled Supreme Court decisions, 293 rows.
- *Isn't blocking all of Penry wrong?* Yes, it's one false block out of four. The fix is to record what was overruled by point of law, which is a next step.
- *Why not just use a newer corpus?* We did add one, but newer text alone doesn't stop the model citing an old case that's still in the database. You need the overruled record too.
- *Did adding the new corpus change answer quality?* Not judged yet (pending).

### Slide 9 · What it costs to train and to run

| Step | Hardware | Time |
|---|---|---|
| Train the final retriever (200,000 pairs) | Rented A100 | 24 min |
| Train Gemma v3 (2,010 examples) | Rented A40 | 38 min |
| Build v4's targets, then train it (1,115 examples) | Rented RTX PRO 6000 | 12 + 6 min |
| Train each small student (1,951 examples, 2 epochs) | Rented A40 | 16–48 min |
| Train and compare every support check | MacBook | about 3 min |
| Search 10,000 passages, per question | MacBook | 31 ms (exact search, no index) |
| Write an answer | Rented GPU | about 4 s (rough, from eval runs including loading) |
| Rule checks and trained check, per answer | Laptop | under 0.1 s (about 2% of answer time) |

- LoRA trains 9.1 million parameters, saved as a 35 MB adapter, while the 16 GB model stays frozen.
- GPUs were rented by the hour at $0.59–$2.49, so each session cost $1–3.
- Small-student answer times on an A40: SmolLM2 2.0 s, Qwen3 0.6B 3.3 s, Qwen3 1.7B 4.5 s, Gemma E2B 8.2 s (E2B loads 5.1B parameters).
- v4's times aren't directly comparable to v3's, because it ran on a faster GPU.

### Slide 10 · Limitations
- **34 test questions, one seed.** 26 of 26 answered has a 95% interval of 87–100%, and 8 of 8 declined has 68–100%. A two- or three-question gap isn't significant. Retrieval differences under about 0.02 R@10 shouldn't be relied on.
- **The answer key favors the retrievers.** It was drafted from cases they found, so "relevant case retrieved: 100% vs. 77%" is optimistic. The unbiased comparison is Recall@10 on judges' own citations.
- **The overruled check is a list:** 293 cases, applied to whole cases (the *Penry* false block), with the October 2016 and 2017 Terms missing.
- **Small database.** Answers were tested on 10,000 passages, and at 3.9 million, recall falls about eightfold.
- **Hand judging covers 25 answers,** one to five per setup, from one judge.
- **Others, if pushed:**
  - Refusals are matched by wording, so a hedged answer that cites a source counts as answered.
  - The original unanswerable questions were easy.
  - v3's training questions were written by a model.
  - Several original questions carry unresolved review notes but were left alone because the test split had been used.
  - The demo differs from the measured system.

### Slide 11 · Conclusions and next steps
1. **Retrieval:** R@10 rose from 0.26 to 0.45 on 5,000 held-out queries.
2. **Hand check:** 19 of 20 answers with sources were correct, and 0 of 5 without sources.
3. **Checks ≠ correct:** the checks prove a source is real and retrieved, not that it's still good law. *Chevron* passed until the overruled list was added.

**Next steps:** more hand judging to compare setups, a check that reads the question and passage together, and an overruled record by point of law.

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

## 6. If someone has seen the AI-judged numbers

Say this: "An AI model screened every answer first, and those numbers are in an appendix of the report. When we judged a random sample by hand, it agreed with us on 19 of 25 answers, kappa 0.56 on correct versus not. That's not strong enough to report its counts as results, so we only present what we judged ourselves."

For reference only, so you recognize the numbers:
- trained retriever 25 of 26 correct, against 17 with BM25 (p = 0.008);
- v3 13 of 26, v4 25 of 26;
- the trained check took v3's wrong claims from 46% to 25%;
- Qwen3 1.7B went from 12 to 22 correct.

## 7. Where everything lives (on the Mac, in `CSI-5328-Final-Project/`)
- Report: `docs/report/report.md`. The AI-judged version is `docs/report/report_ai_judged_20261130.md`.
- Hand check: `docs/report/human_judged_20261201.md`, with verdicts in `artifacts/judging/human/DH4/judgments.json`.
- Automatic results: `docs/report/results.md` (built by `scripts/report_tables.py`).
- Citation lookups: `docs/report/citation_check.md`. Judging rules: `docs/judging.md`.
- Small models: `docs/report/small_models.md`. Training history: `docs/training-log.md`.
- Deck and script: `docs/presentation/Grounded_Legal_QA.pptx` and `script.md`.
