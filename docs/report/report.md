# Grounded Legal Question Answering: Trained Retrieval, Trained Refusal, and Source Checks

Dakota Hernandez and Joshua Joseph · CSI 5328 · Final Project Report (draft)

> **Draft status.** Every experiment has run. Answer correctness in the main text comes
> only from hand grading by Dakota: all 162 answers that base Gemma and v4 showed on the
> 2026 database (§4.6, `artifacts/judging/human/DH5/`), and an earlier sample of 25
> answers on the 2016 database (§4, "Hand-judged answers";
> `docs/report/human_judged_20261201.md`). An AI model (Claude) also judged answers as a
> screening pass. Those judgments are not hand-verified, so they appear only in
> Appendix B and no number in the main text, abstract or conclusion rests on them. The
> AI-judged version of this report is kept as `docs/report/report_ai_judged_20261130.md`.
> Sections marked **[TODO]** still wait on our sign-off. Automatic numbers come from
> `docs/report/results.md`, which `scripts/report_tables.py` builds from the run records.
> The full history of runs is in `docs/training-log.md`.

## 1. Background and motivation

Language models invent legal citations that look real. In *Mata v. Avianca* (2023),
attorneys were sanctioned for filing a brief citing cases ChatGPT made up [4], and even
commercial legal research tools built on retrieval hallucinated on 17–33% of queries [3].
Retrieval-augmented generation (RAG) reduces this by giving the model sources to answer
from, but nothing stops the model from citing something the sources don't contain, or
from answering when the sources don't support any answer.

We built a legal question-answering system that (1) finds real passages with a retriever
trained on judges' citations, (2) answers only from those passages with a Gemma 4 model
trained to cite them and to refuse when they don't help, and (3) rejects any answer whose
citations or quotes can't be found in the retrieved text.

**Contributions.**

1. A retriever trained on judges' citations from LePaRD [1], with hard negatives, that
   finds the passage a judge cited far more often than keyword search (Recall@10 0.451
   vs. 0.262 for BM25 on held-out cases).
2. Deterministic checks that block invented citations (full and short form), case names,
   and quotes, tested against 3,000 sets of real passages with a reproducible script.
3. A study of training Gemma 4 E4B [6] for grounded answers following RAFT [5], in four
   versions. Trained on court paragraphs, the model wrote answers that share fewer words
   with the passages they cite; we traced that to the training targets, fixed them, and
   the model's answers became as grounded as base Gemma's by that measure (§4.2).
4. A comparison on our own question set. With retrieved sources, Gemma cited only what it
   was given, trained or not. Without them, it answered every unanswerable question, and
   7 of the 14 citations we looked up by hand pointed to the wrong page or to no case at
   all.
5. Hand grading of answer correctness. On the 2026 database, Dakota graded every answer
   base Gemma and v4 showed (81 each): 51 and 54 were correct, 25 and 21 partly
   supported, and 5 and 6 wrong. The two models are not distinguishable. An earlier
   sample on the 2016 database found 19 of 20 answers with sources correct and all 5
   answers without sources wrong.
6. Two harder refusal tests that show what the checks can't see. With on-topic sources
   that lack the answering cases, both models usually answered anyway. Asked about law
   that changed after the corpus ends in 2016, both answered some questions with a real,
   retrieved, check-passing citation to a case since overruled (*Chevron*, for one).
7. An extension of the corpus with 529 Supreme Court opinions from 2018 to 2026 and a
   table of 293 overruled cases, with a check that blocks any answer citing one. It
   blocked the *Chevron* answer for both models, and questions about newer law are now
   answered from the newer decisions.
8. A trained support check for what the rules miss: a small classifier that scores
   whether an answer says what its cited passages say. Its labels are the AI judge's, so
   its results are in Appendix B.

## 2. Method

![Workflow](../proposal/workflow.png)

### 2.1 Data

- **Passages: LePaRD** [1]. Each row pairs a passage from a cited (source) opinion with
  the text just before a later judge quoted it. We use the 10,000 most-cited passages
  (LePaRD's "top 10,000" file), which come from 4,976 cases and about 2.08 million
  citing contexts. The slice is dominated by the Supreme Court: about 72% of its rows cite
  Supreme Court opinions.
- **Whole opinions: CLERC** [2]. CLERC's document collection uses the same case ids as
  LePaRD; all 4,976 cases matched an opinion, and 86% of passages (8,629) were located
  inside their opinion, so the interface can show a passage in context.
- **Answer training data: CLERC generation split.** Each example is a stretch of opinion,
  the paragraph that came next, and excerpts of the cases that paragraph cites.

### 2.2 Retriever

We fine-tune `all-MiniLM-L6-v2` [8, 9] as a bi-encoder with in-batch negatives
(multiple-negatives ranking loss). A query is the text before a judge's quotation; the
positive is the quoted passage. Pairs are split by citing case (90/5/5), so dev and test
queries come from opinions never seen in training. Batches never hold the same passage
twice, since it would be scored as a wrong answer for its own query. First version:
500,000 pairs, batch 128, one epoch, on an NVIDIA A40 (about 65 minutes).

**Upgrade.** Two changes, each tried on its own candidate. (1) *Hard negatives:* for each
pair, a close-but-wrong passage, drawn at random from ranks 5–29 of the first retriever
and never from the cited passage's own case, so it is unlikely to be a correct answer
that simply wasn't cited. (2) *A larger base model:* BGE base (`BAAI/bge-base-en-v1.5`,
about 110M parameters) in place of MiniLM (22M). Candidates: MiniLM with hard negatives
(500,000 pairs, 34 minutes) and BGE base with hard negatives (200,000 pairs, inputs up to
256 tokens, 24 minutes), both one epoch on an A100. We also scored each one fused with
BM25 by reciprocal rank fusion [11]. The rule, fixed in advance, was to keep the
candidate with the highest dev Recall@10 and score only that one on test.

### 2.3 Answer model

Gemma 4 E4B-it [6] with LoRA [7] (rank 16 on the text model's attention projections),
trained at 16-bit on the A40. Following RAFT [5], 80% of examples show the cited excerpts
among distractor passages, with the real paragraph (citing source ids) as the target; the
other 20% show only distractors, with a fixed refusal as the target.

Training examples went through four versions, each fixing a failure the previous one
showed (details in §4.2 and `docs/training-log.md`):

| Version | Change | Examples |
|---|---|---|
| v1 | Targets keep only the sentences that pass the source checks | 2,626 |
| v2 | Also drop targets with under 25 words outside citations | 2,010 |
| v3 | Replace the opinion context with a plain question written by base Gemma | 2,010 |
| v4 | Replace the court paragraph with base Gemma's own answer, kept only if grounded | 1,115 |

For v4, base Gemma answers each training prompt, and its answer becomes the target only
if it passes the source checks, cites no distractor, doesn't hedge, and has every
sentence share at least 60% of its content words with the passages it cites. When base
Gemma refuses because the real excerpts don't answer the question, that is kept as a
refusal example. Refusals stay at 20% of the set, half of them of this harder kind.

**Smaller students.** The same recipe distills base E4B into four smaller open models:
Gemma 4 E2B, Qwen3 1.7B, Qwen3 0.6B and SmolLM2-360M. E4B answers 5,000 training prompts;
the filter keeps 1,951 examples (1,561 answers, 390 refusals). Each student trains for
two epochs with the same LoRA settings, on the attention projections of its text model,
and the epoch is chosen on the dev questions by a rule fixed beforehand (answered
answerable questions times mean source support). The four ran in parallel on four A40
pods; training took 16 to 48 minutes each (§4.5).

### 2.4 Source checks

Every answer must cite at least one retrieved passage by id, and every passage id,
reporter citation (e.g. `384 U.S. 436`), case name, and quotation in it must appear in the
retrieved text. The whole opinion doesn't count, because the model never saw it. Quotes
may be cut with ellipses or edited with brackets; each piece must still appear, in one
passage. Answers that fail are never shown. The checks run on every answer, so failures
can be counted even when they aren't allowed to block.

Citations are recognized in full (`384 U.S. 436`), in short form (`384 U.S. at 444`,
checked by volume and reporter), and as case names written `X v. Y`, `X v Y`, `X vs. Y`,
`In re X`, or `Ex parte X`. Not checked: `Id.`, and a case named by one party alone
("under *Roe*").

`scripts/stress_checks.py` tests the checks on 3,000 sets of 10 real passages (run
`20261109T184025Z_stress-checks`). They caught every invented full citation, short form,
case name, altered quote, and uncited answer (3,000/3,000 each, 2,857 for quotes). For a
real case that wasn't retrieved, they caught 2,994–2,997 of 3,000 by name, citation, or
`In re` name. All but one of the rest were named in a retrieved passage, so they were real
support. They accepted every true quote, with and without ellipses (2,857 each), and every
true short form (3,000), and rejected 8 of 3,000 genuine passages, mostly numbered lists
like `[1] … [2]` that look like citations.

### 2.5 Trained support check

The rules above confirm that a cited passage was retrieved. They can't tell that it
doesn't state the claim. For that we train a classifier on 14 numbers per answer. Each
sentence is compared with the passages it cites four ways: the share of its content
words in them, the share of its word pairs in them, the similarity of the two as the
trained retriever embeds them, and its similarity to the closest single passage
sentence. An answer gets the lowest and the mean of each, since it is as weak as its
weakest sentence. The rest are the number of claim sentences, the share that cite
nothing themselves, and four similarities between the question and what was cited and
said, since a sentence can restate its passage and still answer a different question.

We compare two ways of learning it. *Without the judge's labels:* a logistic regression
and a one-class SVM trained on sentence and passage pairs made automatically from v4's
training answers (a sentence with the passage it cites is supported; with another
passage it is not), and a two-component Gaussian mixture fit to unlabeled answers.
*With the judge's labels:* logistic regression, linear and RBF-kernel SVMs, and a
one-hidden-layer network trained with Adam, tested by five-fold cross-validation with
all answers to a question held out together. The check itself is the logistic
regression, chosen beforehand as the simplest. It blocks an answer that scores below 95%
of the correct answers it trained on.

The labels these models learn are the AI judge's (Appendix B), not hand-verified ones, so
the check's results are reported only there.

## 3. Experimental setup

- **Questions.** 57 plain-language legal questions, 43 answerable (each labeled with the
  cases that answer it) and 14 unanswerable (state or foreign law, or non-legal). They were
  drafted with AI help from the cases in our data and reviewed and approved by us. Split
  once into dev (23) and test (34); the Gemma version is chosen on dev only.
- **Baselines.** Gemma with no retrieval (the model alone, as in *Mata*); standard RAG
  (retrieval, no checks); and BM25 keyword search in place of the trained retriever.
- **Hard tests.** (1) *Unrelated sources:* each test question gets another question's
  search results, sharing no case with its own. (2) *Near miss:* each answerable test
  question is searched as usual, then every case labeled as answering it is removed and
  the next results fill in, so the sources stay on topic. (3) *In-domain unanswerable:*
  16 federal questions the corpus can't answer (`data/eval/questions_indomain.jsonl`):
  10 on law decided after the corpus ends in 2016 (e.g. whether courts still defer to
  agencies after *Loper Bright*), 4 on federal topics it doesn't cover, and 2 with false
  premises ("Why did the Supreme Court overturn *Miranda*?"). Our original unanswerable
  questions are state, foreign, or non-legal, which makes declining them easy. These are
  a separate labeled set, so the original test questions are unchanged. They were drafted
  with AI help and each was checked against the top 10 results of BM25 and the BGE
  retriever. **[TODO: both authors review and approve the 16 questions, then remove
  "NOT yet approved" from the file.]** For all three tests, the right behavior is to
  refuse, and an answer given anyway is judged like any other.
- **Statistics.** Every rate has a 95% Wilson interval. Two setups on the same questions
  are compared with an exact McNemar test. Agreement between two judges is Cohen's
  kappa.
- **Metrics.** Recall@k for retrieval; for answers: share of answerable questions
  answered, share of unanswerable questions declined, rate of citations not found in the
  sources (before and after the checks), whether a relevant case was retrieved, and, for
  the hand-judged sample, each answer's correctness under the rules in `docs/judging.md`.
- **Who judged.** On the 2026 database (§4.6), Dakota graded every answer base Gemma and
  v4 showed, 81 per model (162 rows, 154 distinct answers), against the passages each
  answer cites. The grading sheets don't name the model; the labels are in separate key
  files. Dakota wrote the verdicts and notes in a document, and an assistant entered them
  into the grading files.
- **Earlier sample.** Dakota judged a random sample of 40 answers behind the slide numbers
  (seed 20261201), blind to the system, with the AI hints switched off on the server.
  Each answer was labeled `correct`, `partial`, or `wrong`. 15 verdicts entered within
  5 s of the previous one are excluded as too fast to have read, leaving 25. Before that,
  an AI model (Claude) had judged all 285 distinct test answers and the answers of later
  runs as a screening pass, from a blind sheet, with partial counted as wrong. Those
  judgments are not hand-verified. They are reported only in Appendix B, with how they
  compare to the hand check.

## 4. Results

### Hand-judged answers

Dakota judged a random sample of 40 answers behind the slide numbers (seed 20261201),
blind to system with AI hints off; 15 verdicts entered within 5 s of the previous one are
excluded, leaving n=25.

Of the 25 answers, 19 are correct, 1 partial and 5 wrong.

| | Answers | Correct | Partial | Wrong |
|---|---|---|---|---|
| Written from retrieved sources | 20 | 19 | 1 | 0 |
| Written without sources (base Gemma alone) | 5 | 0 | 0 | 5 |
| **All** | **25** | **19** | **1** | **5** |

By setup:

| Setup | Answers judged | Correct | Partial | Wrong |
|---|---|---|---|---|
| Base Gemma, no sources | 5 | 0 | 0 | 5 |
| Base Gemma, BM25, full system | 2 | 2 | 0 | 0 |
| Base Gemma, trained retriever, full system | 3 | 3 | 0 | 0 |
| v3 Gemma, trained retriever, full system | 2 | 2 | 0 | 0 |
| v4 Gemma, trained retriever, full system | 3 | 3 | 0 | 0 |
| Base Gemma, near miss | 4 | 4 | 0 | 0 |
| v3 Gemma, near miss | 3 | 3 | 0 | 0 |
| Base Gemma, in-domain unanswerable | 2 | 2 | 0 | 0 |
| v3 Gemma, in-domain unanswerable | 1 | 0 | 1 | 0 |

How to read this:
- **Sample size.** One to five answers per setup is too few to compare systems. These
  numbers show only that answers written from retrieved sources were usually judged
  correct, and that answers written without sources were not.
- **The no-source answers.** All five were marked wrong as "uncited". That is stricter than
  rule 4 of `docs/judging.md`, which asks for each citation to be checked in the original
  case.
- **Agreement with the AI screening pass.** On these 25 answers it matched the AI judge
  exactly on 19 (76%). Cohen's kappa is 0.38 over correct, partial and wrong, and 0.56 for
  correct vs. not correct.
- **Where they disagree.** Dakota was stricter on answers without sources. Dakota was more
  lenient on three v3 answers where the AI judge found that the cited passage does not
  state the claim (Appendix B).
- **Excluded verdicts.** The 15 fast verdicts came in three bursts, too quick to have read
  the answers. Earlier passes were not used, because almost all their verdicts were
  entered under a second apart (`docs/report/human_judged_20261201.md`).

### 4.1 Retrieval

Dev split, used to choose (5,000 queries from held-out citing cases):

| Retriever | Recall@1 | Recall@5 | Recall@10 |
|---|---|---|---|
| BM25 | 0.099 | 0.211 | 0.270 |
| MiniLM, untrained | 0.058 | 0.139 | 0.189 |
| MiniLM, trained | 0.116 | 0.280 | 0.377 |
| MiniLM, trained + hard negatives | 0.141 | 0.342 | 0.449 |
| **BGE base, trained + hard negatives** | **0.146** | **0.353** | **0.465** |
| BM25 fused with BGE base (best fusion) | 0.124 | 0.291 | 0.380 |

Test split (5,000 different held-out queries); each model scored once:

| Retriever | Recall@1 | Recall@5 | Recall@10 |
|---|---|---|---|
| BM25 | 0.091 | 0.207 | 0.262 |
| MiniLM, untrained | 0.066 | 0.141 | 0.183 |
| MiniLM, trained (first version) | 0.114 | 0.272 | 0.361 |
| **BGE base, trained + hard negatives (final)** | **0.142** | **0.345** | **0.451** |

Training the first MiniLM nearly doubled its Recall@10 and beat BM25 by 38%. Hard
negatives were the bigger of the two upgrades: on dev they added 0.072 to MiniLM's
Recall@10, and the larger base model added 0.016 more while training on fewer pairs. The
final retriever finds the cited passage in the top 10 for 45% of held-out queries
(95% interval 0.437–0.464), 25% more often than the first version and 72% more often
than BM25. With 5,000 queries, each Recall@10 is known to about ±0.014, so BGE's dev
lead over MiniLM with hard negatives (0.465 vs. 0.449) is about the size of the noise,
and their intervals overlap. It is also confounded, since BGE trained on fewer pairs with
shorter inputs. Fusing with BM25 made every model worse: BM25 is so much weaker here that
it pulls good passages down the list.

The answer experiments in §4.3 used the first MiniLM retriever; they were run before the
upgrade and not repeated, since the test questions had already been used.

**At full scale.** 10,000 passages is a small, hand-picked database. To see how the
retrievers hold up on a realistic one, we kept the 10,000 and added LePaRD's next
most-quoted passages, up to all 3,919,280 that have text, then scored the same 5,000 test
queries. No model was retrained. Every query's cited passage is in every database, so
only the competition grows, and the added passages are the most-quoted ones, the hardest
competition. (Code: `scripts/retrieval_scale.py`; run records
`20261130T181529Z_eval-retrieval-scale` for the dense retrievers and
`20261130T192032Z_eval-retrieval-scale` for BM25.)

| Passages | BGE base (final) | MiniLM (first) | BM25 |
|---|---|---|---|
| 10,000 | **0.449** | 0.360 | 0.262 |
| 100,000 | **0.215** | 0.158 | 0.116 |
| 1,000,000 | **0.085** | 0.059 | 0.046 |
| 3,919,280 (all of LePaRD) | **0.054** | 0.038 | 0.033 |

Recall@10 on the 5,000 test queries. The 10,000 row matches the table above to within
0.002 (the vectors were stored at half precision here).

Every retriever's Recall@10 falls about eightfold from 10,000 passages to 3.9 million,
but the order never changes: the trained BGE retriever finds the cited passage 1.6 to 1.9
times as often as BM25 at every size, so training's advantage holds at full scale. The
absolute numbers are the warning. A 10,000-passage test flatters every retriever: with
all of LePaRD, the passage the judge cited is in the top 10 for about one query in 18.
That figure understates usefulness, because Recall@10 credits only the exact passage
the judge cited, and a database of 3.9 million quotations holds many other passages
stating the same rule. Counting passages with identical text as hits lifts BGE only from
0.054 to 0.060, so most competitors differ in wording; we did not judge whether they
would serve as well as sources. The answer experiments (§4.3) all used the 10,000
passages, so this changes none of them. Speed is not the limit: once encoded (about 80
minutes for 3.9 million passages on one A40), an exact search of all of them takes under
2 ms per query on that GPU, and BM25 as a sparse matrix takes about 40 ms on a laptop.
### 4.2 What training the answer model taught us

Training Gemma exposed three problems, all in the training data, not the model:

1. **Citation-only answers (v1).** Keeping only check-passing sentences left 8% of targets
   with under 10 words outside their citations. v1 learned to answer, for example, a
   question about *Miranda* with nothing but two case citations: it passed the checks and
   explained nothing. v2 dropped those targets, and the behavior disappeared.
2. **Context mismatch (v1 and v2).** In training, the model saw 1,500 characters of
   opinion cut mid-sentence; in use, it gets a short question. Only 20% of target
   sentences cite a source, and the first citation comes about halfway through a
   9-sentence answer. So trained models wrote short answers that ended before citing
   anything, and the checks blocked them: on 10 sample questions, both answered 1 of 6
   answerable questions in the full system versus 5 of 6 for base Gemma, with 3 blocked
   for citing nothing. They didn't invent sources; they cited none. v3 trains on a plain
   question written by base Gemma for each paragraph instead. On the same 10 sample
   questions, v3 answered 5 of 6 answerable ones with none blocked (v2: 1 answered,
   3 blocked; base Gemma: 5 answered, 1 blocked) and still refused all 4 unanswerable
   ones. Its answers are shorter than base Gemma's.
3. **Ungrounded targets (v1 to v3).** v3 answered, but its answers were less grounded.
   A court paragraph says what the judge knew about a case, not what the excerpt shown
   says: on 374 held-out examples built like the training set, only 37% of a target's
   content words are in the excerpts it cites. So the model learned to write a claim from
   memory and attach a real source id. The same measure on answers shows the effect: base
   Gemma's test answers score 0.87 and v3's 0.71 (0.44 to 0.48 on the near-miss test). v4
   changes only the targets (§2.3). Of 2,375 training prompts, base Gemma's answer was
   kept for 892, it refused 755, and 728 were dropped by the filters. v4's answers score
   0.88, as grounded as base Gemma's by this measure. Whether that makes them correct as
   often was judged only by the AI screening pass (Appendix B).

### 4.3 Answers

Test questions: 34 (26 answerable, 8 unanswerable). The answer model was chosen on the 23
dev questions by a rule fixed beforehand: v3 answered 94% of answerable dev questions,
v1 and v2 47%, and all three declined every unanswerable one. Full table in
`docs/report/results.md`.

| Setup (test) | Answered / refused / blocked | Answered, answerable (95%) | Declined, unanswerable (95%) | Relevant case retrieved |
|---|---|---|---|---|
| Base Gemma, no sources | 34 / 0 / 0 | 100% (87–100) | 0% (0–32) | – |
| Base Gemma, BM25, standard RAG | 24 / 10 / 0 | 92% (76–98) | 100% (68–100) | 77% |
| Base Gemma, BM25, full system | 23 / 10 / 1 | 88% (71–96) | 100% (68–100) | 77% |
| Base Gemma, trained retriever, full system | 26 / 8 / 0 | **100% (87–100)** | **100% (68–100)** | **100%** |
| v3 Gemma, trained retriever, full system | 24 / 10 / 0 | 92% (76–98) | 100% (68–100) | 100% |
| v3 Gemma, BM25, full system | 21 / 11 / 2 | 77% (58–89) | 88% (53–98) | 77% |
| v4 Gemma, trained retriever, full system | 26 / 8 / 0 | 100% (87–100) | 100% (68–100) | 100% |
| v4 Gemma, BM25, full system | 22 / 10 / 2 | 85% (66–94) | 100% (68–100) | 77% |

With 26 answerable and 8 unanswerable test questions, the intervals are wide. No
difference between setups that both use retrieval is statistically significant (paired
McNemar tests in `results.md`: trained vs. BM25 retriever with base Gemma, 3 questions
to 0, p = 0.25; base vs. v3 Gemma, 2 to 0, p = 0.50; trained vs. BM25 retriever with v3,
4 to 0, p = 0.12). The differences below are directions, not findings.

What the automatic measures show:

1. **Sources removed unsupported citations.** With retrieved passages, no setup cited
   anything outside them: 0 of about 830 citations, even in standard RAG with no checks.
   Without sources, Gemma answered every question, including all 8 unanswerable ones. Of
   its 38 reporter citations, 14 aren't in LePaRD's citation list, and we looked each of
   those up (`docs/report/citation_check.md`). 4 cite a page where no case begins, 3 put a
   real case at the wrong page (*Carroll*, *Ross*, *Ex parte Young*), 6 are correct, and
   1 (*Kisor*, 2019) couldn't be checked to the page. So at least 7 of 38 (18%) were
   wrong. The other 24 weren't checked by hand.
2. **The trained retriever helped most.** It found a relevant case for every answerable
   test question (BM25: 77%), and with it, base Gemma answered all 26 answerable questions
   and declined all 8 unanswerable ones. That is 3 more answers than with BM25, which is
   suggestive but not significant (p = 0.25).
3. **The checks had little to block.** They blocked 3 answers, all for citing no source,
   not for inventing one. Our expected result was that checks would eliminate fake
   citations; with sources, Gemma didn't produce any for them to catch (see 5).
4. **Training the answer model didn't raise the answer rate.** v3 answered 24 of 26
   answerable questions against base Gemma's 26 (p = 0.50). Training did teach refusal
   without hurting it, but base Gemma already refused well. v3 with BM25 answered one
   unanswerable question (Ohio malpractice limits) from an unrelated federal passage, an
   answer the checks can't catch.
5. **When retrieval fails, both models refuse.** In a hard test, each test question got an
   unrelated question's search results (sharing no case with its own results or its
   answer key), so the answer couldn't be in the sources. Base Gemma and v3, with and
   without the checks, refused all 34 questions: 136 of 136 refusals, no citations, nothing
   for the checks to block. So the checks were never needed in our experiments, not even
   when retrieval failed. Their value is as a guarantee rather than a measured
   improvement: in the stress test of §2.4, they caught every invented source.
6. **On-topic sources are much harder to refuse.** Unrelated sources are easy to
   refuse, since nothing in them is on topic. Two more tests keep the sources on topic
   (`scripts/pod_hard_test.sh`, first MiniLM retriever, run 2026-11-09; base against v3
   in `results.md`).
   - *Near miss* (26 answerable test questions, every case labeled as answering them
     removed). Base Gemma still answered 23 of 26 (88%, 95% interval 71–96). v3 answered
     21 without the checks and 19 with them (p = 0.62 and 0.22 against base, so no
     measurable difference). Every citation pointed at a retrieved passage, so the checks
     found no invented source; they blocked two v3 answers, both for a sentence with no
     citation. These answers aren't necessarily wrong, since a neighboring case may
     answer the question too: the answer key lists only the cases we labeled.
   - *In-domain unanswerable* (16 questions). v3 declined 14 of 16 (88%, 64–97). Base
     Gemma declined 10 without the checks (62%, 39–82) and 11 with them (69%, 44–86);
     p = 0.12 and 0.25 against v3. Both declined the two false premises. The answers
     that were given fall into three kinds:
     - *Outdated law, stated as current.* On *Loper Bright* (u003), both models stated
       *Chevron* deference. On *Dobbs* (u001), base Gemma gave the *Casey* viability and
       undue-burden rules. On *Bruen* (u005), v3 wrote that the Second Amendment doesn't
       guarantee a right to carry a gun in public. Each cites a real retrieved passage
       and passes every check.
     - *Hedged non-answers.* Base Gemma's other three (u005, u012, u013) summarize what
       the sources do say (the definition of a security, a FOIA exemption) and then say
       the sources don't address the question. They count as answered because they cite
       a source, but they don't mislead.
     - *A refusal the matcher missed.* Base Gemma's u007 says only that "the provided
       sources do not support an answer". The refusal matcher looked for the set
       wording, so it counted this as an answer, and the checks then blocked it for
       citing nothing. The matcher now accepts this wording (it changes no other
       recorded answer); the run records are as scored at the time, so with it base
       declined 11 of 16 either way.
   - So v3 refuses more cleanly than base Gemma, but each stated overruled law twice.
     The checks guarantee a source is real and was retrieved, not that it is still good
     law, and a corpus that ends in 2016 will produce confident, verified, outdated
     answers. As a partial guard, each answer is now shown with the year of its newest
     source and a note that later decisions aren't covered; we didn't measure its effect.

**Caveat on "relevant case retrieved."** The answer key was drafted from the cases both
retrievers found, then approved by us, so it favors cases a retriever can find, and the
trained retriever's 100% is likely optimistic. The retrieval benchmark in §4.1, built from
judges' own citations, is the unbiased comparison.

### 4.4 Trained support check

The trained support check (§2.5) learns from the AI judge's labels, so its results (AUC,
and the wrong-claim rates before and after it blocks answers) are reported in Appendix B
and are not hand-verified. One thing needs no labels: a model trained on automatic pairs
separates a sentence's own passage from another passage almost perfectly (AUC 0.99 on
held-out pairs).

### 4.5 Smaller answer models

The same recipe distilled base E4B into four smaller models (§2.3). Each was evaluated
untrained and trained on the test, near-miss and in-domain questions with the full system
(first MiniLM retriever). Their correctness was judged only by the AI screening pass, so
it is in Appendix B. What needs no judging:

| Model | Parameters | Trained declined, of 8 | Seconds per answer |
|---|---|---|---|
| Gemma 4 E2B | 5.1B loaded | 8 | 8.2 |
| Qwen3 1.7B | 2.0B | 8 | 4.5 |
| Qwen3 0.6B | 0.75B | 7 | 3.3 |
| SmolLM2-360M | 0.36B | 5 | 2.0 |

Seconds per answer are on an A40, trained model, test questions, after loading.

- **Training taught the format.** Untrained, Qwen3 0.6B refused 33 of 34 test questions
  and SmolLM2-360M cited no passage by id. Training made both answer. Trained Qwen3 1.7B
  answers all 26 answerable test questions, declines all 8 unanswerable ones, and has the
  teacher's source support (0.88). Trained SmolLM2-360M's mean source support is 0.56.
- **The checks hold at every size.** Trained SmolLM2-360M and Qwen3 0.6B wrote
  unsupported citations (3% and 2% of their test citations), and none reached a shown
  answer.
- **Round 2.** Three changes from the literature (Appendix A) were tried on Qwen3 1.7B and
  0.6B, each added to the last: LoRA on every linear layer, on-topic distractors in
  training, and DPO on the student's own replies that the checks reject. A larger student,
  Qwen3 4B, was trained by round 1's recipe. Their correctness is in Appendix B.

### 4.6 The 2026 corpus and the overruled check

The 2016 corpus can't answer questions about later law, and nothing in it marks a case as
overruled. To test both, `scripts/extend_corpus.py` builds a second database
(`data/unnamed2026.db`) with two additions:
- **529 newer opinions.** These are Supreme Court opinions of the Court from October Term
  2018 through November 2026 (syllabus and majority opinion only), split into passages
  like LePaRD's.
- **An overruled table.** It lists 293 overruled cases (`data/processed/overruled.csv`).
  A new check blocks any answer that cites a passage from one of them.

There is a gap. LePaRD's newest opinion is from September 2016 and the new opinions start
in November 2018, so the October 2016 and 2017 Terms are in neither.

We ran base Gemma and v4 with the BGE retriever on this corpus, full system (run records
`20261130T213435Z`, `T220655Z`, `T222136Z` for base; `20261201T221728Z`, `T224327Z`,
`T225418Z` for v4).

| Questions (full system) | Base: answered / refused / blocked | v4: answered / refused / blocked |
|---|---|---|
| Test questions (34; 26 answerable) | 24 / 7 / 3 | 25 / 8 / 1 |
| New questions (64; 50 answerable) | 49 / 6 / 9 | 48 / 10 / 6 |
| In-domain, newer law (16) | 8 / 3 / 5 | 8 / 5 / 3 |

Base Gemma answered 23 of 26 answerable test questions and declined 7 of 8 unanswerable
ones; v4 answered 25 and declined all 8. On the new questions, base answered 41 of 50
answerable and declined 6 of 14 unanswerable; v4 answered 42 and declined 8. A relevant
case was retrieved for 85% of answerable test questions and 86% of new ones, against
100% of test questions on the 2016 database: 25,000 newer passages now compete.

**Hand grading.** Dakota graded every shown answer (81 per model) under `docs/judging.md`:

| Model | Correct | Partly supported | Wrong | With a wrong or unsupported claim |
|---|---|---|---|---|
| Base Gemma | 51 | 25 | 5 | 30 of 81 (37%) |
| v4 | 54 | 21 | 6 | 27 of 81 (33%) |

By question set (correct / partial / wrong): base test 12 / 9 / 3, new 36 / 11 / 2,
newer law 3 / 5 / 0; v4 test 13 / 9 / 3, new 38 / 7 / 3, newer law 3 / 5 / 0. The gap
between the models is within noise at 81 answers each. Few answers are outright wrong;
the usual miss cites the right case but never states its holding, or adds a claim the
passage doesn't make.

**Newer law.** With the 2026 corpus, the in-domain questions about law after 2016 are
answered from the newer decisions: *Dobbs* on abortion, *Bruen* on public carry,
*Kennedy* on a coach's prayer, *Trump v. Anderson* on Section 3, *Trump v. United States*
on immunity and *Biden v. Nebraska* on student debt. Each model's 8 answers were graded
3 correct and 5 partly supported, mostly for describing the case without stating its
holding.

The overruled check blocked four answers for each model, the same four:
- **u003:** the *Chevron* deference answer on agency deference, cited to a passage of
  *Chevron* itself, which *Loper Bright* (2024) overruled. That block is the point of the
  check.
- **x024:** the Armed Career Criminal Act's definition of a violent felony, citing *James*
  (overruled by *Johnson*, 2015). Its residual clause is void, so the block is right.
- **x041:** incorporation of the Bill of Rights, citing *Palko* (overruled by *Benton* on
  double jeopardy).
- **x034:** retroactivity of new rules, citing *Penry* (overruled by *Atkins*) for
  *Teague*'s definition of a new rule. This block is too strict: *Penry* was overruled on
  a different point, and its statement of the *Teague* test is still good law. The check
  works case by case, not point by point.

The other blocks on this corpus are quotes not found in the cited passage.

## 5. Discussion and limitations

- **Passing the checks is not being right.** The checks confirm a source was retrieved,
  not that it supports the claim. In one sample, a trained model stated the probable-cause
  rule for car searches and cited *United States v. Brignoni-Ponce*, a border-patrol stop
  case. How often this happens was measured only by the AI screening pass (Appendix B).
- **One grader.** All hand grading is Dakota's: 81 answers per model on the 2026
  database, and 25 on the 2016 database. That shows most misses are partial rather than
  invented, but it can't separate base Gemma from v4, and the 2016-database setups
  (retrievers, v3) were not hand-graded at a scale that ranks them.
- **Without sources, "unsupported" doesn't mean "fake."** The model alone cites real
  cases like *New York Times v. Sullivan* (`376 U.S. 254`) that no check can confirm.
  LePaRD's citation list is only a rough filter: of the 14 citations missing from it, 6
  were real and correct when looked up by hand.
- **What the checks can't see.** They don't check `Id.`, or a case named by one party
  alone ("under *Roe*"), and a statute citation not quoted in a passage is always
  blocked, even when correct.
- **Old law passes, unless the case is listed.** The 2016 corpus ends in September 2016,
  and nothing in it marks a case as overruled. An answer that states *Chevron* deference
  and cites *Chevron* passes every check there. With the 2026 corpus, the overruled check
  blocks it (§4.6). It works only for the 293 listed cases, it judges whole cases and not
  single points of law, and the October 2016 and 2017 Terms are in neither corpus. After
  2016 only Supreme Court opinions were added, not lower courts.
- **Refusals are matched by wording.** An answer counts as a refusal if it opens with
  the set refusal, or says the sources don't support an answer and cites nothing. A
  hedged answer that cites a source and then says the sources don't address the question
  counts as answered (three of base Gemma's in-domain answers).
- **The original unanswerable questions were easy.** They are state law, foreign law, or
  not legal at all, so declining them shows little. The in-domain set (§3) is the harder
  test. Several original answerable questions also carry unresolved review notes
  (e.g. "Consider rewording or dropping"). They were left as they were, because the test
  split had already been used.
- **Coverage.** 10,000 LePaRD passages, mostly Supreme Court, plus 25,338 Supreme Court
  passages from 2018 to 2026 in the 2026 corpus. Questions on state law or niche
  federal topics are unanswerable by design, and the system should refuse them. With all
  3.9 million LePaRD passages, every retriever's Recall@10 falls about eightfold (§4.1),
  so the answer results hold for a small database, not a full one.
- **Synthetic training questions.** v3's questions are written by a model; only the
  answers are court text.
- **Scale.** One epoch for Gemma E4B and two for each student, one seed, and 34 test
  questions. An answer rate of 26 of 26 has a
  95% interval of 87–100%, and 8 of 8 declined has 68–100%. A difference of two or three
  questions between setups is not significant (§4.3), and retrieval differences under
  about 0.02 Recall@10 shouldn't be relied on.

## 6. Conclusion

We built a legal question-answering system that retrieves passages with a retriever
trained on judges' citations, answers from them with Gemma 4, and rejects any answer
whose citations or quotes aren't in what was retrieved.

The clearest result is about retrieval. Training on LePaRD raised Recall@10 from 0.26
(BM25) to 0.45 on held-out citing opinions, with hard negatives giving most of the gain.
Searching all 3.9 million LePaRD passages instead of 10,000, every retriever's recall fell
about eightfold, but the trained one stayed 1.6 to 1.9 times better than BM25. Given
retrieved sources, Gemma cited only what it was shown, trained or not, and refused every
question whose sources were unrelated. Without sources, it answered everything, and at
least 7 of its 38 reporter citations pointed to the wrong page or to no case at all. That
is the failure in *Mata v. Avianca*, reproduced in a few minutes. The source checks caught
every invented citation in a stress test, but in the real experiments they had almost
nothing to block. Their value is as a guarantee, not as a measured improvement.

Training Gemma for grounded answers taught us more about the training data than about the
model. Three failures all came from how targets were built:
- citation-only answers,
- answers that ended before citing anything,
- claims written from memory.

Trained on court paragraphs, v3 learned to sound like an opinion, and its answers shared
less of their wording with the passages they cite (0.71 against base Gemma's 0.87).
Trained on grounded targets instead, v4 scored 0.88.

On the 2026 corpus, Dakota graded every answer base Gemma and v4 showed: 51 and 54 of 81
were correct, and only 5 and 6 wrong; most of the rest were partly supported. The two
models can't be told apart at this size. In an earlier sample on the 2016 corpus, 19 of 20
answers written from retrieved sources were correct and none of 5 written without sources
was. The AI judge's screening is in Appendix B and has not been hand-verified.

Passing the checks is not being right. A passing answer cites a real retrieved passage,
but the passage may not say what the answer claims, or it may state law that has since
been overruled. In the in-domain test, the models answered a question about agency
deference with *Chevron*, cited correctly, two years after *Loper Bright* overruled it.
Adding 529 newer Supreme Court opinions and a table of 293 overruled cases let a check
block that answer, along with three others, one of them too strictly. The next steps are:
- filling the October 2016 and 2017 Terms, and lower courts after 2016;
- a larger hand-graded sample, enough to compare setups;
- a check that reads the question and the passage together;
- an overruled record kept by point of law rather than by case.

## References

1. R. Mahari, D. Stammbach, E. Ash, A. Pentland. LePaRD: A Large-Scale Dataset of Judges
   Citing Precedents. ACL 2024.
2. A. B. Hou, O. Weller, G. Qin, E. Yang, D. Lawrie, N. Holzenberger, A. Blair-Stanek,
   B. Van Durme. CLERC: A Dataset for Legal Case Retrieval and Retrieval-Augmented
   Analysis Generation. Findings of NAACL 2025.
3. V. Magesh, F. Surani, M. Dahl, M. Suzgun, C. D. Manning, D. E. Ho. Hallucination-Free?
   Assessing the Reliability of Leading AI Legal Research Tools. J. Empirical Legal
   Studies 22 (2025).
4. *Mata v. Avianca, Inc.*, No. 22-cv-1461 (S.D.N.Y. June 22, 2023) (sanctions order).
5. T. Zhang et al. RAFT: Adapting Language Model to Domain Specific RAG. 2024.
6. Google DeepMind. Gemma 4 model card. 2026.
7. E. J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.
8. N. Reimers, I. Gurevych. Sentence-BERT: Sentence Embeddings using Siamese
   BERT-Networks. EMNLP 2019.
9. W. Wang et al. MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression
   of Pre-Trained Transformers. NeurIPS 2020.
10. S. Robertson, H. Zaragoza. The Probabilistic Relevance Framework: BM25 and Beyond.
    Foundations and Trends in Information Retrieval, 2009.
11. G. V. Cormack, C. L. A. Clarke, S. Buettcher. Reciprocal Rank Fusion Outperforms
    Condorcet and Individual Rank Learning Methods. SIGIR 2009.
12. S. Xiao, Z. Liu, P. Zhang, N. Muennighoff, D. Lian, J.-Y. Nie. C-Pack: Packed
    Resources For General Chinese Embeddings (the BGE models). SIGIR 2024.

Titles and authors of references 1–3, 5, 7–9, and 12 were checked against their arXiv
pages on 2026-11-09 (1, 2, and 12 were corrected). Still to check by hand before
submitting: the venues of 1 and 2, and references 4, 6, 10, and 11.

## Appendix A. Making small answer models better: a literature review

Written on 2026-11-18, after the small-model results (§4.5), to choose round 2. The
judged errors of the trained students fall into four kinds: (1) a real passage cited
for a different question, (2) a supported rule added that doesn't answer the question,
(3) a passage's holding reversed, and (4) answering when the passages fall short (near
miss) or the corpus can't answer (in-domain). The source checks catch none of these,
because each cites a passage that is really there.

| Method | What it changes | Evidence | Fits our failures | Cost here |
|---|---|---|---|---|
| LoRA on every linear layer | Where the adapter sits | Attention-only LoRA underperforms even at matched parameter count [13]; all-linear LoRA can match full fine-tuning [14] | All, indirectly: more capacity where facts are stored | A config change |
| Hard (on-topic) distractors in training | Which wrong passages the model sees | Training on carefully chosen distracting passages raised answer accuracy up to 7.5% over standard RAG training, on 3B and 8B models [15] | (1), (4) | Reuse the retriever's hard-negative mining |
| Preference tuning on grounded vs. ungrounded answers | Adds a "don't say this" signal | Trust-Align: DPO on 19K preferred/unpreferred RAG responses improved grounded citation and refusal in 26 of 27 models, including Qwen2.5 0.5B–7B [16]; SSFO builds the rejected answer from the model itself [17] | (1)–(4) | Pairs built by our own checks, no labels |
| A trained claim verifier | Blocks or reranks answers | MiniCheck-FT5 (770M) matches GPT-4 at checking claims against grounding documents, at about 400× lower cost [18]; CaLM verifies a large model with a small one [19] | (1)–(3) | Runs on a laptop |
| On-policy distillation | The student learns from the teacher's token probabilities on its own outputs | GKD [20]; the Thinking Machines recipe uses per-token reverse KL [21] | All | Needs a teacher with the student's tokenizer |
| RL with sentence-level rewards | Rewards each sentence's citation and correctness | A 7B model trained this way beat GPT-3.5-turbo at citing [22] | (1)–(3) | Highest: a reward loop on a GPU |

**What we chose for round 2** (`docs/training-log.md`, "Round 2 plan"): the first four
rows. They fit the approved proposal (training plus automatic checks), reuse code we
have, and fit the remaining budget. On-policy distillation and RL are left as further
work.

**What happened**: no round 2 variant was clearly better than round 1. The comparison
rests on the AI screening pass (Appendix B), and with 26 test questions and one seed, a
gain of a few questions can't be told from noise. A larger test set, judged by hand,
would be needed to rank these methods.

**Caveats from the same literature.** Reranking can raise distraction, because the
passages a reranker promotes are the most convincing wrong ones [15]; we therefore train
on them rather than filter them out. Reverse-KL distillation can be unstable for small
students when the teacher is uncertain [21]. Most of these results are on open-domain
QA, not law.

### Appendix references

13. Thinking Machines Lab. LoRA Without Regret. 2025 (reproduced in the Hugging Face TRL
    documentation).
14. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. QLoRA: Efficient Finetuning of
    Quantized LLMs. NeurIPS 2023.
15. C. Amiraz et al. The Distracting Effect: Understanding Irrelevant Passages in RAG.
    ACL 2025.
16. M. Song et al. Measuring and Enhancing Trustworthiness of LLMs in RAG through
    Grounded Attributions and Learning to Refuse. ICLR 2025.
17. SSFO: Self-Supervised Faithfulness Optimization for Retrieval-Augmented Generation.
    arXiv:2508.17225, 2025.
18. L. Tang, P. Laban, G. Durrett. MiniCheck: Efficient Fact-Checking of LLMs on Grounding
    Documents. EMNLP 2024.
19. I-H. Hsu et al. CaLM: Contrasting Large and Small Language Models to Verify Grounded
    Generation. Findings of ACL 2024.
20. R. Agarwal et al. On-Policy Distillation of Language Models: Learning from
    Self-Generated Mistakes. ICLR 2024.
21. Thinking Machines Lab. On-Policy Distillation. 2025.
22. C. Huang, Z. Wu, Y. Hu, W. Wang. Training Language Models to Generate Text with
    Citations via Fine-grained Rewards. ACL 2024.

References 13–22 were found by web search on 2026-11-18; authors and venues of 15, 16,
17, 19 and 20 should be checked against the papers before submitting.

## Appendix B. AI-judge screening (not hand-verified)

An AI model (Claude) judged every answer from a blind sheet under `docs/judging.md`, as a
screening pass. These judgments are **not hand-verified**. On the 25 answers Dakota judged
by hand, the AI agreed exactly on 19, with Cohen's kappa 0.38 over correct, partial and
wrong (`docs/report/human_judged_20261201.md`):
- It was more lenient than Dakota on answers written without sources: 2 of 5 correct
  against 0 of 5.
- It was stricter on cited answers whose passage doesn't state the claim: on three v3
  answers Dakota called correct or partial, it said partial or wrong.

None of the numbers below is used in the main text. The method and limits of the AI
judge are in `docs/report/judging_notes.md`.

### B.1 Answer correctness on the test questions (from §4.3)

Near-miss test (AI judge): 18 of base Gemma's 23 answers were judged correct from the
sources they cite, and 7 of v3's 19 (12 questions to 1, p = 0.003). On the in-domain
questions, judged from their sources, the two *Chevron* answers are supported, base
Gemma's *Casey* answer garbles the exception, and the passage v3 cites on public carry
doesn't say what v3 claims. Base Gemma's other three in-domain answers (u005, u012, u013)
are hedged non-answers.

7. **Passing the checks was not being right, and v3 was right far less often.** Judged
   wrong-claim rates for the answers each setup showed (test questions; partial counts
   as wrong):

   | Setup (test) | Answers judged | Correct / partial / wrong | Wrong-claim rate (95%) | Correct, of 26 answerable (95%) |
   |---|---|---|---|---|
   | Base Gemma, no sources | 34 | 11 / 16 / 7 | 68% (51–81) | 35% (19–54) |
   | Base Gemma, BM25, full system | 23 | 17 / 4 / 2 | 26% (13–46) | 65% (46–81) |
   | Base Gemma, trained retriever, full system | 26 | 25 / 0 / 1 | **4% (1–19)** | **96% (81–99)** |
   | v3 Gemma, trained retriever, full system | 24 | 13 / 7 / 4 | 46% (28–65) | 50% (32–68) |
   | v3 Gemma, BM25, full system | 21 | 8 / 5 / 8 | 62% (41–79) | 31% (17–50) |
   | v4 Gemma, trained retriever, full system | 26 | 25 / 0 / 1 | **4% (1–19)** | **96% (81–99)** |
   | v4 Gemma, BM25, full system | 22 | 17 / 3 / 2 | 23% (10–43) | 65% (46–81) |

   - **Base Gemma against v3.** With the trained retriever, base Gemma answered 25 of
     the 26 answerable questions correctly and v3 answered 13. On 12 questions only base
     was correct and on none only v3 (p < 0.001). This is the opposite of what we
     trained v3 for. Its answers imitate court prose: one or two sentences beginning "We
     have held", a case name with a pin page and year, and a source id. The id is real,
     so the checks pass. But of the 11 answers with a wrong claim, 8 cite a passage that
     doesn't state what the answer says, 2 answer a different question, and 1 says the
     opposite of its source. The pin pages, years and court names are written from
     memory, and several are wrong; the checks don't test them. Base Gemma instead
     restates what each passage says and cites it.
   - **The trained retriever.** With base Gemma it gave 25 correct answers against 17
     for BM25 (8 questions to 0, p = 0.008). So the retriever's advantage, which was
     not significant on answer rates (item 2), is significant on correct answers.
   - **Sources.** Even with BM25, sources took base Gemma from 9 correct answers to 17
     (9 questions to 1, p = 0.021). Without sources, 23 of its 34 answers had a wrong
     claim: 7 cite a case that doesn't exist or get the main rule wrong, and 16 mix
     correct rules with a misdescribed case, a wrong citation, or a wrong state-law
     detail.
   - **What the checks let through.** Every answer here passed the checks or would have
     (the rows without the checks are nearly identical in `results.md`). The wrong
     claims they missed are of three kinds: a real passage cited for something it
     doesn't say, an answer to a different question than the one asked, and details
     added from memory around a real citation.
   - With five comparisons, a threshold of 0.01 is the fair one; the first two pass it
     and the third does not. All of this rests on one AI judge (§3), so read the sizes
     of the gaps, not the last digit.

8. **Grounded targets fixed the fine-tuned model.** v4 answered all 26 answerable test
   questions and declined all 8 unanswerable ones, and 25 of its answers were judged
   correct: 12 questions to 0 against v3 (p < 0.001), and no difference from base Gemma
   (0 to 0). With BM25 it gave 17 correct answers, as base Gemma did, and on the
   near-miss test 18, against 18 for base Gemma and 7 for v3 (p = 0.003 against v3). On
   the 16 in-domain questions it declined 13, base Gemma 10 or 11, and v3 14; its three
   answers were two statements of since-changed law (*Casey*, *Chevron*) and one hedge.
   So the training targets, not fine-tuning as such, decided whether the model stayed
   grounded. v4 does not beat base Gemma, and can't here: it learns from base Gemma's
   own grounded answers, and with the trained retriever the test leaves one question of
   headroom. Two cautions. The test questions had been used before v4 was designed, so
   these are not clean held-out numbers. And the judge was the AI judge that designed
   v4; the support score and the answer counts need no judge and agree.

### B.2 Trained support check (from §4.4)

459 judged answers were written from sources, 347 of them judged correct, over 50
questions. AUC is the chance that a correct answer scores above one that isn't; 0.5 is
guessing.

| Method | Uses the judge's labels | AUC |
|---|---|---|
| Embedding similarity, weakest sentence | no | 0.526 |
| Gaussian mixture on unlabeled answers | no | 0.594 |
| Word overlap, weakest sentence | no | 0.621 |
| Logistic regression on automatic pairs | no | 0.621 |
| One-class SVM on supported pairs | no | 0.674 |
| Neural network (16 hidden units, Adam) | yes | 0.649 |
| Kernel SVM (RBF) | yes | 0.660 |
| Linear SVM | yes | 0.711 |
| **Logistic regression** | yes | **0.731** |

Over five more splits of the questions, logistic regression averages 0.726 (standard
deviation 0.011), the linear SVM 0.721, the kernel SVM 0.645, and the network 0.641.

- **Labels help, modestly.** The best model without labels reaches 0.67 and the best
  with them 0.73. None is a strong classifier.
- **Simple models win.** With 459 examples and 14 features, the two linear models beat
  the kernel SVM and the network, which fit their training folds and generalize worse.
- **Automatic pairs don't transfer.** A model separates a sentence's own passage from
  another passage almost perfectly (AUC 0.99 on held-out pairs), then ranks real answers
  no better than word overlap alone. Real wrong claims are on topic and reuse the
  passage's words; swapped passages are neither.

Used as a check, the logistic regression blocks 41 of the 112 answers with a wrong claim
(37%) and 20 of the 347 correct ones (6%). By setup, full system:

| Setup | Shown | With a wrong claim | Shown after the check | With a wrong claim | Correct blocked |
|---|---|---|---|---|---|
| v3, trained retriever | 24 | 11 (46%) | 16 | 4 (25%) | 1 |
| v3, near miss | 19 | 12 (63%) | 10 | 4 (40%) | 1 |
| v3, BM25 | 21 | 13 (62%) | 15 | 8 (53%) | 1 |
| Base Gemma, trained retriever | 26 | 1 (4%) | 26 | 1 (4%) | 0 |
| v4, trained retriever | 26 | 1 (4%) | 25 | 1 (4%) | 1 |
| Base Gemma, BM25 | 23 | 6 (26%) | 21 | 6 (29%) | 2 |
| v4, BM25 | 22 | 5 (23%) | 21 | 5 (24%) | 1 |
| Base Gemma, near miss | 23 | 5 (22%) | 21 | 5 (24%) | 2 |
| v4, near miss | 22 | 4 (18%) | 20 | 3 (15%) | 1 |

The check catches the failure v3 has, a claim written from memory with a real source
id, and nearly halves its wrong-claim rate for one correct answer lost. It does nothing
for base Gemma or v4. Their few wrong answers restate a passage faithfully and apply it
to a different question: a rule about compelled testimony for a question about an absent
witness, or the standard for reviewing a judge's findings for a question about trial
error. The four question features carry little weight in the fitted model. Telling that
a passage doesn't answer the question takes more than similarity between the two.

The labels are the AI judge's, so the supervised models learn that judge, and the v3
row is only 24 answers.

### B.3 Smaller answer models (from §4.5)

Base E4B is right on 25 of 26 answerable test questions, which left v4 no room to show a
gain. Smaller models start lower. Each student was evaluated untrained and trained on the
test, near-miss and in-domain questions with the full system (first MiniLM retriever),
and all 302 distinct answers were judged blind by the same AI judge and rules
(`docs/report/small_models.md` has the full record).

| Model | Parameters | Correct of 26: untrained → trained | p | Wrong-claim rate, trained | Trained declined, of 8 | Seconds per answer |
|---|---|---|---|---|---|---|
| Gemma 4 E4B (teacher) | ~4B effective | 25 → v4: 25 | – | 4% | 8 | – |
| Gemma 4 E2B | 5.1B loaded | 19 → 19 | 1.000 | 17% | 8 | 8.2 |
| Qwen3 1.7B | 2.0B | 12 → 22 | 0.013 | 15% | 8 | 4.5 |
| Qwen3 0.6B | 0.75B | 0 → 12 | < 0.001 | 48% | 7 | 3.3 |
| SmolLM2-360M | 0.36B | 0 → 5 | 0.062 | 79% | 5 | 2.0 |

p is the exact McNemar test, trained against untrained, on the same 26 questions. Seconds
per answer are on an A40, trained model, test questions, after loading.

1. **Here training matters.** Qwen3 1.7B goes from 12 to 22 correct, and its wrong-claim
   rate falls from 43% to 15%. Untrained, it hedged in 9 of its 21 test answers;
   trained, in none. Against the teacher it is 22 to 25 (p = 0.25), at about half the
   size. Untrained, Qwen3 0.6B refused 33 of 34 test questions and SmolLM2-360M cited no
   passage by id; training made both answer.
2. **The automatic measures overstated the students.** Trained Qwen3 1.7B answers all
   26, declines all 8 and has the teacher's source support (0.88), but judged it makes
   about four times as many wrong claims.
3. **The smallest models learn the format, not the law.** Trained SmolLM2-360M passes
   the source checks on most answers, yet 79% are wrong or partly wrong; mean source
   support is 0.56. Its answers cite real passages and quote them correctly, for claims
   the passage doesn't make, or for a different question. On the in-domain questions,
   which the corpus can't answer, trained Qwen3 0.6B answered 11 (9 wrong) and
   SmolLM2-360M 9 (7 wrong); E4B v4 answered 3.
4. **The checks hold at every size.** Trained SmolLM2-360M and Qwen3 0.6B wrote
   unsupported citations (3% and 2% of their test citations); none reached a shown
   answer.
5. **Harder questions widen the gap.** With the answer's own cases removed (near miss),
   trained Qwen3 1.7B has a wrong claim in 54% of its answers, against 22% for the
   teacher.
6. **E2B gained nothing judged** (19 and 19). It already answered most questions;
   training made it decline more often, not answer better.

The epoch rule chose epoch 1 for three of the four students; for Qwen3 0.6B, epoch 2
declined more unanswerable dev questions (6 of 6 against 3) but scored lower on the rule.
Each student was trained once, with one seed.

**Round 2.** Three changes from the literature (Appendix A) were tried on Qwen3 1.7B and
0.6B, each added to the last: LoRA on every linear layer (A), on-topic distractors in
training (B), and DPO on the student's own replies that the checks reject (C).

| Correct of 26 (wrong-claim rate) | Round 1 | A | B | C |
|---|---|---|---|---|
| Qwen3 1.7B | **22 (15%)** | 20 (20%) | 18 (25%) | 17 (26%) |
| Qwen3 0.6B | 12 (48%) | **16 (30%)** | 12 (52%) | 11 (59%) |

None of the differences is significant (exact McNemar; smallest p 0.13), and round 1's
Qwen3 1.7B remains the best small model. All-layer LoRA helped only the smaller model.
On-topic distractors helped where they were aimed, the near-miss questions (Qwen3 1.7B:
14 correct against 11, wrong claims 39% against 54%), but cost plain test accuracy. DPO
changed nothing measurable: most of its pairs were a student refusing where the teacher
answered, so it mostly pushed toward answering. Full record:
`docs/report/small_models.md`, "Round 2".

**A larger student.** Qwen3 4B, trained by round 1's recipe, got 20 of 26 test questions
right (16 untrained) with a 20% wrong-claim rate: no better than Qwen3 1.7B (22, 15%;
p = 0.63). It was the most cautious student, declining 12 of the 16 in-domain questions,
and its usual error was adding a rule that doesn't apply.

### B.4 The 2026 corpus (from §4.6)

On the 162 answers Dakota graded, the AI screening pass agreed on 138 (85%). By its
labels, 23% of base Gemma's answers and 21% of v4's had a wrong or unsupported claim,
against 37% and 33% by Dakota's grading. Of the 24 disagreements, 21 were AI "correct"
and Dakota "partial", so the hand grading is stricter.

A later test of a tighter answering prompt on held-out questions is in Appendix C. It
cut answers with a wrong claim by about a third, but the change is not significant and
is AI-screened only.

## Appendix C. Prompt iteration (AI-screened, not hand-verified)

After the 2026-corpus runs (§4.6), we tried to cut partial and wrong answers by changing
only the answering prompt. Every grade in this appendix is an AI first pass (Claude) under
`docs/judging.md`, **not hand-verified**, and none of these numbers is used in the main text.
The blind sheet for a human check of the v4 held-out answers is
`artifacts/judging/heldout-v4-hand-20261204.csv`.

### C.1 Method

- **Split before looking.** The questions were split once (`data/eval/split_iter_20261201.json`,
  seed 20261201, stratified by answerability). *Dev* (55): the 23 original dev questions plus
  a random half of the 64 extra questions. *Held-out* (66): the 34 original test questions
  plus the other half. The 16 in-domain questions served as a refusal check. All analysis and
  tuning used dev only.
- **Causes of partial and wrong answers** (from the Dec 1 grades): a true passage applied to
  the wrong question (13 of 36), a non-holding stated as law (7), never answering the question
  (10), claims beyond the passage (3), outdated law (3).
- **Fixes tried, cheapest first.** "focused" tells the model to answer the exact question
  first, use only passages that answer it, never state arguments, dissents, quoted remarks or
  background as law, and refuse when no passage answers. "focused2" is the same without the
  forced yes/no opening, which on dev produced openings that contradicted the cited passage.
  Both are `generation.prompt` settings; the default prompt is unchanged.
- **Dev winner chosen before held-out.** focused2 was written down as the winner
  (`docs/review/20261203/dev_winner.md`) before any held-out answer was graded. Held-out was
  then run once for the default prompt and focused2, for base Gemma and v4. Same retriever
  (BGE), corpus, checks and settings in every arm.

### C.2 Dev (55 questions; 42 answerable)

| Arm | Correct (of 42) | Partial or wrong | In-domain partial or wrong | In-domain declined (of 16) |
|---|---|---|---|---|
| base, default  | 25 | 9 | 3 | 8 |
| base, focused  | 29 | 5 | 5 | 7 |
| base, focused2 | 26 | 6 | 2 | 8 |
| v4, default    | 25 | 9 | 3 | 8 |
| v4, focused    | 28 | 5 | 6 | 6 |
| v4, focused2   | 26 | 6 | 1 | 9 |

The default-prompt in-domain numbers are from the Dec 1 run. "focused" answered more dev
questions correctly but was worse on the in-domain refusal check; focused2 was the only
variant no worse on refusals, so it was picked.

### C.3 Held-out (66 questions; 51 answerable)

| Arm | Correct (of 51) | Partial | Wrong | Declined (answerable) | Declined (of 15 unanswerable) | Wrong claims (all 66) | Handled correctly (of 66) |
|---|---|---|---|---|---|---|---|
| v4, default    | 38 | 5 | 3 | 5 | 11 | 9  | 52 |
| v4, focused2   | 37 | 4 | 2 | 8 | 12 | 6  | 52 |
| base, default  | 34 | 7 | 2 | 8 | 10 | 10 | 48 |
| base, focused2 | 38 | 4 | 2 | 7 | 12 | 6  | 53 |

"Handled correctly" counts an answerable question answered correctly, or an unanswerable one
declined or answered correctly from a newer passage. Paired exact McNemar on handled
correctly, per question: v4 default → focused2, 6 better and 6 worse, **p = 1.00**; base
default → focused2, 8 better and 3 worse, **p = 0.23**.

**This is not a significant improvement.** focused2 cut answers with a wrong claim by a third
for both models (v4 9 → 6, base 10 → 6) and declined a little more often on unanswerable
questions. For v4 the fewer errors came with more declines on answerable questions, so the
number handled correctly did not move; for base Gemma, correct answers rose from 34 to 38.

### C.3a Hand check of v4's held-out answers (Dec 6)

Dakota graded all 96 v4 held-out rows by hand (judge DH5, every verdict Dakota's own, AI hint
visible; 50 old-prompt rows identical to answers already graded in §4.6 kept those verdicts).

| v4 arm | Shown | Correct | Partial | Wrong | Flawed |
|---|---|---|---|---|---|
| default prompt | 50 | 35 | 11 | 4 | 15 (30%) |
| focused2       | 46 | 33 | 11 | 2 | 13 (28%) |

On the 43 questions both arms answered, focused2 fixed 2 and introduced 3 new flawed
answers (exact McNemar p = 1.0). **By hand, the prompt change made no measurable
difference;** the AI screen's one-third cut in wrong claims does not hold up. Dakota's
verdicts matched the AI's on 81 of 96 rows. Base Gemma's held-out answers were not
hand-graded. Sheet: `artifacts/judging/human/DH5/heldout-v4-hand-20261204.csv`.

### C.4 What is left

Partial or wrong answers by cause (A off-question passage, B non-holding stated as law,
C doesn't answer, D beyond the passage, E outdated):

| Arm | A | B | C | D | E |
|---|---|---|---|---|---|
| v4, default    | 2 | 1 | 2 | 2 | 2 |
| v4, focused2   | 2 | 1 | 2 | 0 | 1 |
| base, default  | 4 | 2 | 3 | 0 | 1 |
| base, focused2 | 2 | 1 | 2 | 0 | 1 |

They are mostly the same few questions in every arm: an off-topic passage added to a right
answer (the Lewis tort standard for outrageous police conduct; Flowers Foods for intrastate
commerce), the rejected pre-Batson rule stated as law, Berk v. Choy never saying whether
state law applies, and Belton without Gant. Details: `docs/review/20261204/heldout_results.md`.

### C.5 Stronger fixes after the prompt (Dec 5)

Same rules as above: every grade is an AI first pass, **not hand-verified**, each winner was
written down on dev before its held-out run, and the held-out set is the same 66 questions.
"Handled" = answerable and correct, or unanswerable and declined.

- **Retrieval changes (Phase A, focused2 prompt).** Four arms on dev: a reranker gate that drops
  passages scoring below 0.10, a second generator pass that checks the draft, both, and
  *rerank* (retrieve 20, rerank with BGE reranker v2-m3, keep 10). Rerank won on dev (v4 46 of
  55, base 45). On held-out it handled v4 50 and base 51 of 66, against 52 and 53 for focused2
  alone (McNemar p ≈ 0.8). Most of its extra partial answers lean on a near-topic,
  off-question passage the reranker promoted. `docs/review/20261204/dev_winner_A.md`,
  `heldout_results_A.md`.
- **v5 and v6 (Phase B).** Both are v4's recipe (distilled answers kept only when their sources
  support them) with the focused2 prompt. v5's teacher is base Gemma (805 kept examples);
  v6's is Qwen2.5-32B-Instruct, 4-bit, which refused 1,580 of 2,374 prompts and left 271
  examples. All three tie at 39 of 55 handled on dev; v6 was picked for the fewest partial or
  wrong answers (2). On held-out v6 handled 46 of 66, against 52 (v4, focused2) and 53 (base,
  focused2); p = 0.18 and 0.09. It declined 12 answerable questions and still had 8 partial or
  wrong: it learned to refuse more, not to answer better. v5's held-out run was not graded.
  `docs/review/20261204/dev_winner_B.md`.

**Reading.** Nothing tried after the focused2 prompt beat the prompt alone. v4 is
self-distillation (its targets are base Gemma's own checked answers), so it can at best copy
base Gemma, and the stronger teacher refused too often to leave enough training data.

### C.6 A much larger generator: Llama 3.3 70B (Dec 7)

Same 66 held-out questions, 2026 corpus, BGE retriever and checks; only the generator swapped
for Llama 3.3 70B Instruct (FP8, vLLM on one H200, no fine-tuning). **AI-screened, not
hand-verified.** Handled of 66: 70B with focused2 57 (43 correct, 7 partial or wrong, 2
answerable declined), 70B with the default prompt 49, against 53 (base Gemma, focused2) and 52
(v4, focused2). 70B focused2 vs base focused2: 7 vs 3 questions, McNemar p = 0.34; vs v4,
p = 0.23. Within 70B, focused2 vs default: 9 vs 1, p = 0.02. The gain comes from declining
fewer answerable questions; wrong or partial claims did not drop (7 against 6). Both 70B arms
stated *Chevron* deference on q037. Speed: about 2.5 s and 109 tokens per answer, about 2,900
tokens/min single stream, against about 1,900 for 4-bit Gemma on the M5 Mac. Cost $3.44.
Details: `docs/review/20261204/heldout_results_70b.md`.
