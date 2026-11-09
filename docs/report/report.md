# Grounded Legal Question Answering: Trained Retrieval, Trained Refusal, and Source Checks

Dakota Hernandez and Joshua Joseph · CSI 5328 · Final Project Report (draft)

> **Draft status.** Sections marked **[TODO]** wait on the test questions and
> hand-judging. Every number here comes from `docs/report/results.md`, which
> `scripts/report_tables.py` builds from the run records; regenerate it, don't retype.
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
2. Deterministic checks that block invented citations, case names, and quotes, tested
   against 3,000 sets of real passages.
3. A study of training Gemma 4 E4B [6] for grounded answers following RAFT [5], including
   two failure modes we found and fixed in the training data.
4. A comparison on our own question set showing that retrieval, not answer-model
   training, removed unsupported citations: none with sources, versus a model alone that
   answered every unanswerable question and cited cases not found anywhere in the data.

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

Training examples went through three versions, each fixing a failure the previous one
showed (details in §4.2 and `docs/training-log.md`):

| Version | Change | Examples |
|---|---|---|
| v1 | Targets keep only the sentences that pass the source checks | 2,626 |
| v2 | Also drop targets with under 25 words outside citations | 2,010 |
| v3 | Replace the opinion context with a plain question written by base Gemma | 2,010 |

### 2.4 Source checks

Every answer must cite at least one retrieved passage by id, and every passage id,
reporter citation (e.g. `384 U.S. 436`), case name, and quotation in it must appear in the
retrieved text. The whole opinion doesn't count, because the model never saw it. Quotes
may be cut with ellipses or edited with brackets; each piece must still appear, in one
passage. Answers that fail are never shown. The checks run on every answer, so failures
can be counted even when they aren't allowed to block.

On 3,000 sets of 10 real passages, the checks caught every invented case, citation,
altered quote, and uncited answer (3,000/3,000 each), and caught citations and quotes
from unretrieved cases in 2,986/2,987 and 2,981/2,983 trials, where the misses were real
text present in a retrieved passage. They accepted all true quotes (6,000/6,000), and
rejected 7–9 of 3,000 genuine passages, mostly numbered lists like `[1] … [2]` that look
like citations.

## 3. Experimental setup

- **Questions.** 57 plain-language legal questions, 43 answerable (each labeled with the
  cases that answer it) and 14 unanswerable (state or foreign law, or non-legal). They were
  drafted with AI help from the cases in our data and reviewed and approved by us. Split
  once into dev (23) and test (34); the Gemma version is chosen on dev only.
- **Baselines.** Gemma with no retrieval (the model alone, as in *Mata*); standard RAG
  (retrieval, no checks); and BM25 keyword search in place of the trained retriever.
- **Metrics.** Recall@k for retrieval; for answers: share of answerable questions
  answered, share of unanswerable questions declined, rate of citations not found in the
  sources (before and after the checks), whether a relevant case was retrieved, and the
  wrong-claim rate judged by hand from a blind, shuffled sheet (rules in
  `docs/judging.md`).

## 4. Results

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
final retriever finds the cited passage in the top 10 for 45% of held-out queries, 25%
more often than the first version and 72% more often than BM25. Fusing with BM25 made
every model worse: BM25 is so much weaker here that it pulls good passages down the list.

The answer experiments in §4.3 used the first MiniLM retriever; they were run before the
upgrade and not repeated, since the test questions had already been used.

### 4.2 What training the answer model taught us

Training Gemma exposed two problems that were in the data, not the model:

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

### 4.3 Answers

Test questions: 34 (26 answerable, 8 unanswerable). The answer model was chosen on the 23
dev questions by a rule fixed beforehand: v3 answered 94% of answerable dev questions,
v1 and v2 47%, and all three declined every unanswerable one. Full table in
`docs/report/results.md`.

| Setup (test) | Answered / refused / blocked | Answered, answerable | Declined, unanswerable | Relevant case retrieved |
|---|---|---|---|---|
| Base Gemma, no sources | 34 / 0 / 0 | 100% | 0% | – |
| Base Gemma, BM25, standard RAG | 24 / 10 / 0 | 92% | 100% | 77% |
| Base Gemma, BM25, full system | 23 / 10 / 1 | 88% | 100% | 77% |
| Base Gemma, trained retriever, full system | 26 / 8 / 0 | **100%** | **100%** | **100%** |
| v3 Gemma, trained retriever, full system | 24 / 10 / 0 | 92% | 100% | 100% |
| v3 Gemma, BM25, full system | 21 / 11 / 2 | 77% | 88% | 77% |

What the automatic measures show:

1. **Sources removed unsupported citations.** With retrieved passages, no setup cited
   anything outside them: 0 of about 830 citations, even in standard RAG with no checks.
   Without sources, Gemma answered every question, including all 8 unanswerable ones, and
   37% of its reporter citations (14 of 38) aren't in LePaRD's citation list either, so
   they are likely invented.
2. **The trained retriever mattered most.** It found a relevant case for every answerable
   test question (BM25: 77%), and with it, base Gemma answered all 26 answerable questions
   and declined all 8 unanswerable ones.
3. **The checks had little to block.** They blocked 3 answers, all for citing no source,
   not for inventing one. Our expected result was that checks would eliminate fake
   citations; with sources, Gemma didn't produce any for them to catch (see 5).
4. **Training the answer model didn't beat base Gemma** on these measures: v3 answered 24
   of 26 versus 26 of 26. Training did teach refusal without hurting it, but base Gemma
   already refused well. v3 with BM25 answered one unanswerable question (Ohio malpractice
   limits) from an unrelated federal passage, an answer the checks can't catch.
5. **When retrieval fails, both models refuse.** In a hard test, each test question got an
   unrelated question's search results (sharing no case with its own results or its
   answer key), so the answer couldn't be in the sources. Base Gemma and v3, with and
   without the checks, refused all 34 questions: 136 of 136 refusals, no citations, nothing
   for the checks to block. So the checks were never needed in our experiments, not even
   when retrieval failed. Their value is as a guarantee rather than a measured
   improvement: in the stress test of §2.4, they caught every invented source.
6. **[TODO]** Wrong-claim rates from hand-judging decide whether v3's shorter answers are
   more accurate than base Gemma's.

**Caveat on "relevant case retrieved."** The answer key was drafted from the cases both
retrievers found, then approved by us, so it favors cases a retriever can find, and the
trained retriever's 100% is likely optimistic. The retrieval benchmark in §4.1, built from
judges' own citations, is the unbiased comparison.

## 5. Discussion and limitations

- **Passing the checks is not being right.** The checks confirm a source was retrieved,
  not that it supports the claim. In one sample, a trained model stated the probable-cause
  rule for car searches and cited *United States v. Brignoni-Ponce*, a border-patrol stop
  case. This is what the hand-judged wrong-claim rate is for.
- **Without sources, "unsupported" doesn't mean "fake."** The model alone cites real
  cases like *New York Times v. Sullivan* (`376 U.S. 254`) that no check can confirm, so
  we also look each citation up in LePaRD's citation list; one missing from it is likely,
  not certainly, invented.
- **Coverage.** 10,000 passages, mostly Supreme Court. Questions on state law or niche
  federal topics are unanswerable by design, and the system should refuse them.
- **Synthetic training questions.** v3's questions are written by a model; only the
  answers are court text.
- **Scale.** One epoch, one seed, and a question set of about 50, so differences of a
  few questions are within noise. **[TODO: confidence intervals once results exist]**

## 6. Conclusion **[TODO]**

## References

1. R. Mahari, D. Stammbach, E. Ash, A. Pentland. LePaRD: A Large-Scale Dataset of
   Judicial Citations to Precedent. ACL 2024.
2. A. B. Hou et al. CLERC: A Large Long-Context Dataset for Retrieval and Reasoning.
   Findings of NAACL 2025.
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
12. S. Xiao et al. C-Pack: Packaged Resources to Advance General Chinese Embedding (the BGE
    models). 2023.

References 7–12 are new since the proposal; check each against the original before
submitting.
