# Study guide: Grounded Legal QA (talk on Dec 7, 2026)

Everything for today in one place: the full script, plain-language definitions, exactly how we trained the two models, and the background worth knowing. Every correctness number in the talk is **hand-graded by Dakota**. The one exception is slide 10 (Llama 3.3 70B), which is labeled on the slide as AI-screened.

**Format:** 13 slides, 15-minute slot, about 13:50 spoken. Dakota does slides 1–8 (about 8:05), Josh does slides 9–13 (about 5:45). Plain text is what you say; *(italics in parentheses)* are cues. The same words are in the speaker notes of the deck.

**Contents**
1. The full script
2. Definitions, in plain language
3. How we trained the retriever
4. How we trained the answer model (v4)
5. How an answer is made at run time
6. How the answers were graded
7. Numbers cheat sheet
8. Likely questions and short answers

---

## 1. The full script

## DAKOTA

### Slide 1 · Title · 0:45 (running 0:45)

Hi everyone. I'm Dakota, and this is Josh. Our project is grounded legal question answering.

Here's the short version. Our goal was a legal assistant you don't have to pay for: open source, running on an ordinary laptop, with nothing leaving the machine. It answers legal questions from real court opinions and tries very hard not to make anything up. It has three parts: a retriever trained to find the passage a judge would cite, a Gemma 4 model that answers only from those passages or refuses, and plain code that rejects any answer whose citations or quotes weren't in what was retrieved.

A small free model won't be as accurate as the biggest commercial ones, so we built checks around it. We'll cover what worked, what didn't, and where the checks fall short.

*(Click.)*

### Slide 2 · The problem: invented citations · 1:10 (running 1:55)

So why does this matter? Language models write legal citations that look real and aren't.

*(Point to the left card.)* In 2023, in Mata v. Avianca, lawyers were sanctioned for filing a brief full of cases ChatGPT made up.

*(Middle card.)* And this isn't just ChatGPT. A Stanford study found that commercial legal research tools, the ones built on retrieval, still hallucinated on 17 to 33 percent of queries.

*(Right card.)* We reproduced it ourselves. With no sources, base Gemma 4 wrote 38 reporter citations, and at least 7 pointed to the wrong page or to no case at all. We looked each of those up by hand.

*(Point to the bottom line.)* So our goal: a free, open-source assistant that runs on a laptop. No subscription, no per-question fees, and client questions never leave the machine. A small model makes mistakes, so we never take its word for it. It answers only from passages we retrieved, and code checks every citation, case name and quote before anyone sees the answer.

*(Click.)*

### Slide 3 · The system: find, answer, check · 0:50 (running 2:45)

Here's the system, left to right.

Step one: find. A retriever pulls the ten passages closest to the question, out of about thirty-five thousand from real opinions, now including Supreme Court opinions through 2026.

Step two: answer. Gemma 4 writes an answer using only those passages, citing each one by its id, or it refuses.

Step three: check. Plain code makes sure every citation, case name and quote appears in the retrieved text, and blocks any answer that rests on a case we know was overruled. If an answer fails, the user never sees it.

*(Point to the green box.)* Three things here are new: a retriever trained on judges' own citations, an answer model trained on its own checked answers, and checks that also block answers resting on an overruled case.

*(Click.)*

### Slide 4 · How we trained the two models · 0:45 (running 3:30)

Training wasn't just feeding data to a model. Each model learned from examples picked to teach one skill.

*(Point to the top row.)* The retriever learns from LePaRD: two million places where a judge quoted an earlier passage. We show it the judge's text and the passage they quoted, plus a close-but-wrong passage, so it learns to tell them apart. That took 24 minutes on one rented GPU, and Recall at 10 went to 0.45, against 0.26 for keyword search.

*(Point to the bottom row.)* For the answer model, base Gemma answered 2,375 training questions with retrieved passages. Our checks kept only the answers that passed, 892, plus 223 refusals. Then LoRA fine-tuning trained a small 35 megabyte add-on on those 1,115 examples, in 6 minutes.

*(Click.)*

### Slide 5 · Data and test questions · 1:20 (running 4:50)

The data. *(Point to the left column.)*

Our database has 35,338 passages. Ten thousand are the most-cited passages in LePaRD, from about five thousand cases, mostly Supreme Court, and they end in 2016. That cutoff turned out to be a real problem, as you'll see, so we added 25,338 passages from 529 Supreme Court opinions, from November 2018 through November 2026.

The two million places where a later judge quoted a LePaRD passage are the retriever's training pairs.

To test the answers, we wrote 57 plain-language questions, split once into dev and test, and we only picked models using dev. Then we drafted 64 more, each from a randomly chosen passage, so the answer key doesn't depend on what our retriever finds.

*(Point to the chart on the right.)* Our original unanswerable questions turned out to be easy to decline, so we added harder tests. With unrelated sources, both models refused all 34 questions. But in the near miss, where the answering cases are removed and the sources stay on topic, base Gemma still answered 23 of 26. And there are 16 questions about law decided after 2016. They're part of the graded set Josh will show you.

*(Click.)*

### Slide 6 · Retrieval results · 0:45 (running 5:35)

This is the clearest result of the project.

The measure is Recall at 10: how often the passage the judge actually cited shows up in our top ten.

*(Walk down the bars.)* Untrained MiniLM is actually worse than keyword search. BM25 gets 0.26. Training MiniLM on LePaRD gets 0.36. And our final retriever, BGE base trained with hard negatives, reaches 0.45. That's 72 percent better than keyword search, on five thousand held-out queries.

*(Click.)*

### Slide 7 · Building the retriever: the bulk of the work · 1:05 (running 6:40)

This retriever was most of our work, and it's our most promising result, so here's how we got there.

*(Point to the steps on the right.)* We trained on real data: two million places where a judge quoted an earlier passage. We split them by the citing case, so the test opinions were never seen in training. For each pair we also added a close-but-wrong passage, a hard negative, so the model has to learn the difference. Then we fine-tuned BGE base, a 110 million parameter model, on 200,000 pairs. That took 24 minutes on one rented GPU.

*(Walk down the bars.)* Every step was chosen on the dev set. Training lifted MiniLM from 0.19 to 0.38. Hard negatives gave the biggest single jump, to 0.45. BGE added a little more. And mixing in keyword search made it worse, so we left it out.

*(Point to the bottom strip.)* Then we scored the final model once on five thousand unseen test queries: 0.451, 72 percent better than keyword search. Over all 3.9 million passages, every method drops about eightfold, but ours stays well ahead at every size.

*(Click.)*

### Slide 8 · The source checks · 1:25 (running 8:05)

Now the checks. These are plain code. No model involved.

*(Point to the list.)* An answer is only shown if it cites at least one retrieved passage, and every reporter citation, every case name and every quotation in it can be found in the retrieved text. Not somewhere in the full opinion. In the text the model actually saw. The fifth rule is new: nothing it cites can come from a case on our list of 293 overruled decisions.

*(Point to the table.)* We stress-tested the checks on three thousand sets of real passages, planting fakes. They caught every invented citation, every invented case name and every altered quote, and nearly every real case that wasn't retrieved. They wrongly rejected only 8 of three thousand genuine passages.

And in our real answer tests, once Gemma had sources, it cited nothing outside them. So the checks work as a guarantee, more than as a measured improvement.

*(Point to the yellow box.)* But real doesn't mean still good law. On our first 2016 database, asked whether courts must defer to a federal agency, both models answered with Chevron, cited a real retrieved passage, and passed every check. Loper Bright overruled Chevron in 2024. So we added 529 newer Supreme Court opinions and that fifth check, and now the Chevron answer is blocked.

Josh is going to show you what happened when we graded the answers.

*(Hand off to Josh. Click.)*

---

## JOSH

### Slide 9 · Graded answers: were they right? · 2:00 (running 10:05)

Thanks, Dakota.

Passing the checks tells you the sources are real. It doesn't tell you the answer is right. So we graded the answers by hand.

We ran base Gemma and our fine-tuned version four on the 2026 database, over the 34 test questions, the 64 new ones and the 16 newer-law questions. Each model showed 81 answers, and Dakota graded every one against the passages it cites. The rule is strict: an answer is correct only if every claim in it is supported by a source it cites.

*(Point to the chart.)* Base Gemma had 51 fully correct, 25 partly supported and 5 wrong. Version four had 54, 21 and 6.

*(Point to the top right card.)* So 37 percent of base Gemma's answers and 33 percent of version four's had a claim the sources didn't fully back. That gap is small enough to be noise at 81 answers each, so we're not claiming version four is better.

*(Point to the second card.)* Only 5 and 6 answers out of 81 were outright wrong. Every other miss was partly supported, not invented.

A typical partial answer cites the right case, but never states the holding, or says a bit more than the source does.

*(Point to the bottom chart.)* Could we fix the partial answers? Version four learned from base Gemma's own checked answers, so it mostly copies base Gemma. We also tried a tighter answering prompt. Dakota graded version four's held-out answers both ways: 15 of 50 had a flawed claim with the old prompt, and 13 of 46 with the new one. That's no real difference.

*(Click.)*

### Slide 10 · Would a bigger model fix it? · 0:45 (running 10:50)

One question we expected: would a much bigger model fix this? So we swapped Gemma for Llama 3.3 70B, about eighteen times the size, on the same 66 held-out questions. *(Point to the red label.)* These were screened by an AI grader, not graded by hand.

*(Point to the chart.)* With the tighter prompt, it handled 57 of 66, against 53 for Gemma. That's not significant. *(Point to the cards.)* It mostly declined fewer questions, and it made just as many wrong claims, 7 against 6. And it still stated Chevron.

*(Point to the bottom strip.)* With the default prompt, the big model did worse than Gemma, 49. So the prompt mattered more than size.

*(Click.)*

### Slide 11 · Cheap to train, free to run on a laptop · 0:45 (running 11:35)

This is the payoff of going local. Everything here is cheap.

*(Point down the table.)* The retriever trained in 24 minutes. Each Gemma version in under 40. LoRA trains just 9.1 million parameters, a 35 megabyte adapter, and every GPU session cost one to three dollars.

*(Point to the chart on the right.)* At run time, searching ten thousand passages takes 31 milliseconds on a laptop. On our own Mac, an M5 with 16 gigabytes, a 4-bit Gemma writes about 1,900 tokens a minute. Writing the answer is the slow part, about 4 seconds. And all the checks together take under a tenth of a second. Verifying an answer adds about 2 percent to the time. After a few dollars of training, every answer is free.

*(Click.)*

### Slide 12 · Limitations · 0:50 (running 12:25)

We want to be direct about what these results can't support.

*(Gesture across the cards.)* The test sets are small: 34 original and 64 new questions, with one training seed. The original answer key was drafted from cases our retrievers found, which is why we added the 64 questions from random passages. Overruled law is caught only if the case is on our list, and the list works case by case.

*(Point to the bottom strip.)* The grading is one grader, 81 answers per model. That's enough to show most misses are partial rather than invented, but not to separate base Gemma from version four.

*(Click.)*

### Slide 13 · Conclusions · 1:25 (running 13:50)

Four takeaways.

*(Point to 1.)* One, the goal: it runs free on a laptop. Open-source parts, Gemma 4 is released under Apache 2.0, a few dollars of GPU time to train, and then about 1,900 tokens a minute on a 16 gigabyte Mac. No subscription, no per-question fees, and nothing leaves the machine. Commercial tools cost money and still hallucinate, so a free tool with checks is a fair trade.

*(Point to 2.)* Two: passing the checks isn't the same as being right. The checks prove a source is real and retrieved, not that it's still good law. Chevron passed every check on the 2016 database. Newer opinions and a list of overruled cases now block it.

*(Point to 3.)* Three: retrieval was the clearest win. Training on judges' own citations raised Recall at 10 from 0.26 to 0.45.

*(Point to 4.)* Four: on the 2026 database, about two in three shown answers were fully supported, 51 and 54 out of 81, and only 5 and 6 were outright wrong. Most of the rest were partly supported, and a tighter prompt didn't fix that.

Thank you. We're happy to take questions.

---

## 2. Definitions, in plain language

**Language model (LLM).** A program that writes text by predicting the next word (token) again and again. Ours is Gemma 4 E4B, an open model from Google that is small enough to run on a laptop.

**Open source / open weights / Apache 2.0.** An open model's trained weights are published so anyone can download and run it. Gemma 4 is released under the Apache 2.0 license, which lets anyone use, change and share it, commercially too, for free. Our retriever (BGE) and the program that runs Gemma on the Mac (llama.cpp) are free and open too.

**Local model.** A model that runs on your own computer instead of a company's servers. That means no subscription or per-question fee, it works offline, and the questions never leave the machine. This was the goal of the project: a free, local alternative to paying for commercial legal software.

**Token.** The unit a model reads and writes: a word or a piece of a word. About 100 tokens is roughly 75 English words.

**Hallucination.** When a model states something false as fact. In law, the classic case is an invented citation, like the fake cases in *Mata v. Avianca* (2023).

**Retrieval / retriever.** Searching a database for the passages most relevant to a question. Our retriever turns the question and every passage into a list of numbers (an *embedding*), then returns the 10 passages whose numbers are closest to the question's.

**Embedding / bi-encoder.** An embedding is a list of numbers that represents the meaning of a text, so similar texts get similar numbers. A bi-encoder embeds the question and each passage separately, which makes search fast: passages are embedded once, ahead of time.

**RAG (retrieval-augmented generation).** Find sources first, then have the model answer from them. Plain RAG doesn't check that the answer actually uses the sources correctly; our source checks add that.

**RAFT (retrieval-augmented fine-tuning).** A recipe for training a model to answer from documents it is shown, mixed in with irrelevant "distractor" documents, and to refuse when only distractors are shown. We followed it: 80% of training examples include the real sources, 20% only distractors with a refusal as the answer.

**Fine-tuning.** Continuing to train an existing model on new examples so it learns a specific behavior, here: answer only from the given passages, cite them by id, or refuse.

**LoRA (Low-Rank Adaptation).** A cheap way to fine-tune. Instead of changing all of the model's weights, LoRA freezes them and trains a small add-on (two thin matrices per layer) whose product is added to the original weights. Ours trains 9.1 million parameters, saved as a 35 MB *adapter*, while the 16 GB model stays unchanged. *Rank 16* is how thin those matrices are; *alpha 32* scales how strongly the add-on counts.

**Adapter.** The small file a LoRA run produces. Loading base Gemma plus the v4 adapter gives you v4.

**Distillation / self-distillation.** Distillation trains a model on another model's answers. *Self*-distillation trains a model on its own answers. v4 is self-distillation: base Gemma answered the training questions, we kept only the well-grounded answers, and trained Gemma on those. That's why v4 ties base Gemma: it mostly learns to copy base Gemma's good behavior.

**Hard negatives.** When training a retriever, a "negative" is a wrong passage it should rank low. A *hard* negative is a close-but-wrong passage, on the same topic but not the one the judge cited. Training against them taught the retriever finer distinctions and gave most of our retrieval gain.

**Contrastive loss (multiple-negatives ranking loss).** The training signal for the retriever: for each question, push its true passage closer and every other passage in the batch (plus the hard negative) further away.

**LePaRD.** A public dataset of places where U.S. judges quoted earlier opinions (about 2 million citing contexts). Each pair of "text before the quote" and "the quoted passage" is a training example for the retriever.

**CLERC.** A public dataset of full court opinions, used to build the answer model's training prompts.

**BM25.** Classic keyword search: it scores a passage by how many of the question's words it contains, weighted so rare words count more. Our baseline.

**MiniLM, BGE.** Two families of small open embedding models. MiniLM (22 million parameters) was our first retriever; BGE base (about 110 million) is the final one.

**Recall@10.** The share of test questions where the passage the judge actually cited is in our top 10 results. 0.45 means 45%. It's a strict measure: another passage stating the same rule doesn't count.

**Reciprocal rank fusion.** A way to merge two ranked lists (for example BM25 and our retriever). It made our trained retrievers worse, because BM25 is so much weaker here.

**Source checks.** Plain code, no model. An answer is shown only if it cites at least one retrieved passage and every reporter citation, case name and quotation in it appears in the retrieved text, and none of its cited passages comes from an overruled case on our list.

**Reporter citation.** The standard way to cite a case, like 384 U.S. 436 (volume 384 of United States Reports, page 436). A short form adds the page cited, like 384 U.S. at 444.

**Overruled.** When a court later declares an earlier decision is no longer law. *Chevron* (1984) was overruled by *Loper Bright* (2024).

**Quantization (4-bit, FP8).** Storing a model's numbers with fewer bits to save memory and speed it up, at a small cost in accuracy. The Gemma we run on the Mac is 4-bit; the 70B model on slide 10 ran in FP8 (8-bit).

**GGUF, llama.cpp.** GGUF is a file format for quantized models; llama.cpp is the program that runs them on a laptop, using the Mac's GPU (Metal).

**vLLM.** A fast server program for running large models on data-center GPUs. We used it for the 70B model.

**GPU (A40, A100, H200, RTX PRO 6000).** Graphics cards used for training and running models. We rented them by the hour from RunPod.

**Dev / test / held-out.** We split questions once. *Dev* questions are used to choose between models and prompts; *test* (or *held-out*) questions are only used to report the final result, so the result isn't tuned to them.

**p-value / McNemar test.** A p-value is the chance of seeing a difference at least this big if there were really no difference. Below 0.05 is the usual bar for "significant". McNemar's test compares two systems on the same questions by counting only the questions where exactly one of them succeeded.

**95% (Wilson) interval.** A range that likely contains the true rate. With few questions it is wide: even 26 of 26 answered only tells you the true rate is between 87% and 100%.

**Partly supported / partial.** Our grading label for an answer that cites the right sources but says something they don't fully back, or doesn't fully answer the question.

---

## 3. How we trained the retriever

*The training diagram is slide 4 (source: `deck/source/diagrams/training.mmd`, a Mermaid file). In one line: neither model just "reads data". The retriever learns to pick the passage a judge really cited over close-but-wrong ones; Gemma learns to copy only its own answers that passed the checks.*

1. **Data.** From LePaRD, each training pair is (the text a judge wrote just before quoting, the passage they quoted). About 2.08 million such pairs exist. Pairs were split 90/5/5 by *citing case*, so dev and test questions come from opinions the model never saw.
2. **First version.** MiniLM, 500,000 pairs, batch 128, one epoch, on a rented A40 (about 65 minutes). Recall@10: 0.361.
3. **Hard negatives.** For each pair we added a close-but-wrong passage, picked at random from ranks 5–29 of the first retriever, never from the cited passage's own case (so it's unlikely to be a right answer that just wasn't cited). This added +0.072 Recall@10 on dev.
4. **Bigger base model.** BGE base (`BAAI/bge-base-en-v1.5`), 200,000 pairs, inputs up to 256 tokens, one epoch, **24 minutes on a rented A100**. It added +0.016 more, about the size of the noise.
5. **Dev progression (Recall@10, slide 7):** BM25 0.270 · MiniLM untrained 0.189 · MiniLM trained 0.377 · + hard negatives 0.449 · BGE base + hard negatives 0.465 · BGE fused with BM25 0.380.
6. **Choosing.** The rule, fixed in advance: keep the candidate with the best dev Recall@10, then score only that one on the 5,000 test queries. Final: **0.451** (95% interval 0.437–0.464), against 0.262 for BM25, 72% better.
7. **At full scale.** Searching all 3.9 million LePaRD passages instead of 10,000, Recall@10 drops about eightfold for every method (ours 0.054, BM25 0.033), but ours stays ahead at every size.

## 4. How we trained the answer model (v4)

**Base model.** Gemma 4 E4B-it, an open instruction-tuned model.

**Method.** LoRA on the attention layers of the text model: rank 16, alpha 32, dropout 0.05, one epoch, learning rate 0.0002 with a 5% warm-up, batch 1 with 8-step gradient accumulation (so 8 examples per update), prompts up to 2,560 tokens with 5 passages of up to 800 characters each. Settings from `config/default.yaml`.

**The RAFT mix.** 80% of examples show the real excerpts among distractor passages, with an answer as the target; 20% show only distractors, with the fixed refusal "The sources do not support an answer."

**Four versions, each fixing the last one's problem:**

| Version | What changed | Examples | What went wrong |
|---|---|---|---|
| v1 | Targets are real court paragraphs, keeping only sentences that pass the checks | 2,626 | Learned to answer with citations alone |
| v2 | Also drop targets with under 25 words outside citations | 2,010 | Short answers that stopped before citing |
| v3 | Plain question (written by base Gemma) instead of opinion text as the prompt | 2,010 | Answered, but less grounded: court paragraphs say more than the excerpts shown |
| **v4** | **Target = base Gemma's own answer, kept only if grounded** | **1,115** | Final model; ties base Gemma |

**How v4's examples were built (self-distillation).**
1. Base Gemma answered 2,375 training prompts.
2. An answer was kept only if it passed the source checks, cited no distractor, didn't hedge, and every sentence shared at least 60% of its content words with the passages it cites.
3. Result: 892 answers kept, 755 refusals, 728 dropped. Refusals were capped at 20% of the final set, giving **1,115 examples**.
4. Building the targets took 12 minutes and training 6 minutes, on a rented RTX PRO 6000.

**Why v4 ties base Gemma.** It learns from base Gemma's own good answers, so at best it copies them. On your hand grading: 54 of 81 correct for v4, 51 of 81 for base, which is noise.

**Cost.** GPUs were rented by the hour at $0.59–$2.49, so each training session cost $1–3.

## 5. How an answer is made at run time

1. **Find.** The retriever returns the 10 passages closest to the question, out of 35,338 in the 2026 database (31 ms on a laptop for 10,000 passages).
2. **Answer.** Gemma writes an answer from those passages only, citing each by its id, or refuses (about 4 seconds on a rented GPU; about 1,900 tokens per minute with 4-bit Gemma on Dakota's M5 Mac).
3. **Check.** The five source checks run (under 0.1 seconds). If any fails, the answer is blocked and not shown.

**The 2026 database.** LePaRD's 10,000 most-cited passages (from about 5,000 cases, up to 2016) plus 25,338 passages from 529 Supreme Court opinions (Nov 2018 to Nov 2026), and a list of 293 overruled cases.

## 6. How the answers were graded

- **Who:** Dakota, by hand, for every answer the two models showed on the 2026 database: 81 per model, 162 rows (154 distinct answers).
- **Rule:** an answer is *correct* only if every claim in it is supported by a source it cites. Otherwise it's *partly supported* or *wrong*.
- **Blind:** the grading sheets don't say which model wrote an answer; the labels are in separate files.
- **Second round (Dec 6):** Dakota hand-graded v4's held-out answers with the old prompt and a tighter prompt: 15 of 50 flawed vs 13 of 46, no real difference.
- **Exception:** slide 10's 70B numbers were graded by an AI first pass, and the slide says so.

## 7. Numbers cheat sheet

| Topic | Number |
|---|---|
| Passages in the database | 35,338 (10,000 LePaRD + 25,338 Supreme Court) |
| Retriever training pairs available | 2.08 million |
| Questions | 57 original (23 dev, 34 test), 64 new from random passages, 16 newer-law |
| Recall@10 | BM25 0.262 → final retriever 0.451 (5,000 test queries) |
| Stress test of the checks | caught 3,000 of 3,000 invented citations, short forms and case names; 2,857 of 2,857 altered quotes; wrongly rejected 8 of 3,000 genuine passages |
| Unrelated-sources test | refused all 34 |
| Near-miss test | base Gemma still answered 23 of 26 |
| Hand grading, 2026 database | base 51 correct / 25 partly supported / 5 wrong of 81; v4 54 / 21 / 6 |
| Flawed claims | 37% (base) vs 33% (v4): noise |
| Tighter prompt (v4, held-out, by hand) | 15 of 50 flawed vs 13 of 46 |
| Overruled list | 293 cases; blocks the *Chevron* answer |
| 70B (AI-screened, slide 10) | 57 of 66 handled vs 53 base Gemma, p = 0.34; 7 vs 6 flawed; still states *Chevron* |
| Speed | 70B about 2,900 tokens/min on one H200; Gemma about 1,900 tokens/min on the Mac |
| LoRA adapter | 9.1 million parameters, 35 MB |

## 8. Likely questions and short answers

- **Why not just use a bigger model?** We tried a 70B model (slide 10). It answered more questions but made just as many wrong claims, and it still stated *Chevron*. Size doesn't fix out-of-date law.
- **How do you know the answers are right?** Dakota graded every shown answer by hand, against the passages it cites, with one strict rule.
- **Is v4 better than base Gemma?** Not measurably: 54 vs 51 correct of 81.
- **Do the checks do anything?** They're a guarantee: they caught every invented citation in the stress test. In real runs Gemma never cited outside its sources, so they mostly matter as insurance, and now for overruled law.
- **What can't the checks see?** A real passage that doesn't say what the answer claims, or law that has been overruled but isn't on our list.
- **Is the 2016 cutoff fixed?** For the Supreme Court, mostly: opinions from Nov 2018 to Nov 2026 are in. If asked directly: the October 2016 and 2017 terms and lower courts after 2016 aren't in yet.
- **Why open source and local?** That was the goal: a legal assistant you don't have to pay for. Commercial legal tools charge for access and, per the Stanford study, still hallucinated on 17 to 33 percent of queries. Ours runs on our own Mac for free (~1,900 tokens/min, about 4 seconds per answer), after a few dollars of rented GPU time for training, and the checks guarantee every citation is a real, retrieved source.
- **Why not search all 3.9 million passages?** At full size the retriever finds the cited passage about eight times less often (0.45 to 0.054), all hand grading was on the 35,338-passage database, and LePaRD ends in 2016, so adding it all adds old law, not newer law.
- **What would you do next?** (No longer on the slide.) Add lower-court opinions, record overruled law point by point instead of by whole case, and build a check that reads the question and the passage together.

More detail is in `qa_prep.md` next to the deck.
