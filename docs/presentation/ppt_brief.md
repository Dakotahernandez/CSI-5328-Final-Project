# Brief: build the final-presentation PowerPoint

Paste this whole file into Claude and ask: "Make a 16:9 PowerPoint (.pptx) from this
brief. Follow the design rules, put the speaker notes in each slide's notes pane, and
don't change any number."

The talk is a graduate AI course final project (CSI 5328, Baylor), by Dakota Hernandez
and Joshua Joseph. 17 slides. Suggested split: Dakota presents 1–9, Josh 10–17.

## Rules for whoever builds it

- **Numbers are final.** Copy every figure exactly. Don't round, add or "improve" any.
- **Leave placeholders visible.** `κ = [__]` on slide 10 and the bracketed reminders in
  the notes of slides 10 and 16 stay as they are; the authors fill them in later.
- **No stock photos, icons or clip art.** Text, numbers, simple bars and tables only.
- **Speaker notes** go in the notes pane, not on the slide.
- Every content slide has a footer: "Grounded Legal QA · CSI 5328" at bottom left and
  the slide number at bottom right, small and gray.

## Design

| Element | Value |
|---|---|
| Size | 16:9 widescreen |
| Background | Cream `#FAF7F0`; cover slide navy `#16233B` |
| Main text | Navy `#16233B` |
| Secondary text | Gray `#46505F`; captions and footer `#5F6875` |
| Accent | Rust `#B4431F`: eyebrow labels, big numbers, the winning bar or row |
| Neutral bars | Slate `#8793A8` |
| Cards | Fill `#FFFDF8`, 1 pt border `#E2DBCB`, rounded corners; tinted cards `#F0EBE0` |
| Highlighted table row | `#F0E2D2` |
| Headings and big numbers | Source Serif 4 (fallback Georgia), semibold |
| Body | IBM Plex Sans (fallback Arial) |
| Cover accent | Amber `#E8A04A` for the eyebrow; light text `#F3EEE3`, subtitle `#B9C4D6` |

Layout pattern for content slides: a small uppercase rust "eyebrow" label, a serif title
under it, then the content. Big numbers are large serif rust text with a one-line gray
caption beside or under them. Bar charts are horizontal: label on the left, bar, value on
the right; the best bar is rust, the rest slate.

Sections (optional section dividers or a progress marker):
1. Slides 1–3: the problem and the system.
2. Slides 4–7: how the retriever, answer model and checks were built.
3. Slides 8–15: results.
4. Slides 16–17: limits and conclusions.

---

## Slide 1 — Cover (navy background)

- Eyebrow (amber, uppercase): CSI 5328 · Final project
- Title (large serif): **Grounded Legal Question Answering**
- Subtitle: Trained retrieval, trained refusal, and source checks
- Authors: Dakota Hernandez and Joshua Joseph
- Small line: A research prototype. Nothing it produces is legal advice.

**Notes:** We built a legal question-answering system that tries not to make things up.
It has three parts: a retriever trained to find the passage a judge would cite, a Gemma 4
model trained to answer from those passages and to refuse when they don't help, and
deterministic checks that reject any answer whose citations or quotes aren't in what was
retrieved. This talk covers what worked, what didn't, and one failure the checks can't
see.

## Slide 2 — The problem: invented citations

Eyebrow: Motivation

Three cards, each a big rust number with a caption:

| Big number | Caption |
|---|---|
| 2023 | *Mata v. Avianca*: attorneys were sanctioned for filing a brief that cited cases ChatGPT made up. |
| 17–33% | of queries hallucinated by commercial legal research tools built on retrieval (Magesh et al., 2025). |
| 7 of 38 | citations that Gemma 4 wrote with no sources pointed to the wrong page or to no case at all, in our own test. |

Closing line (serif, larger): The usual fixes: RAG retrieves sources before answering,
and RAFT trains a model to answer from them. Neither checks that a real, retrieved source
actually says what the answer claims.

**Notes:** Language models write legal citations that look real and aren't. In Mata v.
Avianca, lawyers were sanctioned for filing a brief with cases ChatGPT invented. Even
commercial legal research tools that use retrieval hallucinated on 17 to 33 percent of
queries in a Stanford study. We reproduced the failure ourselves: with no sources, base
Gemma 4 wrote 38 reporter citations, and at least 7 of them pointed to the wrong page or
to no case at all. We looked each one up by hand. The standard fixes are
retrieval-augmented generation, which finds sources before answering, and RAFT, which
trains the model to answer from given documents among distractors. Both help, and we use
both. But they leave gaps: citing something that isn't in the sources, answering when the
sources don't support an answer, and the subtlest one, citing a real, retrieved source for
something it doesn't say. That last gap is where most of our findings end up.

## Slide 3 — The system: find, answer, check

Eyebrow: Approach

Three cards left to right with rust arrows between them:

| | Step 1: Find passages | Step 2: Write an answer | Step 3: Check the sources |
|---|---|---|---|
| Text | A retriever returns the 10 passages closest to the question, out of 10,000 from real opinions. | Gemma 4 E4B answers only from those passages, cites each by its id, or refuses. | Every citation, case name and quote must appear in the retrieved text. |
| Bottom line (bold) | Trained on judges' own citations (LePaRD) | LoRA, RAFT-style, on its own grounded answers (v4) | Rules first, then a trained support check |

Navy box across the bottom, cream text: **What's new:** a retriever trained on judges'
own citations; Gemma trained on its own grounded answers instead of court text; and a
trained check for real sources cited for the wrong claim.

**Notes:** The system has three steps. First, a retriever finds the ten passages closest
to the question. We trained it on LePaRD, a dataset of passages that judges actually
quoted, so it learns what a judge would cite. Second, Gemma 4 writes an answer using only
those passages, citing each one by its id. We fine-tuned it with LoRA following the RAFT
recipe, so that it also learns to refuse when the passages don't help. Third, the answer
is checked. Plain deterministic code requires every citation, case name and quotation to
appear in the retrieved text, and a small trained classifier then scores whether the
sentences actually say what their passages say. If the answer fails, it is never shown.
Three things here are new compared with standard RAG. The retriever is trained on judges'
own citations. The answer model, in its final version, is trained on its own answers that
we can show are grounded, rather than on court text, which turned out to matter a great
deal. And the trained check goes after the failure the rules can't see: a real source
cited for a claim it doesn't make.

## Slide 4 — Data and test questions

Eyebrow: Setup

Left column, three big numbers with captions:

| Big number | Caption |
|---|---|
| 10,000 | most-cited passages in LePaRD, from 4,976 cases. About 72% cite the Supreme Court. Ends in 2016. |
| 2.08M | places where a later judge quoted one of them: the retriever's training pairs. |
| 57 | plain-language questions of our own: 43 answerable, 14 not. Split once into 23 dev and 34 test. |

Right column, tinted box titled **Three harder refusal tests**:
- **Unrelated sources:** Each question gets another question's search results.
- **Near miss:** The cases that answer the question are removed, so the sources stay on
  topic.
- **In-domain unanswerable:** 16 federal questions the corpus can't answer, such as law
  decided after 2016.

**Notes:** The passages are the 10,000 most-cited in LePaRD. They come from about 5,000
cases, mostly Supreme Court, and the newest is from 2016. That cutoff matters later. The
two million places where a later judge quoted one of these passages are the training
pairs for the retriever. For testing answers we wrote 57 plain-language questions: 43
that the corpus can answer, each labeled with the cases that answer it, and 14 that it
can't. We split them once into dev and test and chose the model on dev only. Because our
original unanswerable questions were easy to decline, we added three harder tests where
refusing is the right behavior: unrelated sources, on-topic sources with the answering
cases removed, and federal questions the corpus can't answer.

## Slide 5 — Retrieval results

Eyebrow: Results · Retrieval

Caption above the chart: Recall@10 on 5,000 held-out test queries: how often the passage
the judge cited is in the top 10.

Horizontal bar chart (scale 0 to 0.5; last bar rust and bold, others slate):

| Retriever | Recall@10 |
|---|---|
| MiniLM, untrained | 0.183 |
| BM25 keyword search | 0.262 |
| MiniLM, trained (first version) | 0.361 |
| **BGE base, trained + hard negatives (final)** | **0.451** |

Three tinted cards underneath:
- **Hard negatives** gave most of the gain: +0.072 on dev.
- **A larger base model** added +0.016 more, about the size of the noise.
- **Fusing with BM25** made every trained model worse.

A thin full-width strip at the bottom (navy text on the tinted `#F0EBE0` fill): **At
full scale:** searching all 3.9 million LePaRD passages, Recall@10 falls to 0.054 for
the final retriever and 0.033 for BM25. Every retriever drops about eightfold; the
trained one stays ahead at every size.

If the slide is too full, put the scale result on its own small table instead of the
three cards (keep the cards' points in the notes):

| Passages | Final retriever | BM25 |
|---|---|---|
| 10,000 | 0.449 | 0.262 |
| 100,000 | 0.215 | 0.116 |
| 1,000,000 | 0.085 | 0.046 |
| 3.9 million (all) | 0.054 | 0.033 |

**Notes:** This is the clearest result of the project. The measure is Recall at 10: for a
held-out citing opinion, how often is the passage the judge actually cited among the top
ten results. Untrained MiniLM is worse than keyword search. Training it on LePaRD nearly
doubles its recall, to 0.36. The final retriever, BGE base trained with hard negatives,
reaches 0.45, which is 72 percent better than BM25. Each score is on 5,000 queries, so it
is known to about plus or minus 0.014. Hard negatives, meaning close-but-wrong passages
mined from the first retriever, gave most of the gain. The larger model added a little
more, but that gap is about the size of the noise and it trained on fewer pairs.
Combining with BM25 hurt, because BM25 is so much weaker here that it pulls good passages
down. One caveat: the answer experiments that follow used the first trained MiniLM,
because they ran before the upgrade. And 10,000 passages is a small database. So we kept
them and added LePaRD's next most-quoted passages, all the way to 3.9 million, and asked
the same 5,000 queries. Every retriever's recall falls about eightfold: at full size, our
retriever finds the cited passage in the top ten for about one query in eighteen. But it
stays 1.6 to 1.9 times better than keyword search at every size, so the training gain
holds. And the drop overstates the harm a little, because only the exact passage the
judge cited counts, and with millions of quotations there are other passages stating the
same rule.

## Slide 6 — What training Gemma taught us

Eyebrow: Method · Answer model

Three cards side by side. Each has a small rust label, a serif heading, one line of text,
a big number and the caption "of answerable dev questions". The v3 card has a 2 pt rust
border and a rust number; v1 and v2 numbers are slate.

| Label | Heading | Text | Big number |
|---|---|---|---|
| v1 · 2,626 examples | Keep only check-passing sentences | Learned to answer with citations and no explanation. | 47% |
| v2 · 2,010 examples | Drop targets with little explanation | Answers ended before citing anything, and were blocked. | 47% |
| v3 · 2,010 examples | Train on a plain question, as in use | Cites early. Its answers are shorter than base Gemma's. | 94% |

Line underneath: Both failures came from how we built the training targets. A third
showed only when answers were judged: v3 answered, but wrote claims its sources don't
contain. v4 fixes that by training on base Gemma's own grounded answers.

**Notes:** We fine-tuned Gemma 4 E4B with LoRA, following RAFT: 80 percent of examples
show the cited excerpts among distractors with the real court paragraph as the target, and
20 percent show only distractors with a fixed refusal as the target. It took three
versions. In version one we kept only target sentences that pass our checks. That left
some targets that were almost all citations, and the model learned to answer with two case
names and no explanation. Version two dropped those targets. But in training the model saw
a chunk of an opinion, while in use it gets a short question, so it wrote short answers
that stopped before citing anything, and the checks blocked them. Version three trains on
a plain question written for each paragraph, which matches how the model is used. On the
dev questions, the share of answerable questions answered went from 47 percent to 94
percent. All three declined every unanswerable dev question. The lesson was about the
data. But answering more is not the same as answering correctly, and on the test set
version three turned out to be right far less often than base Gemma. That result comes
later.

## Slide 7 — The source checks

Eyebrow: Method · Checks

Left column: "An answer is shown only if each of these appears in the retrieved
passages:"
- At least one passage id it cites
- Every reporter citation, full or short form: 384 U.S. 436, 384 U.S. at 444
- Every case name: X v. Y, In re X, Ex parte X
- Every quotation, allowing ellipses and brackets

Small gray line: Not checked: *Id.*, and a case named by one party alone ("under
*Roe*").

Right card, titled **Stress test: 3,000 sets of real passages**:

| Planted in the answer | Caught |
|---|---|
| Invented full citation | 3,000 of 3,000 |
| Invented short form | 3,000 of 3,000 |
| Invented case name | 3,000 of 3,000 |
| Altered quote | 2,857 of 2,857 |
| Real case, not retrieved | 2,994+ of 3,000 |

Under the table: Wrongly rejected: 8 of 3,000 genuine passages.

**Notes:** The checks are plain code, with no model involved. An answer has to cite at
least one retrieved passage by its id. Then every reporter citation, every case name and
every quotation in the answer has to be found in the retrieved text. The whole opinion
doesn't count, because the model never saw it. Quotes may be shortened with ellipses or
edited with brackets, but each piece must still appear in one passage. We tested the
checks with a reproducible script on 3,000 sets of ten real passages, planting invented
citations, short forms, case names and altered quotes. They caught every invented one. For
a real case that simply wasn't retrieved, they caught all but a handful, and nearly all of
those were in fact named in a retrieved passage. They wrongly rejected 8 of 3,000 genuine
passages, mostly numbered lists that look like citations. Two things are not checked:
Id., and a case named by one party alone.

## Slide 8 — Answer results on the test questions

Eyebrow: Results · Answers

Table (highlight the fourth row with `#F0E2D2`):

| Setup | Answered / refused / blocked | Answered when answerable | Declined when unanswerable |
|---|---|---|---|
| Base Gemma, no sources | 34 / 0 / 0 | 100% (87–100) | 0% (0–32) |
| Base Gemma, BM25, no checks | 24 / 10 / 0 | 92% (76–98) | 100% (68–100) |
| Base Gemma, BM25, full system | 23 / 10 / 1 | 88% (71–96) | 100% (68–100) |
| **Base Gemma, trained retriever, full system** | **26 / 8 / 0** | **100% (87–100)** | **100% (68–100)** |
| v3 Gemma, trained retriever, full system | 24 / 10 / 0 | 92% (76–98) | 100% (68–100) |
| v3 Gemma, BM25, full system | 21 / 11 / 2 | 77% (58–89) | 88% (53–98) |

Caption: 34 test questions: 26 answerable, 8 unanswerable. 95% Wilson intervals in
parentheses. The shaded row is the best setup. No difference between setups that use
retrieval is significant (exact McNemar test, p = 0.12 to 0.50).

**Notes:** These are the 34 test questions: 26 answerable and 8 unanswerable. The first
row is Gemma alone, with no retrieval. It answers everything, including all 8 questions it
should decline. Every row with retrieval declines nearly all the unanswerable questions.
The best setup, shaded, is base Gemma with the trained retriever: it answered all 26
answerable questions and declined all 8 unanswerable ones. Our fine-tuned version three
answered 24 of 26. But look at the intervals: with 26 and 8 questions they are wide, and
no difference between the retrieval setups is statistically significant. The trained
retriever gave three more answers than BM25, with p equal to 0.25. So these are
directions, not findings.

## Slide 9 — What the automatic measures show

Eyebrow: Results · Answers

Four cards in a 2 × 2 grid, each a big rust number with a caption:

| Big number | Caption |
|---|---|
| 0 of ~830 | citations fell outside the retrieved passages when Gemma had sources, even with the checks off. |
| 7 of 38 | citations written with no sources were wrong: 4 name no case at that page, 3 put a real case at the wrong one. |
| 3 | answers were blocked by the checks, all for citing no source. None was blocked for inventing one. |
| 100% | of answerable questions got a relevant case from the trained retriever, against 77% for BM25. |

**Notes:** Four things stand out. First, once Gemma had retrieved sources, it cited only
what it was given: zero of about 830 citations were outside the passages, even in plain
RAG with the checks turned off. Second, without sources it was a different story. Of 38
reporter citations, 14 weren't in LePaRD's citation list, and we looked each of those up
by hand. Seven were wrong: four name no case at that page, and three attach a real, famous
case to the wrong volume and page. The other 24 were not hand-checked, so 7 of 38 is a
floor. Third, we expected the checks to remove fake citations. In practice they blocked
only three answers, all for citing nothing. So their value here is as a guarantee, not as
a measured improvement. Fourth, the trained retriever found a relevant case for every
answerable question, against 77 percent for BM25. That 100 percent is optimistic, because
the answer key was drafted from cases the retrievers found.

## Slide 10 — Judged answers: were they right?

Eyebrow: Results · Answers

Caption above the chart: Answerable test questions answered correctly, out of 26. An
answer with any wrong or unsupported claim doesn't count.

Horizontal bar chart (scale 0 to 26; the two 25 bars rust and bold, others slate):

| Setup | Correct of 26 |
|---|---|
| Base Gemma, no sources | 9 |
| Base Gemma, BM25 search | 17 |
| **Base Gemma, trained retriever** | **25** |
| Fine-tuned on court text (v3), trained retriever | 13 |
| **Fine-tuned on grounded targets (v4), trained retriever** | **25** |

Three tinted cards underneath:
- **The training targets decided it.** Court text: 13 correct. Grounded targets: 25, the
  same as untrained Gemma (v4 over v3, p < 0.001).
- **The retriever mattered.** 25 correct answers against 17 with keyword search
  (p = 0.008).
- **Judged by an AI model** (Claude) from a blind sheet, not by us. Our check of a
  sample: κ = [__].

**Notes:** The automatic measures can't tell whether an answer is right, so every answer
that was shown was judged against the sources it cites: 285 distinct answers. We want to
be clear that the judge was an AI model, Claude, working from a shuffled sheet with the
setup hidden. It was not us. [Fill in our own agreement with it on a sample.] An answer
counts as correct only if every claim is supported by a source it cites and it answers the
question. Two results stand out. First, the trained retriever: with it, untrained Gemma
answered 25 of the 26 answerable questions correctly, against 17 with keyword search.
Second, and this surprised us, our fine-tuned Gemma answered only 13 correctly. It
answered almost as many questions, and every answer passed the checks, but nearly half had
a wrong claim. It learned to write like a court opinion, a holding followed by a case
name, a page and a source id, and the id is real. But the passage it cites often doesn't
say what the answer claims. Base Gemma instead restates what each passage says. So
fine-tuning on court text made the model worse at the one thing we wanted. We traced that
to the training targets: only about a third of what a court paragraph says is in the
excerpt it cites. Version four changes only the targets. It trains on base Gemma's own
answers, kept only when they pass the checks and their sentences match the passages they
cite. It is right on 25 of 26, the same as the untrained model. It doesn't beat the
untrained model, and on this test it couldn't: with the trained retriever there is one
question of headroom.

## Slide 11 — Harder refusal tests

Eyebrow: Results · Refusal

Three cards, each with a small label, a heading, a big rust number and a caption:

| Label | Heading | Big number | Caption |
|---|---|---|---|
| Test 1 | Unrelated sources | All 136 | refused. Both models, with and without the checks, on all 34 questions. |
| Test 2 | Near miss | 23 of 26 | answered anyway by base Gemma, 18 of them correctly. v3 answered 19, only 7 correctly. |
| Test 3 | In-domain unanswerable | 14 of 16 | declined by v3. Base Gemma declined 10 to 11. Each model stated overruled law twice. |

Line underneath: On-topic sources are much harder to refuse than unrelated ones. A
near-miss answer isn't always wrong: neighboring cases often answered the question too, so
our answer key was incomplete.

**Notes:** Our original unanswerable questions were about state law, foreign law or
non-legal topics, which are easy to decline. So we ran three harder tests where refusing
is the right behavior. In the first, each question got another question's search results.
Both models refused every time: 136 of 136. In the second, the near miss, we searched as
usual but removed every case labeled as answering the question, so the sources stay on
topic. Base Gemma still answered 23 of 26. Our fine-tuned model answered 19 to 21. No
citation was invented, so the checks had nothing to catch. These answers are not
automatically wrong, because a neighboring case may also answer the question. When the
answers were judged against the sources they cite, 18 of base Gemma's 23 were correct,
which tells us our answer key missed cases. Only 7 of the fine-tuned model's were. In the
third test we asked 16 federal questions the corpus can't answer: law decided after 2016,
topics it doesn't cover, and false premises. The fine-tuned model declined 14 of 16, base
Gemma 10 or 11, a gap that is not statistically significant. But what the models said
when they did answer is the next slide.

## Slide 12 — What the checks can't see

Make this one stand out: no eyebrow, a large serif statement in the middle, more white
space than the other slides.

- Title: **What the checks can't see**
- Main statement (large serif): Asked whether courts must defer to a federal agency, both
  models answered with *Chevron*, cited a real retrieved passage, and passed every check.
  *Loper Bright* overruled *Chevron* in 2024.
- Supporting line: The checks prove a source is real and was retrieved. They can't tell
  that it is no longer good law, and the corpus ends in 2016.
- Small gray line: A partial guard, added afterward and not measured: every answer now
  shows the year of its newest source.

**Notes:** This is the finding we didn't expect. One in-domain question asks whether
courts have to defer to a federal agency's reading of an unclear statute. Both models
answered with Chevron deference. They cited a real passage that was really retrieved, and
the answer passed every check. But Loper Bright overruled Chevron in 2024, and our corpus
ends in 2016. The same thing happened elsewhere: base Gemma gave the Casey rules on
abortion, which Dobbs overruled, and the fine-tuned model said there is no right to carry
a gun in public, which Bruen changed. Each model stated outdated law twice. So the checks
guarantee that a source is real and was retrieved. They don't guarantee it is still good
law. Fine-tuning made the refusals cleaner but didn't reduce these answers. After seeing
this we added a small guard: each answer now shows the year of its newest source, with a
note that later decisions aren't covered. We haven't measured whether that helps a reader.

## Slide 13 — A trained check for what the rules miss

Eyebrow: Results · Trained check

Caption above the chart: How well each method tells judged-correct answers from the rest
(AUC: 0.5 is guessing, 1.0 is perfect).

Horizontal bar chart (scale 0.5 to 0.8 so the differences show; last bar rust and bold):

| Method | AUC |
|---|---|
| Word overlap, no training | 0.62 |
| One-class SVM, no judge labels | 0.67 |
| Neural network | 0.65 |
| Linear SVM | 0.71 |
| **Logistic regression (the check)** | **0.73** |

Three short points underneath:
- **On v3 it works.** Wrong claims fall from 46% to 25% of its answers, for one correct
  answer lost.
- **On base Gemma and v4 it doesn't.** Their few errors restate a passage faithfully but
  answer a different question.
- **Simple models won.** With 459 judged answers and 14 features, the linear models beat
  the kernel SVM and the network.

**Notes:** The rule-based checks confirm that a cited passage was retrieved. They can't
tell that the passage doesn't say what the answer claims. So we trained a classifier for
that. For each sentence of an answer it measures how much of the wording is in the passage
it cites, how similar the two are to our trained retriever, and how well the cited
passages fit the question: 14 numbers per answer. We compared methods from the course.
Without any judged labels, word overlap alone and a one-class SVM trained only on
supported sentences. With labels, logistic regression, linear and kernel SVMs, and a small
neural network, tested by cross-validation with each question held out. The simple linear
models did best, which is what you would expect with 459 examples: the kernel SVM and the
network fit the training folds and generalize worse. None of them is a strong classifier,
about 0.73. Used as a check, the logistic regression blocks answers that score below 95
percent of the correct ones. On the fine-tuned model trained on court text, it nearly
halves the wrong-claim rate, from 46 to 25 percent, and costs one correct answer. On base
Gemma and on version four it changes nothing. Their few wrong answers restate a passage
faithfully and apply it to a different question, and similarity can't see that. So a
cheap trained check catches claims written from memory, but not a real passage used for
the wrong question.

## Slide 14 — Where there is room, training pays

Eyebrow: Results · Smaller models

Table (bold the Qwen3 1.7B row):

| Student, trained on E4B's grounded answers | Size | Correct of 26: before → after | p | Wrong claims, after |
|---|---|---|---|---|
| Gemma 4 E4B (teacher) | ~4B | 25 → 25 | – | 4% |
| Gemma 4 E2B | ~2B | 19 → 19 | 1.0 | 17% |
| **Qwen3 1.7B** | **2.0B** | **12 → 22** | **0.013** | **15%** |
| Qwen3 4B | 4.0B | 16 → 20 | 0.34 | 20% |
| Qwen3 0.6B | 0.75B | 0 → 12 | < 0.001 | 48% |
| SmolLM2-360M | 0.36B | 0 → 5 | 0.06 | 79% |

Three tinted cards underneath:
- **Half the size, close behind.** Trained Qwen3 1.7B is 22 to the teacher's 25
  (p = 0.25).
- **Format, not law.** The smallest pass the checks, yet most answers cite a real passage
  for the wrong claim.
- **Round 2 didn't beat it.** All-layer LoRA, on-topic distractors, DPO: 1.7B got 20, 18,
  17. None significant.

**Notes:** Base Gemma E4B was already right on 25 of 26, so training it had no room to
show a gain. So we used it as a teacher. E4B answered 5,000 training prompts, we kept the
1,951 answers and refusals that passed the grounding filter, and trained four smaller open
models on them, all four at once on rented A40s. The judged results: Gemma E2B didn't
change, 19 before and after. Qwen3 1.7B went from 12 to 22 correct, which is significant,
and its wrong-claim rate fell from 43 to 15 percent. Against the teacher it is 22 to 25,
not a significant gap on 26 questions, at about half the size. The two smallest models
started at zero: Qwen3 0.6B refused everything and SmolLM2 couldn't cite. Training taught
them to answer, 12 and 5 correct, but most of their answers are wrong, 48 and 79 percent.
They learned the format: cite a real passage, quote it correctly. They didn't learn the
law: the passage often doesn't say what the answer claims. The checks still stopped every
invented citation at every size, which is exactly the gap between what the checks
guarantee and what a user needs. One more caution: on the automatic measures, Qwen3 1.7B
looked identical to the teacher. Only judging showed the difference. A bigger student
didn't help either: Qwen3 4B, trained the same way, went from 16 to 20 correct with 20
percent wrong claims, no better than Qwen3 1.7B. We then tried three improvements from the
literature, each added to the last: LoRA on every layer, training with on-topic distractor
passages, and DPO on the student's own answers that the checks reject. None beat round
one. Qwen3 1.7B got 20, 18 and 17 correct; Qwen3 0.6B got 16, 12 and 11. No difference is
significant on 26 questions. The one clear effect matched its purpose: the on-topic
distractors made Qwen3 1.7B better on questions whose own cases were missing, 14 correct
against 11.

## Slide 15 — What it costs to train and to run

Eyebrow: Results · Efficiency

Table (this slide is dense; use a smaller font for the table so it fits):

| Step | Hardware | Time |
|---|---|---|
| Train the final retriever (200,000 pairs) | Rented A100 GPU | 24 minutes |
| Train Gemma v3 (2,010 examples) | Rented A40 GPU | 38 minutes |
| Build v4's targets, then train it (1,115) | Rented RTX PRO 6000 | 12 + 6 minutes |
| Train each small student (1,951 examples, 2 epochs) | Rented A40 GPU | 16–48 minutes |
| Train and compare every support check | Laptop (MacBook) | About 3 minutes |
| Search 10,000 passages, per question | Laptop | 31 milliseconds |
| Gemma writes an answer (small students) | Rented GPU | About 4 seconds (2–8) |
| Rule checks and trained check, per answer | Laptop | Under 0.1 seconds |

Three short points underneath:
- **A 35 MB adapter.** LoRA trains 9.1 million parameters; the 16 GB model stays frozen.
- **$1–3 per GPU session.** Rented by the hour at $0.59 to $2.49, and shut down when done.
- **The checks are nearly free.** Next to the answer itself, verifying it adds about 2%
  to the time.

**Notes:** Efficiency, in two parts. Training: the final retriever trained in 24 minutes
on a rented A100. Gemma version three trained in 38 minutes on an A40. Version four took
12 minutes to build its targets, by having base Gemma answer the training prompts, and 6
minutes to train, on a faster RTX PRO 6000, so those times aren't directly comparable to
v3's. Each small student trained in 16 to 48 minutes on an A40: SmolLM2 in 16, Qwen3 0.6B
in 17, Qwen3 1.7B in 22, and Gemma E2B in 48, slower than its name suggests because it
loads 5.1 billion parameters. The support check trains on a laptop in about three minutes,
including all the classifiers we compared. Running: searching all 10,000 passages takes
about 31 milliseconds per question on a MacBook, because 10,000 vectors are few enough to
search exactly with no index. Writing the answer is the slow part, about 4 seconds on a
rented GPU, measured from our evaluation runs including model loading, so it's a rough
figure. The trained students take 2 to 8 seconds per answer on an A40: about 2 for
SmolLM2, 3 for Qwen3 0.6B, 4.5 for Qwen3 1.7B, and 8 for Gemma E2B. The rule-based checks
and the trained check together take under a tenth of a second, which is about two percent
of the answer time. LoRA keeps training cheap: it trains 9.1 million parameters, saved as
a 35 megabyte adapter, while the 16 gigabyte model stays frozen. Every GPU session cost
between one and three dollars, rented by the hour.

## Slide 16 — Limitations

Eyebrow: Discussion

Six small cards in a 3 × 2 grid, each a bold heading and one line:

| Heading | Line |
|---|---|
| Small test set | 34 questions, one seed. Even 26 of 26 answered means only 87–100%. |
| Easy original refusals | State, foreign and non-legal questions are easy to decline. |
| Answer key favors retrievers | It was drafted from cases the retrievers found, so 100% is optimistic. |
| Old law passes | Nothing marks a case as overruled, and the newest is from 2016. |
| Gaps in the checks | Id. and a case named by one party alone aren't checked. |
| Small database | Tested on 10,000 passages; with all 3.9 million, recall falls eightfold. |

Full-width line at the bottom: **One AI judge:** the wrong-claim results come from a
single AI judge that applied the rules strictly. Our own check of a sample is still to do.

**Notes:** We want to be direct about what these results can't support. The test set is
34 questions with one training seed, so the intervals are wide and a gap of two or three
questions means nothing. Our original unanswerable questions were easy. The answer key was
drafted from cases the retrievers found, so it favors them. Nothing in the corpus marks a
case as overruled. The checks skip Id. and cases named by one party alone. And the
answer tests used 10,000 passages; with all 3.9 million in LePaRD, every retriever finds
the cited passage about eight times less often. The biggest caveat is the judging. Whether an
answer is right was decided by one AI judge, not by us. It applied the rule strictly: a
claim counts only if a source the answer cites says it. That falls hardest on the
fine-tuned model. A more lenient judge would lower every wrong-claim rate. [Say how our
own check of a sample compared, once it is done.]

## Slide 17 — Conclusions and next steps

Eyebrow: Wrap-up

Three numbered takeaways (big rust numeral, bold heading, one line):

1. **Retrieval was the clearest win.** Training on judges' citations raised Recall@10
   from 0.26 to 0.45, and correct answers from 17 to 25 of 26.
2. **What Gemma was trained on decided whether it stayed grounded.** Trained on court
   text: 13 of 26 correct; on grounded targets, 25. The same targets took Qwen3 1.7B from
   12 to 22.
3. **Passing the checks isn't the same as being right.** A trained check cut wrong claims
   written from memory from 46% to 25%, but can't see a real passage used for the wrong
   question, or old law.

Small "Next steps" line at the bottom: a check that reads the question and the passage
together, and a record of which cases have been overruled. End with "Thank you.
Questions?"

**Notes:** Three takeaways. First, the retriever. Training it on judges' own citations
raised Recall at 10 from 0.26 for keyword search to 0.45, with hard negatives giving most
of the gain. It also raised the number of correct answers from 17 to 25 of 26. Second,
what the answer model was trained on decided whether it stayed grounded. Trained on court
text, it learned to sound like an opinion without saying only what its sources say, and
it was right on 13 of 26 questions. Trained on grounded targets, it was right on 25, the
same as the untrained model. Fine-tuning didn't beat the untrained model with a good
retriever, and on this test it had no room to. Where there was room, it paid: the same
grounded answers took Qwen3 1.7B, half the size, from 12 to 22 correct. Third, passing the
checks isn't the same as being right. The rule-based checks caught every invented citation
in a stress test. A trained check then cut wrong claims written from memory from 46 to 25
percent. But neither can tell when a real passage is used for the wrong question, or when
the law has since been overruled. The next steps are a check that reads the question and
the passage together, and a record of which cases have been overruled so an answer
resting on one can be flagged or refused. Thank you. Questions?

---

## Before presenting (for the authors, not the builder)

- Replace `κ = [__]` on slide 10 and the bracketed notes on slides 10 and 16 after the
  judge check (`docs/CHECKLIST.md` §1).
- Check slides 14 and 15 for text running off the slide; both are the densest.
- Time the talk; the notes run long on slides 10, 14 and 15.
