# Grounded Legal QA: presentation script

CSI 5328 final presentation. 12 slides, 15-minute slot.
Target: about 13:25 spoken, which leaves about 1.5 minutes for questions.

**Split:** Dakota does slides 1–6 (about 6:25). Josh does slides 7–12 (about 7:00).

**How to read this:**
- Plain text is what you say, word for word.
- *(Italics in parentheses)* are stage directions: where to point, when to click.
- **Database:** every answer number is from the 2026 database (35,338 passages: LePaRD through 2016 plus Supreme Court opinions Nov 2018–Nov 2026, with the overruled-case check). Retrieval Recall@10 is LePaRD's own benchmark.
- **Graded numbers:** Dakota graded all 162 shown answers (81 per model) by hand. The script never ranks base Gemma against v4 on correctness.
- Times on each slide are a target. The running total is in the heading.

---

## DAKOTA

### Slide 1 · Title · 0:35 (running 0:35)

Hi everyone. I'm Dakota, and this is Josh. Our project is grounded legal question answering.

Here's the short version. We built a system that answers legal questions from real court opinions, and tries very hard not to make anything up. It has three parts: a retriever trained to find the passage a judge would cite, a Gemma 4 model that answers only from those passages or refuses, and plain code that rejects any answer whose citations or quotes weren't in what was retrieved.

The lesson we keep coming back to is in the subtitle: a real source isn't always a right answer. We'll cover what worked, what didn't, and where the checks fall short.

*(Click.)*

### Slide 2 · The problem: invented citations · 1:05 (running 1:40)

So why does this matter? Language models write legal citations that look real and aren't.

*(Point to the left card.)* In 2023, in Mata v. Avianca, lawyers were sanctioned for filing a brief full of cases ChatGPT made up.

*(Middle card.)* And this isn't just ChatGPT. A Stanford study found that commercial legal research tools, the ones built on retrieval, still hallucinated on 17 to 33 percent of queries.

*(Right card.)* We reproduced it ourselves. With no sources, base Gemma 4 wrote 38 reporter citations, and at least 7 pointed to the wrong page or to no case at all. We looked each of those up by hand.

*(Point to the bottom line.)* So our approach is simple: never take the model's word for it. It answers only from passages we found the way judges actually cite, and code checks every citation, case name and quote against those passages before anyone sees the answer. The rest of the talk is how well that works, and where it still falls short.

*(Click.)*

### Slide 3 · The system: find, answer, check · 1:05 (running 2:45)

Here's the system, left to right.

Step one: find. A retriever pulls the ten passages closest to the question, out of about thirty-five thousand from real opinions, now including Supreme Court opinions through 2026. We trained it on LePaRD, a dataset of passages judges actually quoted, so it learns what a judge would cite.

Step two: answer. Gemma 4 writes an answer using only those passages, citing each one by its id, or it refuses. We fine-tuned it with LoRA, following the RAFT recipe.

Step three: check. Plain code makes sure every citation, case name and quote appears in the retrieved text, and blocks any answer that rests on a case we know was overruled. If an answer fails, the user never sees it.

*(Point to the dark box.)* Three things here are new: a retriever trained on judges' own citations, an answer model trained on its own grounded answers instead of court text, and checks that also block answers resting on an overruled case.

*(Click.)*

### Slide 4 · Data and test questions · 1:20 (running 4:05)

The data. *(Point to the left column.)*

Our database has 35,338 passages. Ten thousand are the most-cited passages in LePaRD, from about five thousand cases, mostly Supreme Court, and they end in 2016. That cutoff turned out to be a real problem, as you'll see, so we added 25,338 passages from 529 Supreme Court opinions, from November 2018 through November 2026.

The two million places where a later judge quoted a LePaRD passage are the retriever's training pairs.

To test the answers, we wrote 57 plain-language questions, split once into dev and test, and we only picked models using dev. Then we drafted 64 more, each from a randomly chosen passage, so the answer key doesn't depend on what our retriever finds.

*(Point to the chart on the right.)* Our original unanswerable questions turned out to be easy to decline, so we added harder tests. With unrelated sources, both models refused all 34 questions. But in the near miss, where the answering cases are removed and the sources stay on topic, base Gemma still answered 23 of 26. And there are 16 questions about law decided after 2016. Josh will show you what happened with those.

*(Click.)*

### Slide 5 · Retrieval results · 1:15 (running 5:20)

This is the clearest result of the project.

The measure is Recall at 10: how often the passage the judge actually cited shows up in our top ten.

*(Walk down the bars.)* Untrained MiniLM is actually worse than keyword search. BM25 gets 0.26. Training MiniLM on LePaRD gets 0.36. And our final retriever, BGE base trained with hard negatives, reaches 0.45. That's 72 percent better than keyword search, on five thousand held-out queries.

*(Point to the three cards.)* Hard negatives, meaning close-but-wrong passages, gave most of that gain. A bigger model added a bit, about the size of the noise. And mixing in BM25 made every trained model worse.

*(Point to the bottom strip.)* Ten thousand passages is a small database, so we also searched all 3.9 million in LePaRD. Every retriever drops about eightfold, ours to 0.054. But it stays well ahead of keyword search at every size. And that drop overstates the harm a little, because only the exact passage the judge cited counts as a hit.

*(Click.)*

### Slide 6 · The source checks · 1:05 (running 6:25)

Now the checks. These are plain code. No model involved.

*(Point to the list.)* An answer is only shown if it cites at least one retrieved passage, and every reporter citation, every case name and every quotation in it can be found in the retrieved text. Not somewhere in the full opinion. In the text the model actually saw. The fifth rule is new: nothing it cites can come from a case on our list of 293 overruled decisions. Josh will show you why we needed it.

*(Point to the table.)* We stress-tested the checks on three thousand sets of real passages, planting fakes. They caught every invented citation, every invented case name and every altered quote, and nearly every real case that wasn't retrieved. They wrongly rejected only 8 of three thousand genuine passages.

And in our real answer tests, once Gemma had sources, it cited nothing outside them. So the checks work as a guarantee, more than as a measured improvement.

But a citation being real doesn't mean the answer is right. Josh is going to show you what happened when we graded the answers.

*(Hand off to Josh. Click.)*

---

## JOSH

### Slide 7 · Graded answers: were they right? · 2:00 (running 8:25)

Thanks, Dakota.

Passing the checks tells you the sources are real. It doesn't tell you the answer is right. So we graded the answers by hand.

We ran base Gemma and our fine-tuned version four on the 2026 database, over the 34 test questions, the 64 new ones and the 16 newer-law questions. Each model showed 81 answers, and Dakota graded every one against the passages it cites. The rule is strict: an answer is correct only if every claim in it is supported by a source it cites.

*(Point to the chart.)* Base Gemma had 51 fully correct, 25 partly supported and 5 wrong. Version four had 54, 21 and 6.

*(Point to the top right card.)* So 37 percent of base Gemma's answers and 33 percent of version four's had a claim the sources didn't fully back. That gap is small enough to be noise at 81 answers each, so we're not claiming version four is better.

*(Point to the second card.)* Only 5 and 6 answers out of 81 were outright wrong. Every other miss was partly supported, not invented.

A typical partial answer cites the right case, but never states the holding, or says a bit more than the source does.

*(Point to the bottom chart.)* Could we fix the partial answers? Version four learned from base Gemma's own checked answers, so it mostly copies base Gemma. We also tried a tighter answering prompt. Dakota graded version four's held-out answers both ways: 15 of 50 had a flawed claim with the old prompt, and 13 of 46 with the new one. That's no real difference. Stronger fine-tunes, including one trained from a much larger model, did no better.

*(Click.)*

### Slide 8 · What the checks can't see · 1:30 (running 9:55)

This is the finding we didn't expect.

On our original 2016 database, we asked whether courts have to defer to a federal agency's reading of an unclear statute. Both models answered with Chevron deference. They cited a real passage, it was really retrieved, and the answer passed every check.

*(Pause. Point to the red text.)* But Loper Bright overruled Chevron in 2024.

So the checks guarantee a source is real and was retrieved. They can't tell you it's still good law.

*(Point along the timeline.)* So we fixed it in two ways. We added 529 Supreme Court opinions from 2018 through 2026, and a list of 293 overruled cases, with a check that blocks any answer resting on one of them. On the new database, the Chevron answer is blocked for both models, with Loper Bright named as the reason. And questions about newer law now get answers from the newer cases: Dobbs on abortion, Bruen on carrying a gun, Trump v. Anderson on the ballot.

*(Point to the bottom line.)* One limit remains: the list blocks a whole case even when only part of it was overruled. That happened once: it blocked an answer citing Penry for a point that is still good law.

*(Click.)*

### Slide 9 · Would a bigger model fix it? · 0:45 (running 10:40)

One question we expected: would a much bigger model fix this? So we swapped Gemma for Llama 3.3 70B, about eighteen times the size, on the same 66 held-out questions. *(Point to the red label.)* These were screened by an AI grader, not graded by hand.

*(Point to the chart.)* With the tighter prompt, it handled 57 of 66, against 53 for Gemma. That's not significant. *(Point to the cards.)* It mostly declined fewer questions, and it made just as many wrong claims, 7 against 6. And it still stated Chevron.

*(Point to the bottom strip.)* With the default prompt, the big model did worse than Gemma, 49. So the prompt mattered more than size.

*(Click.)*

### Slide 10 · What it costs to train and to run · 0:40 (running 11:20)

Quickly, on cost. Everything here is cheap.

*(Point down the table.)* The retriever trained in 24 minutes. Each Gemma version in under 40. LoRA trains just 9.1 million parameters, a 35 megabyte adapter, and every GPU session cost one to three dollars.

*(Point to the chart on the right.)* At run time, searching ten thousand passages takes 31 milliseconds on a laptop. On our own Mac, an M5 with 16 gigabytes, a 4-bit Gemma writes about 1,900 tokens a minute. Writing the answer is the slow part, about 4 seconds. And all the checks together take under a tenth of a second. Verifying an answer adds about 2 percent to the time.

*(Click.)*

### Slide 11 · Limitations · 1:00 (running 12:20)

We want to be direct about what these results can't support.

*(Gesture across the cards.)* The test sets are small: 34 original and 64 new questions, with one training seed. The original answer key was drafted from cases our retrievers found, which is why we added the 64 questions from random passages. Overruled law is caught only if the case is on our list, and the list works case by case. The database is about 35 thousand passages, and only Supreme Court after 2016. And with all 3.9 million LePaRD passages, recall falls eightfold.

*(Point to the bottom strip.)* The grading is one grader, 81 answers per model. That's enough to show most misses are partial rather than invented, but not to separate base Gemma from version four.

*(Click.)*

### Slide 12 · Conclusions and next steps · 1:05 (running 13:25)

Three takeaways.

*(Point to 1.)* One, the main lesson: passing the checks isn't the same as being right. The checks prove a source is real and retrieved, not that it's still good law. Chevron passed every check on the 2016 database. Newer opinions and a list of overruled cases now block it.

*(Point to 2.)* Two: retrieval was the clearest win. Training on judges' own citations raised Recall at 10 from 0.26 to 0.45 on five thousand held-out queries.

*(Point to 3.)* Three: on the 2026 database, about two in three shown answers were fully supported, 51 and 54 out of 81, and only 5 and 6 were outright wrong. Most of the rest were partly supported, and neither a tighter prompt, more fine-tuning, nor a much bigger model clearly fixed that.

Next steps: add lower-court opinions, record overruled law point by point instead of whole cases, and build a check that reads the question and the passage together.

Thank you. We're happy to take questions.

---

## Quick reference: likely questions

- **Why not just use a bigger model?** Bigger models still invent citations. Commercial tools built on retrieval still hallucinate 17 to 33 percent of the time. The checks give a guarantee no model size gives.
- **How did you grade answers?** By hand: Dakota graded all 81 answers each model showed on the 2026 database, against the passages each one cites, with one strict rule: every claim must be supported by a cited source.
- **Is version four better than base Gemma?** Not measurably. 33 against 37 percent with a flawed claim is within noise at 81 answers each.
- **Why did fine-tuning tie base Gemma?** v4 was trained on base Gemma's own answers that passed the checks, so it learns to copy base. Later tries (a tighter prompt, wider retrieval with reranking, v5, and v6 trained from Qwen 2.5 32B) were only screened, not hand-graded. The tighter prompt cut answers with a wrong claim by about a third, not significant; nothing beat the prompt alone, and v6 mostly learned to refuse.
- **Where did the trained support check go?** It still exists, but its labels came from an AI judge, so its results aren't in the talk.
- **Is the 2016 cutoff fixed?** For the Supreme Court, mostly: opinions from November 2018 to November 2026 are in, plus a list of 293 overruled cases. If asked directly: the October 2016 and 2017 terms and lower courts after 2016 aren't in yet.
- **Does the overruled check catch everything?** Only cases on its list, and it's strict: it blocks a whole case even if only part of it was overruled.
