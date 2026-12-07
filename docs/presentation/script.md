# Grounded Legal QA: presentation script

CSI 5328 final presentation. 13 slides, 15-minute slot.
Target: about 13:50 spoken, which leaves about 1 minute for questions.

**Split:** Dakota does slides 1–8 (about 8:05). Josh does slides 9–13 (about 5:45).

**How to read this:**
- Plain text is what you say, word for word.
- *(Italics in parentheses)* are stage directions: where to point, when to click.
- **Database:** every answer number is from the 2026 database (35,338 passages: LePaRD through 2016 plus Supreme Court opinions Nov 2018–Nov 2026, with the overruled-case check). Retrieval Recall@10 is LePaRD's own benchmark.
- **Graded numbers:** Dakota graded all 162 shown answers (81 per model) by hand. The script never ranks base Gemma against v4 on correctness.
- Times on each slide are a target. The running total is in the heading.

---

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

## Quick reference: likely questions

- **Why not just use a bigger model?** Bigger models still invent citations. Commercial tools built on retrieval still hallucinate 17 to 33 percent of the time. The checks give a guarantee no model size gives.
- **How did you grade answers?** By hand: Dakota graded all 81 answers each model showed on the 2026 database, against the passages each one cites, with one strict rule: every claim must be supported by a cited source.
- **Is version four better than base Gemma?** Not measurably. 33 against 37 percent with a flawed claim is within noise at 81 answers each.
- **Why did fine-tuning tie base Gemma?** v4 was trained on base Gemma's own answers that passed the checks, so it learns to copy base Gemma.
- **Is the 2016 cutoff fixed?** For the Supreme Court, mostly: opinions from November 2018 to November 2026 are in, plus a list of 293 overruled cases. If asked directly: the October 2016 and 2017 terms and lower courts after 2016 aren't in yet.
- **Does the overruled check catch everything?** Only cases on its list, and it's strict: it blocks a whole case even if only part of it was overruled.
