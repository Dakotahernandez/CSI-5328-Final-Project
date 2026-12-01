# Grounded Legal QA: presentation script

CSI 5328 final presentation. 11 slides, 15-minute slot.
Target: about 11 minutes spoken, which leaves about 4 minutes for questions.

**Split:** Dakota does slides 1–6 (about 5:50). Josh does slides 7–11 (about 5:10).

**How to read this:**
- Plain text is what you say, word for word.
- *(Italics in parentheses)* are stage directions: where to point, when to click.
- **Judged numbers:** every correctness number is from answers we judged by hand, and the script always says how many. We judged 25; that is too few to compare systems, so the script never ranks them on correctness.
- Times on each slide are a target. The running total is in the heading.

---

## DAKOTA

### Slide 1 · Title · 0:30 (running 0:30)

Hi everyone. I'm Dakota, and this is Josh. Our project is grounded legal question answering.

Here's the short version. We built a system that answers legal questions from real court opinions, and tries very hard not to make anything up. It has three parts: a retriever trained to find the passage a judge would cite, a Gemma 4 model that answers only from those passages or refuses, and plain code that rejects any answer whose citations or quotes weren't in what was retrieved.

We'll cover what worked, what didn't, and one failure the checks can't see.

*(Click.)*

### Slide 2 · The problem: invented citations · 1:05 (running 1:35)

So why does this matter? Language models write legal citations that look real and aren't.

*(Point to the left card.)* In 2023, in Mata v. Avianca, lawyers were sanctioned for filing a brief full of cases ChatGPT made up.

*(Middle card.)* And this isn't just ChatGPT. A Stanford study found that commercial legal research tools, the ones built on retrieval, still hallucinated on 17 to 33 percent of queries.

*(Right card.)* We reproduced it ourselves. With no sources, base Gemma 4 wrote 38 reporter citations, and at least 7 pointed to the wrong page or to no case at all. We looked each of those up by hand.

The standard fixes are RAG, which finds sources before answering, and RAFT, which trains the model to answer from documents it's given. We use both. But *(point to the bottom line)* neither one checks that a real, retrieved source actually says what the answer claims. That gap is where most of our findings end up.

*(Click.)*

### Slide 3 · The system: find, answer, check · 1:05 (running 2:40)

Here's the system, left to right.

Step one: find. A retriever pulls the ten passages closest to the question, out of ten thousand from real opinions. We trained it on LePaRD, a dataset of passages judges actually quoted, so it learns what a judge would cite.

Step two: answer. Gemma 4 writes an answer using only those passages, citing each one by its id, or it refuses. We fine-tuned it with LoRA, following the RAFT recipe.

Step three: check. Plain code makes sure every citation, case name and quote appears in the retrieved text. Then a small trained classifier scores whether each sentence says what its passage says. If an answer fails, the user never sees it.

*(Point to the dark box.)* Three things here are new: a retriever trained on judges' own citations, an answer model trained on its own grounded answers instead of court text, and a trained check for a real source cited for the wrong claim.

*(Click.)*

### Slide 4 · Data and test questions · 0:55 (running 3:35)

The data. *(Point to the left column.)*

Our database is the ten thousand most-cited passages in LePaRD, from about five thousand cases, mostly Supreme Court. The newest is from 2016. Remember that date, it matters later.

The two million places where a later judge quoted one of those passages are the retriever's training pairs.

To test the answers, we wrote 57 plain-language questions: 43 the database can answer, 14 it can't. We split them once into dev and test, and we only picked models using dev.

This week we also drafted 64 more questions, 50 answerable and 14 not, each from a randomly chosen passage, so the answer key doesn't depend on what our retriever finds. We've run the systems on them, but haven't judged those answers yet.

*(Point to the right box.)* Our original unanswerable questions turned out to be easy to decline, so we added three harder refusal tests: unrelated sources, a near miss where the answering cases are removed, and federal questions the database just can't answer.

*(Click.)*

### Slide 5 · Retrieval results · 1:15 (running 4:50)

This is the clearest result of the project.

The measure is Recall at 10: how often the passage the judge actually cited shows up in our top ten.

*(Walk down the bars.)* Untrained MiniLM is actually worse than keyword search. BM25 gets 0.26. Training MiniLM on LePaRD gets 0.36. And our final retriever, BGE base trained with hard negatives, reaches 0.45. That's 72 percent better than keyword search, on five thousand held-out queries.

*(Point to the three cards.)* Hard negatives, meaning close-but-wrong passages, gave most of that gain. A bigger model added a bit, about the size of the noise. And mixing in BM25 made every trained model worse.

*(Point to the bottom strip.)* Ten thousand passages is a small database, so we also searched all 3.9 million in LePaRD. Every retriever drops about eightfold, ours to 0.054. But it stays well ahead of keyword search at every size. And that drop overstates the harm a little, because only the exact passage the judge cited counts as a hit.

*(Click.)*

### Slide 6 · The source checks · 1:00 (running 5:50)

Now the checks. These are plain code. No model involved.

*(Point to the bullets.)* An answer is only shown if it cites at least one retrieved passage, and every reporter citation, every case name and every quotation in it can be found in the retrieved text. Not somewhere in the full opinion. In the text the model actually saw.

*(Point to the table.)* We stress-tested them on three thousand sets of real passages, planting fakes. They caught every invented citation, every invented case name and every altered quote, and nearly every real case that wasn't retrieved. They wrongly rejected only 8 of three thousand genuine passages.

And in our real answer tests, once Gemma had sources, it cited nothing outside them. Zero out of about 830 citations. So the checks work as a guarantee, more than as a measured improvement.

But a citation being real doesn't mean the answer is right. Josh is going to show you what happened when we actually judged the answers.

*(Hand off to Josh. Click.)*

---

## JOSH

### Slide 7 · Judged answers: were they right? · 1:20 (running 7:10)

Thanks, Dakota.

Passing the checks tells you the sources are real. It doesn't tell you the answer is right. So we judged answers by hand.

We drew a random sample from the answers behind our test results, hid which system wrote each one, and judged 25 of them. The rule is strict: an answer counts as correct only if every claim in it is supported by a source it cites.

*(Point to the left card.)* Of the 20 answers that cited retrieved passages, 19 were correct. The twentieth was partly supported.

*(Point to the right card.)* Of the 5 written with no sources, none was correct. Each made claims no source backed.

*(Point to the right-hand strip.)* So grounding held up when we checked it by hand. But 25 answers over nine setups is one to five each. That's not enough to say which model or retriever is best, so we won't rank them on correctness.

*(Click.)*

### Slide 8 · What the checks can't see · 1:10 (running 8:20)

This is the finding we didn't expect.

One question asks whether courts have to defer to a federal agency's reading of an unclear statute. Both models answered with Chevron deference. They cited a real passage, it was really retrieved, and the answer passed every check.

*(Pause. Point to the red text.)* But Loper Bright overruled Chevron in 2024. And our database ended in 2016.

So the checks guarantee a source is real and was retrieved. They can't tell you it's still good law.

*(Point to the small line at the bottom.)* So we fixed it. We added 529 Supreme Court opinions from 2018 through 2026, and a list of 293 overruled cases. The system now blocks any answer that rests on one of them, and this Chevron answer is now blocked, with Loper Bright named as the reason. It blocked three other answers too. One of those was too strict: it blocked a case that was only partly overruled.

*(Click.)*

### Slide 9 · What it costs to train and to run · 0:40 (running 9:00)

Quickly, on cost. Everything here is cheap.

*(Point down the table.)* The retriever trained in 24 minutes. Each Gemma version in under 40. LoRA trains just 9.1 million parameters, a 35 megabyte adapter, and every GPU session cost one to three dollars.

At run time, searching ten thousand passages takes 31 milliseconds on a laptop. Writing the answer is the slow part, about 4 seconds. And all the checks together take under a tenth of a second. Verifying an answer adds about 2 percent to the time.

*(Click.)*

### Slide 10 · Limitations · 1:00 (running 10:00)

We want to be direct about what these results can't support.

*(Gesture across the cards.)* The test set is 34 questions with one training seed. The answer key was drafted from cases the retrievers found, so it favors them; the 64 new questions drawn from random passages are meant to fix that once their answers are judged. Overruled cases are now flagged from a list, but the list blocks a whole case even when only part of it was overruled, and we're still missing opinions from mid-2016 to 2018. And with all 3.9 million passages, recall falls eightfold.

*(Point to the bottom strip.)* The biggest caveat is the judging. We judged only 25 answers by hand, one to five per setup. That's enough to show answers with sources hold up, but not to rank one system against another.

*(Click.)*

### Slide 11 · Conclusions and next steps · 0:55 (running 10:55)

Three takeaways.

*(Point to 1.)* One: retrieval was the clearest win. Training on judges' own citations raised Recall at 10 from 0.26 to 0.45 on five thousand held-out queries.

*(Point to 2.)* Two: answers with sources held up when we judged them by hand. 19 of 20 that cited retrieved passages were correct, and none of the 5 written without sources was.

*(Point to 3.)* Three: passing the checks isn't the same as being right. The checks prove a source is real and was retrieved, not that it's still good law. The Chevron answer passed every check until we added a list of overruled cases.

Next steps: judge more answers by hand so the systems can be compared, and build a check that reads the question and the passage together.

Thank you. We're happy to take questions.

---

## Quick reference: likely questions

- **Why not just use a bigger model?** Bigger models still invent citations. Commercial tools built on retrieval still hallucinate 17 to 33 percent of the time. The checks give a guarantee no model size gives.
- **How did you judge answers?** By hand, from a random sample, blind to which system wrote each answer, with one strict rule: every claim must be supported by a source the answer cites. We count 25 answers.
- **Why only 25?** Judging means reading every cited passage, about a minute an answer. We'd rather report 25 we checked properly than a bigger number we didn't.
- **Which model was best?** We can't say from 25 judged answers. Retrieval is the one comparison we can make, because Recall@10 is measured automatically on 5,000 queries.
- **Did you try smaller models or more fine-tuning?** Yes, we trained several versions and smaller students, but we haven't judged enough of their answers by hand to report how often they're right.
- **Does the overruled check catch everything?** Only cases on its list of 293, and it's strict: it blocks a whole case even if only part of it was overruled.
