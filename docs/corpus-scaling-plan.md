# Plan: test the retriever on a bigger case database

Written 2026-11-28. **Done 2026-11-30**; results in report §4.1 ("At full scale") and
`docs/training-log.md` ("Retrieval at full scale"). There is no live demo in the
presentation, so this plan only adds a measured result; it doesn't build a bigger
database for the GUI.

## The question

All our results use LePaRD's 10,000 most-cited passages. A real system would search
millions. **How much does the trained retriever's Recall@10 drop as the database grows?**

This uses the proposal's own retrieval metric (Recall@10) and the same 5,000 held-out test
queries, so it fits the approved proposal. It does not touch the answer, judging or check
results, so nothing else has to be rerun or rejudged.

## What we measure

| Passages | Contents |
|---|---|
| 10,000 | Today's database (should reproduce 0.451 for BGE, 0.262 for BM25) |
| 100,000 | The 10,000 plus the next most-cited passages |
| 1,000,000 | Same, larger |
| 3,972,431 | All of LePaRD (if time allows) |

- **Retrievers:** trained BGE (`artifacts/models/retriever_bge_hn`), the first trained
  MiniLM, and BM25 at 10k and 100k (pure-Python BM25 won't scale further; skip it above
  that unless we add `bm25s`).
- **Queries:** `data/processed/retriever/test.jsonl`, 5,000 pairs. Every gold passage is
  one of the 10,000, so it stays in every larger set; only the competition grows.
- **Added passages = most-cited, not random.** Popular passages are the hardest
  distractors and the realistic case. Citation counts come from LePaRD's
  `all_data.csv.gz` (4.0 GB), downloaded on the pod, not at the airport. If that fails,
  fall back to a random sample from `data/raw/lepard/passage_dict.json` (already local)
  and say so: random passages are easier distractors.

## Steps

### 1. Code: done 2026-11-28

`scripts/retrieval_scale.py` (logic in `src/unnamed/eval/scale.py`, tests in
`tests/test_scale.py`), `scripts/pod_scale.sh`, and a `scale` mode for
`scripts/pod_prepare.sh` that skips the Gemma download. Mac dry run (500 local test
queries, trained MiniLM, random added passages): Recall@10 0.354 at 10k, the same as
`unnamed eval retrieval` on those queries, and 0.322 at 20k; BM25 0.250 at 10k, also the
same. The dry run's records were moved out of `artifacts/runs/`.

What was planned:

- [x] `scripts/retrieval_scale.py`:
  - builds each passage set: the 10,000 current ids, then the top-N other passage ids by
    citation count, reading text from `passage_dict.json` (3.97M passages, about 39 words
    each);
  - encodes passages in batches on the GPU, saving fp16 vectors to disk (1M ≈ 1.5 GB;
    4M ≈ 6 GB);
  - scores the 5,000 queries against each set in blocks with torch (no FAISS needed for
    an offline test), keeping the top 10;
  - reuses `unnamed.eval.retrieval.recall_at_k` and writes a run record with
    `unnamed.runs.save_run`;
  - takes `--sizes 10000,100000,1000000` and `--counts all_data.csv.gz | --random`.
- [x] Test in `tests/`: the gold 10,000 are always included, there are no duplicates, the
  same seed gives the same set, and the 10k size uses exactly today's passages.
- [x] Dry run on the Mac at 10k and 20k with MiniLM to check the 10k number matches the
  report (0.361 for trained MiniLM).
- [x] `pytest -q` and `ruff check` pass.

### 2. One pod run: done Nov 30 (about $2; BM25 moved to the Mac, see the training log)

- [ ] A40 or A100. From the Mac: `scripts/pod_sync.sh HOST PORT scale` (no HF token
  needed; LePaRD is public). Keep the Mac awake and plugged in.
- [ ] The `scale` mode downloads `passage_dict.json` and `all_data.csv.gz` on the pod and
  writes the 5,000 test pairs; `pod_sync.sh` sends the code and the trained retrievers.
- [ ] On the pod: `nohup bash scripts/pod_scale.sh > logs/scale.log 2>&1 &`.
- [ ] It runs 10k → 100k → 1M → 4M in one go and writes one run record at the end; copy
  it back (`artifacts/runs/*eval-retrieval-scale.json`).
- [ ] Check the 10k numbers match the report, then terminate the pod.

Rough time on the GPU (estimates): encoding 1M passages with BGE base takes 5–10 minutes,
all 4M about 30; scoring takes seconds.

### 3. Write it up: done Nov 30 (report, brief, FOR_JOSH, training log)

- [ ] Report §4.1 (retrieval): a small table (passages × retriever → Recall@10) and two
  sentences on what it means. The headline 0.451 stays, labeled "on 10,000 passages".
- [ ] Slide 5: one line or a small inset, e.g. "At 1M passages: 0.xx." Update
  `docs/presentation/ppt_brief.md` slide 5 the same way.
- [ ] `docs/training-log.md`, `FOR_JOSH.md` §5 and §8 (a likely question: "does it
  scale?").
- [ ] `scripts/report_tables.py` if the table goes into `results.md`.

## Timeline

| When | What |
|---|---|
| Sat Nov 29 | Code and Mac dry run |
| Sun Nov 30 | Pod run (about 1 hour), terminate |
| Mon Dec 1 | Report, slides, FOR_JOSH |
| Dec 2–9 | Presentation week; this is done before it |

If it slips past Dec 1, drop it and keep it as future work. Nothing else depends on it.

## How to read the result

- **Recall@10 will drop.** That is expected and still a finding: it says how much of the
  0.451 comes from searching a small, hand-picked set.
- **If BGE stays well above BM25 at 1M,** the "retrieval was the clearest win" takeaway
  holds at realistic size. If the gap closes, say so plainly on slide 5 and in the
  limitations.

## Not doing (and why)

- **Rerunning the answer tests on a bigger database.** It would change every judged
  number and the answer key, with no time to rejudge.
- **Adding post-2016 law (CourtListener).** It fixes the *Chevron*/*Loper Bright* problem
  only for a demo, and there is no demo. Keep it as future work on slide 17: newer cases,
  plus a record of which cases were overruled.
- **A FAISS index or a faster BM25 in the app.** Only needed to serve millions of
  passages live; not needed for an offline Recall@10 test.
