# Final presentation

The slides are a private Claude artifact, drafted on 2026-11-09 from
`docs/report/report.md`:

https://claude.ai/artifact/CMsikjbDbZL9YdRD294KTm

It is private until shared from the page's Share menu. The same menu exports it as
PowerPoint or PDF; save the exported file in this folder before presenting.

## Slides

1. Cover
2. The problem: invented citations
3. The system: find, answer, check
4. Data and test questions
5. Retrieval results
6. What training Gemma taught us
7. The source checks
8. Answer results on the test questions
9. What the automatic measures show
10. Judged answers: were they right? (v3 against v4 added 2026-11-14)
11. Harder refusal tests
12. What the checks can't see (outdated law)
13. A trained check for what the rules miss (added 2026-11-14)
14. Where there is room, training pays: smaller models distilled from E4B (added
    2026-11-18)
15. What it costs to train and to run (added 2026-11-18)
16. Limitations
17. Conclusions and next steps

Each slide has speaker notes.

## Against the grading rubric

The presentation is scored 1–4 on four things. Where each is covered:

| Rubric item | Slides |
|---|---|
| Background introduction | 2 (the problem, and why RAG and RAFT alone fall short), 4 (data) |
| Technical presentation: novelty, depth, clarity | 3 (the system, with what's new), 5–7 (retriever, answer model, checks), 13 (trained check), 14 (distilling into smaller models) |
| Experiments: effectiveness | 8–14 |
| Experiments: efficiency | 14 (student size and speed), 15 (training time, answer time, cost, adapter size) |
| Overall | 16–17, and keeping to time |

## Still to fill in

- Slide 10: `κ = [__]`, our own agreement with the AI judge on a sample
  (`docs/report/judging_notes.md` has the commands). Its notes and slide 16's notes
  carry a bracketed reminder too.
- Slides 10 and 16 say plainly that an AI model judged the answers. Keep that.
- The answer time on slide 15 (about 4 seconds) is estimated from the evaluation runs,
  including model loading; the search and check times were measured on a MacBook.
- Every number comes from `docs/report/results.md`. If a run is repeated, update the
  slides to match.
