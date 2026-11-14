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
14. Limitations
15. Conclusions and next steps

Each slide has speaker notes.

## Still to fill in

- Slide 10: `κ = [__]`, our own agreement with the AI judge on a sample
  (`docs/report/judging_notes.md` has the commands). Its notes and slide 13's notes
  carry a bracketed reminder too (slide 14's now).
- Slides 10 and 14 say plainly that an AI model judged the answers. Keep that.
- Every number comes from `docs/report/results.md`. If a run is repeated, update the
  slides to match.
