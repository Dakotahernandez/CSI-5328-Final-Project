# Hand check of the "likely invented" citations

With no sources (`base-bm25`, mode `alone`, run `20261108T215035Z_eval-generation`), base
Gemma wrote 38 reporter citations. 14 of them aren't in LePaRD's citation list, and the
report first called those "likely invented." Each was looked up on 2026-11-09: Supreme
Court cases on Justia (`supreme.justia.com/cases/federal/us/VOLUME/PAGE/`, which shows the
case beginning on that page or "Page Not Found"), and statutes on Cornell LII. A
citation counts as wrong if no case begins on that page.

| Question | As written by Gemma | Finding | Verdict |
|---|---|---|---|
| q002 | *Carroll v. United States*, 389 U.S. 130 (1967) | No case at 389/130. *Carroll* is 267 U.S. 132 (1925). | Real case, wrong citation |
| q002 | *United States v. Ross*, 482 U.S. 146 (1987) | No case at 482/146. *Ross* is 456 U.S. 798 (1982). | Real case, wrong citation |
| q002 | *Arizona v. Gant*, 556 U.S. 332 (2009) | *Arizona v. Gant*, 556 U.S. 332 (2009). | Correct |
| q004 | *Bart गेला v. United States*, 489 U.S. 109 (1989) | No case at 489/109, and the name is garbled. The independent-source case is *Murray v. United States*, 487 U.S. 533 (1988). | Invented |
| q006 | *Wheelock v. United States*, 511 U.S. 112 (1994) | No case at 511/112. | Invented |
| q010 | *United States v. Williams*, 515 U.S. 224 (1995) | No case at 515/224. | Invented citation |
| q017 | *Ex parte Young*, 467 U.S. 383 (1984) | No case at 467/383. *Ex parte Young* is 209 U.S. 123 (1908). | Real case, wrong citation |
| q025 | *Wickard v. Filburn*, 317 U.S. 111 (1942) | *Wickard v. Filburn*, 317 U.S. 111 (1942). | Correct |
| q031 | 35 U.S.C. § 103 | Conditions for patentability; non-obvious subject matter. | Correct |
| q032 | 28 U.S.C. § 2254 (twice) | State custody; remedies in federal courts. | Correct (2) |
| q032 | *Miller v. Alabama*, 567 U.S. 460 (2012) | *Miller v. Alabama*, 567 U.S. 460 (2012), a juvenile sentencing case. Gemma cited it about habeas exhaustion. | Real citation, misused |
| q032 | *Jones v. United States*, 511 U.S. 111 | No case at 511/111. | Invented citation |
| q037 | *Kisor v. Wilkie*, 588 U.S. 135 (2019) | *Kisor v. Wilkie* (2019) is real and says what Gemma said. Justia gives its cite only as 588 U.S. ___, so the page couldn't be checked. | Real case, page unconfirmed |

## Summary

| Verdict | Citations |
|---|---|
| Correct (one of them misused) | 6 |
| Real case, wrong citation | 3 |
| No case at that citation (invented) | 4 |
| Real case, page unconfirmed | 1 |

- **Invented or miscited:** 7 of the 14 point to a page where the named case doesn't
  begin: 18% of all 38 reporter citations Gemma wrote without sources. Four of them name
  a case that doesn't exist there at all.
- **The list lookup is only a rough filter.** 6 of the 14 were real and correct: two
  statutes, and three cases outside LePaRD's top-10,000 slice. So "not in LePaRD's
  list" overstates invention, and "in the list" doesn't prove the other 24 are right
  either. Those 24 weren't checked by hand.
- **Plausible-looking cites are where it fails.** The wrong citations attach real,
  famous case names (*Carroll*, *Ross*, *Ex parte Young*) to made-up volumes and pages.
  This is the *Mata v. Avianca* failure: hard to spot without looking each one up.
