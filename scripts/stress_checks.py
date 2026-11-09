"""Stress-test the citation and quote checks on real passages from the database.

Usage: python scripts/stress_checks.py [--trials 3000] [--seed 42]

Each trial takes 10 random passages as "retrieved" and builds answers that cite them.
Some should be caught: a citation, case name or quote that isn't in those passages,
written in each form the checks know (full citation, short form "384 U.S. at 444",
"X v. Y", "X v Y", "In re X"). Others should pass: true quotes, true short forms, and
the passage text itself. A fake drawn from a real case that happens to be named in a
retrieved passage is real support, so those trials are counted apart, not as misses.

Writes the counts as a run record, so the report can cite it.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter

from unnamed import db
from unnamed.config import load_config
from unnamed.rag.results import SearchResult, build_results
from unnamed.runs import save_run
from unnamed.verify.checks import _words, check_answer

SHOULD_CATCH = (
    "invented full citation",
    "invented short form",
    "invented case name",
    "unretrieved case name",
    "unretrieved case name, no period",
    "unretrieved In re / Ex parte case",
    "unretrieved citation",
    "quote with one word changed",
    "no citation",
)
SHOULD_PASS = ("true quote", "true quote with ellipsis", "true short form", "passage text")


def _short_form(cite: str, pin: int) -> str | None:
    match = re.match(r"^(\d+)\s+(.+?)\s+(\d+)$", cite)
    return f"{match[1]} {match[2]} at {pin}" if match else None


def _quote(text: str, rng: random.Random, words: int = 8) -> str | None:
    """A run of consecutive plain words from the passage, so it really is in it."""
    span = text.split()
    if len(span) <= words:
        return None
    start = rng.randrange(len(span) - words)
    for i in [*range(start, len(span) - words), *range(start)]:
        piece = span[i : i + words]
        if all(re.fullmatch(r"[A-Za-z]+", w) for w in piece):
            return " ".join(piece)
    return None


def run(trials: int, seed: int) -> dict[str, dict[str, int]]:
    cfg = load_config()
    rng = random.Random(seed)
    tally: dict[str, Counter[str]] = {name: Counter() for name in SHOULD_CATCH + SHOULD_PASS}
    pattern = cfg.verify.citation_markers.pattern
    with db.session(cfg.paths.database, read_only=True) as conn:
        ids = [row[0] for row in conn.execute("SELECT chunk_id FROM chunks ORDER BY chunk_id")]
        cases = conn.execute(
            "SELECT case_name, reporter_cite FROM cases WHERE case_name IS NOT NULL"
        ).fetchall()
        # Parties written the usual way, so the fake is a fair test: "Ashcroft v. Iqbal",
        # not "391 v. Terry" or "Cohen v. de Lara" cut down to "Cohen v. de".
        two_party = [
            (n, c)
            for n, c in cases
            if c and re.match(r"^(?:.*\s)?[A-Z][a-z]{3,},?\s+v\.\s+[A-Z][a-z]{3,}\b", n)
        ]
        one_party = [n for n, _ in cases if re.match(r"^(In re|Ex parte)\s+[A-Z]", n)]

        for _ in range(trials):
            results: list[SearchResult] = build_results(
                conn, [(pid, 1.0) for pid in rng.sample(ids, 10)]
            )
            marker = f"[{results[0].passage_id}]"
            text = " ".join(
                part for r in results for part in (r.text, r.case.case_name or "",
                                                   r.case.reporter_cite or "")
            )
            words = _words(text)
            retrieved_cites = {r.case.reporter_cite for r in results}

            def score(
                kind: str, answer: str, real_support: bool = False, results=results
            ) -> None:
                passed = check_answer(answer, results, pattern).passed
                if kind in SHOULD_CATCH:
                    if not passed:
                        tally[kind]["caught"] += 1
                    elif real_support:
                        tally[kind]["passed, really in the sources"] += 1
                    else:
                        tally[kind]["missed"] += 1
                else:
                    tally[kind]["passed" if passed else "rejected"] += 1

            volume, page = rng.randrange(600, 999), rng.randrange(1, 999)
            score("invented full citation", f"The rule applies. {volume} U.S. {page} {marker}.")
            score("invented short form", f"It applies. Smith, {volume} U.S. at {page} {marker}.")
            score("invented case name", f"See Qzxlwick v. Vorpenstadt {marker}.")

            name, cite = rng.choice(two_party)
            first, second = re.split(r"\sv\.\s", name, maxsplit=1)
            first, second = first.split()[-1].strip(","), second.split()[0].strip(",")
            in_text = _words(f"{first} v {second}") in words
            score("unretrieved case name", f"See {first} v. {second} {marker}.", in_text)
            score("unretrieved case name, no period", f"See {first} v {second} {marker}.", in_text)
            in_cites = cite in retrieved_cites or _words(cite) in words
            score("unretrieved citation", f"See {cite} {marker}.", in_cites)

            party = rng.choice(one_party)
            prefix, rest = re.match(r"^(In re|Ex parte)\s+(\S+)", party).groups()
            rest = rest.strip(",")
            score(
                "unretrieved In re / Ex parte case",
                f"See {prefix} {rest} {marker}.",
                _words(f"{prefix} {rest}") in words,
            )

            source = results[0]
            quote = _quote(source.text, rng)
            if quote:
                score("true quote", f"The court said “{quote}” {marker}.")
                half = quote.split()
                score(
                    "true quote with ellipsis",
                    f"The court said “{' '.join(half[:3])} ... {' '.join(half[-3:])}” {marker}.",
                )
                changed = half.copy()
                changed[len(changed) // 2] = "zebra"
                score("quote with one word changed", f"It said “{' '.join(changed)}” {marker}.")
            score("no citation", "The rule applies to every case without exception.")
            if source.case.reporter_cite:
                short = _short_form(source.case.reporter_cite, rng.randrange(1, 999))
                if short:
                    score("true short form", f"See {short} {marker}.")
            score("passage text", f"{source.text} {marker}")
    return {name: dict(counts) for name, counts in tally.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    counts = run(args.trials, args.seed)
    for name, result in counts.items():
        total = sum(result.values())
        print(f"{name:36} {total:5}  " + ", ".join(f"{k} {v}" for k, v in sorted(result.items())))
    record = save_run(load_config(), "stress checks", {"trials": args.trials, "counts": counts})
    print(f"Run record: {record}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
