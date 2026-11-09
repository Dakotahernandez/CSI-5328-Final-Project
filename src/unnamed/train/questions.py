"""Write a plain-language question for each CLERC training example.

Gemma is tested on short plain questions, but CLERC's context is a long stretch of an
opinion cut off mid-sentence. Trained on that, Gemma learned to write as if continuing
an opinion: answers start without a citation and usually cite only halfway through, so
a short answer to a short question often cited nothing and was blocked. So base Gemma
writes the question each training paragraph answers, and training uses that instead.
These questions are model-written (synthetic); only the answers are real court text.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from unnamed.verify.checks import reporter_keys

QUESTION_PROMPT = """Below is a paragraph from a U.S. court opinion.
Write one question a non-lawyer might ask that this paragraph answers.
Use plain language and fewer than 25 words. Don't name any case, court, party, or citation.
Reply with only the question.

Paragraph:
{paragraph}"""

_PREFIX = re.compile(r"^(?:\*\*)?(?:question|q)\s*[:.-]\s*", re.IGNORECASE)


def clean_question(text: str) -> str | None:
    """The question from Gemma's reply, or None if it isn't a usable one."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return None
    question = _PREFIX.sub("", lines[0]).strip().strip("*\"'“”").strip()
    words = len(question.split())
    if not question.endswith("?") or not 4 <= words <= 40:
        return None
    # A question naming a case or citation would give away which source to use.
    if " v. " in question or reporter_keys([question]):
        return None
    return question


def read_questions(path: Path) -> dict[int, str]:
    """Row index to question, for rows that got a usable one."""
    if not path.exists():
        return {}
    questions: dict[int, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("question"):
                questions[record["index"]] = record["question"]
    return questions


def write_questions(
    rows_path: Path,
    out_path: Path,
    generate_many: Callable[[list[str]], list[str]],
    *,
    paragraph_chars: int,
    batch_size: int,
    on_progress: Callable[[int, int], None] = lambda _done, _total: None,
) -> dict[str, int]:
    """Ask for a question per row, in batches. A stopped run picks up where it left off."""
    with rows_path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    done: set[int] = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8") as handle:
            done = {json.loads(line)["index"] for line in handle}
    todo = [index for index in range(len(rows)) if index not in done]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as out:
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            prompts = [
                QUESTION_PROMPT.format(paragraph=rows[i]["gold_text"][:paragraph_chars])
                for i in batch
            ]
            for index, reply in zip(batch, generate_many(prompts), strict=True):
                record: dict[str, Any] = {
                    "index": index,
                    "docid": rows[index].get("docid"),
                    "question": clean_question(reply),
                    "reply": reply[:300],
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            on_progress(len(done) + start + len(batch), len(rows))
    usable = len(read_questions(out_path))
    return {"rows": len(rows), "usable_questions": usable, "rejected": len(rows) - usable}
