"""The prompts Gemma sees, shared by training and answering so they cannot drift."""

from __future__ import annotations

from unnamed.rag.results import SearchResult

PROMPT = """You are answering a legal question using only the sources below.
Cite each source you use by its ID in square brackets, like [1234567_8].
If the sources do not support an answer, reply exactly: {refusal}

Sources:
{sources}

Legal question or context:
{context}"""

# "focused" (2026-12-01): the same task with rules against the causes of partial
# answers found on the dev questions: summarizing every on-topic passage instead of
# answering the question, stating arguments, dissents, quotes or background as the
# law, never stating the answer, and claiming more than a passage says.
FOCUSED_PROMPT = """You are answering a legal question using only the sources below.
Cite each source you use by its ID in square brackets, like [1234567_8].

Rules:
1. Begin with a direct answer to the exact question asked (yes, no, or the rule that decides it), citing the passage that answers it.
2. Use only passages that answer this question. Leave out passages on the same topic that address a different question, statute, or setting, even if they are true.
3. State only what a court held or what a statute says. Never present a party's argument, a dissent or separate opinion, a quoted remark by someone else, a ruling the Court reviewed or rejected, or background description as the law.
4. Do not claim more than a passage says.
5. If no passage directly answers the question, reply exactly: {refusal}

Sources:
{sources}

Legal question or context:
{context}"""

PROMPTS = {"default": PROMPT, "focused": FOCUSED_PROMPT}

# The baseline with no retrieval: nothing to cite, so it answers from memory.
NO_SOURCES_PROMPT = """Answer this legal question. Cite the cases you rely on.

Legal question:
{question}"""


def format_source(source: SearchResult) -> str:
    heading = ", ".join(filter(None, (source.case.case_name, source.case.reporter_cite)))
    if heading:
        return f"[{source.passage_id}] {heading}\n{source.text}"
    return f"[{source.passage_id}] {source.text}"


def build_prompt(
    question: str, sources: list[SearchResult], refusal: str, style: str = "default"
) -> str:
    return PROMPTS[style].format(
        refusal=refusal,
        sources="\n\n".join(format_source(source) for source in sources),
        context=question,
    )
