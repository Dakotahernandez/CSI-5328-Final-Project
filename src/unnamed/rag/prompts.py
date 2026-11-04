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

# The baseline with no retrieval: nothing to cite, so it answers from memory.
NO_SOURCES_PROMPT = """Answer this legal question. Cite the cases you rely on.

Legal question:
{question}"""


def format_source(source: SearchResult) -> str:
    heading = ", ".join(filter(None, (source.case.case_name, source.case.reporter_cite)))
    if heading:
        return f"[{source.passage_id}] {heading}\n{source.text}"
    return f"[{source.passage_id}] {source.text}"


def build_prompt(question: str, sources: list[SearchResult], refusal: str) -> str:
    return PROMPT.format(
        refusal=refusal,
        sources="\n\n".join(format_source(source) for source in sources),
        context=question,
    )
