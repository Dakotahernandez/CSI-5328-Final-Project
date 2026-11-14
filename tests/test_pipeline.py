"""The answer pipeline, with a stand-in for the model."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from unnamed.config import load_config
from unnamed.rag.generate import GeneratorError, ServerGenerator, build_generator
from unnamed.rag.pipeline import answer_question
from unnamed.rag.prompts import build_prompt, format_source
from unnamed.rag.results import CaseSummary, SearchResult

CFG = load_config()
PATTERN = CFG.verify.citation_markers.pattern
REFUSAL = CFG.train.generator.refusal


def _source():
    return SearchResult(
        rank=1, score=1.0, passage_id="100_3", text="Hearsay is an out of court statement.",
        char_start=None, char_end=None,
        case=CaseSummary(
            case_id="1", case_name="A v. B", reporter_cite="9 U.S. 1",
            court=None, decision_date=None,
        ),
    )


class Model:
    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.reply


def _ask(reply, retrieve=lambda _q: [_source()], **kwargs):
    model = Model(reply)
    result = answer_question(
        "What is hearsay?", model, retrieve, refusal=REFUSAL, marker_pattern=PATTERN, **kwargs
    )
    return result, model


def test_supported_answer_is_shown():
    result, model = _ask("It is an out of court statement [100_3].")
    assert result.status == "answered"
    assert result.answer == "It is an out of court statement [100_3]."
    assert "[100_3] A v. B, 9 U.S. 1" in model.prompts[0]
    assert "What is hearsay?" in model.prompts[0]


def test_fake_citation_is_blocked_and_never_shown():
    result, _ = _ask("See Smith v. Jones, 123 F.3d 456 [100_3].")
    assert result.status == "blocked"
    assert result.answer is None
    assert result.raw_answer.startswith("See Smith")
    assert {problem.kind for problem in result.problems} >= {"reporter", "case_name"}


def test_model_refusal_is_a_refusal_even_with_extra_words():
    result, _ = _ask(f"{REFUSAL} But perhaps try elsewhere.")
    assert result.status == "refused"
    assert result.answer == REFUSAL


def test_nothing_found_refuses_without_calling_the_model():
    result, model = _ask("anything", retrieve=lambda _q: [])
    assert result.status == "refused"
    assert model.prompts == []


def test_standard_rag_baseline_shows_fake_citation_but_counts_it():
    result, _ = _ask("See Smith v. Jones, 123 F.3d 456 [100_3].", use_checks=False)
    assert result.status == "answered"
    assert result.answer is not None
    assert "reporter" in {problem.kind for problem in result.problems}


def test_no_retrieval_baseline_has_no_sources_and_counts_citations():
    result, model = _ask("See Smith v. Jones, 123 F.3d 456.", retrieve=None, use_checks=False)
    assert result.status == "answered"
    assert result.sources == []
    assert "Sources:" not in model.prompts[0]
    assert result.citations == 2


def test_training_and_answering_share_one_source_format():
    prompt = build_prompt("Question?", [_source()], REFUSAL)
    assert format_source(_source()) in prompt
    assert REFUSAL in prompt


class _Handler(BaseHTTPRequestHandler):
    replies = []
    requests = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append((self.path, body))
        status, payload = type(self).replies.pop(0)
        self.send_response(status)
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args):
        pass


@pytest.fixture
def server():
    _Handler.replies, _Handler.requests = [], []
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def _server_generator(url):
    return ServerGenerator(CFG.generation.model_copy(update={"server_url": url}))


def test_server_generator_sends_settings_and_reads_the_reply(server):
    reply = {"choices": [{"message": {"content": " An answer. "}}]}
    _Handler.replies.append((200, json.dumps(reply).encode()))
    assert _server_generator(server).generate("Prompt") == "An answer."
    path, body = _Handler.requests[0]
    assert path == "/v1/chat/completions"
    assert body["messages"] == [{"role": "user", "content": "Prompt"}]
    assert body["max_tokens"] == CFG.generation.max_new_tokens


@pytest.mark.parametrize(
    ("status", "payload"),
    [(500, b"broken"), (200, b"not json"), (200, b"{}"),
     (200, b'{"choices":[{"message":{"content":"  "}}]}')],
)
def test_server_failures_raise_a_clear_error(server, status, payload):
    _Handler.replies.append((status, payload))
    with pytest.raises(GeneratorError):
        _server_generator(server).generate("Prompt")


def test_unreachable_server_raises_a_clear_error():
    with pytest.raises(GeneratorError, match="127.0.0.1:9"):
        _server_generator("http://127.0.0.1:9").generate("Prompt")


def test_no_backend_means_no_generator():
    assert CFG.generation.backend == "none"
    assert build_generator(CFG) is None


def test_reworded_refusal_is_still_a_refusal():
    result, _ = _ask("The sources do not support a definition of hearsay.")
    assert result.status == "refused"
    assert result.answer == REFUSAL


def test_refusal_after_a_lead_in_is_a_refusal():
    result, _ = _ask(f"Based on the sources provided, {REFUSAL.lower()}")
    assert result.status == "refused"


def test_refusal_with_a_reworded_start_is_a_refusal():
    # Base Gemma on an in-domain question (u007): counted as an answer before the fix.
    result, _ = _ask(
        "The provided sources do not support an answer to whether Congress can ban an app."
    )
    assert result.status == "refused"
    assert result.answer == REFUSAL


def test_trained_check_blocks_an_answer_the_rules_passed():
    seen = []

    def supported(question, answer, sources):
        seen.append((question, answer, [source.passage_id for source in sources]))
        return False

    result, _ = _ask("It is an out of court statement [100_3].", supported=supported)
    assert result.status == "blocked" and result.answer is None
    assert [problem.kind for problem in result.problems] == ["unsupported"]
    assert seen == [("What is hearsay?", "It is an out of court statement [100_3].", ["100_3"])]


def test_trained_check_is_not_asked_about_refusals_or_rule_failures():
    def never(*_args):
        raise AssertionError("the trained check should not have run")

    assert _ask(REFUSAL, supported=never)[0].status == "refused"
    assert _ask("It is an out of court statement.", supported=never)[0].status == "blocked"
    kept, _ = _ask("It is an out of court statement [100_3].", supported=lambda *_: True)
    assert kept.status == "answered"
    off, _ = _ask(
        "It is an out of court statement [100_3].", supported=never, use_checks=False
    )
    assert off.status == "answered"


def test_newest_source_year_is_the_latest_dated_source():
    def dated(passage_id, date):
        source = _source()
        return source.model_copy(
            update={
                "passage_id": passage_id,
                "case": source.case.model_copy(update={"decision_date": date}),
            }
        )

    sources = [dated("100_3", "1984-06-25"), dated("100_4", "1871-12"), dated("100_5", None)]
    result, _ = _ask("It is an out of court statement [100_3].", retrieve=lambda _q: sources)
    assert result.newest_source_year == 1984
    assert result.model_dump()["newest_source_year"] == 1984


def test_newest_source_year_is_none_without_dates():
    result, _ = _ask("It is an out of court statement [100_3].")
    assert result.newest_source_year is None


def test_answer_that_cites_and_notes_a_gap_is_an_answer():
    result, _ = _ask(
        f"It is an out of court statement [100_3]. {REFUSAL[:-len(' an answer.')]} more."
    )
    assert result.status == "answered"
