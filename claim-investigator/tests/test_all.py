import pytest
import requests

from investigator import config
from investigator.chunking import Chunk, clause_chunks, fixed_chunks
from investigator.detect import detect_policy
from investigator.llm import LLM
from investigator.parallel import run_all
from investigator.plain_rag import answer_case, parse_answer
from investigator.scoring import clause_found, most_common_guess, outcome_match, recall_at_k
from investigator.search import HybridSearch, KeywordSearch, VectorSearch, tokenize

CHUNKS = [
    Chunk("p#0", "p", 1, "4.1 Pre-existing diseases are excluded for 48 months"),
    Chunk("p#1", "p", 2, "4.23 Outpatient treatment is not covered"),
    Chunk("p#2", "p", 3, "Grievances may be sent to the Ombudsman"),
]


# --- chunking
def test_chunks_overlap_and_lose_no_words():
    pages = [" ".join(f"a{i}" for i in range(250)), " ".join(f"b{i}" for i in range(100))]
    chunks = fixed_chunks("doc", pages, size=200, overlap=40)
    assert chunks[0].text.split()[-40:] == chunks[1].text.split()[:40]
    assert {w for c in chunks for w in c.text.split()} == set(" ".join(pages).split())
    assert [c.page for c in chunks] == [1, 1]


def test_chunks_of_empty_document():
    assert fixed_chunks("doc", ["", ""]) == []


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        fixed_chunks("doc", ["a b"], size=10, overlap=10)


def test_clause_chunks_start_at_clauses_and_lose_no_words():
    pages = ["4.1 " + "a " * 50 + "\n4.2 " + "b " * 250, "c\n4.3 d"]
    chunks = clause_chunks("doc", pages)
    assert [c.text.split()[0] for c in chunks] == ["4.1", "4.2", "b", "4.3"]
    assert {w for c in chunks for w in c.text.split()} == set(" ".join(pages).split())


# --- search
def test_clause_numbers_stay_whole():
    assert tokenize("Clause 4.23, OPD") == ["clause", "4.23", "opd"]


def test_keyword_search_finds_the_clause_number():
    assert KeywordSearch(CHUNKS).search("rejected under clause 4.23", k=1)[0].chunk_id == "p#1"


def test_vector_search_ranks_by_similarity_and_saves_vectors(tmp_path, monkeypatch):
    import numpy as np
    monkeypatch.setattr("investigator.search.INDEX_DIR", tmp_path)
    calls = []

    class FakeModel:
        def encode(self, texts, normalize_embeddings):
            calls.append(len(texts))
            return np.array([[float("outpatient" in t.lower()), 0.1] for t in texts])

    assert VectorSearch(CHUNKS, FakeModel()).search("outpatient claim", k=1)[0].chunk_id == "p#1"
    VectorSearch(CHUNKS, FakeModel())
    assert calls == [3, 1]          # chunks were embedded once, then read from disk


def test_hybrid_search_uses_both_rankings(tmp_path, monkeypatch):
    import numpy as np
    monkeypatch.setattr("investigator.search.INDEX_DIR", tmp_path)

    class FakeModel:
        def encode(self, texts, normalize_embeddings):
            return np.array([[float("ombudsman" in t.lower() or "query" in t), 0.1] for t in texts])

    results = HybridSearch(CHUNKS, FakeModel()).search("query about 4.23 outpatient", k=3)
    assert {c.chunk_id for c in results[:2]} == {"p#1", "p#2"}


# --- model client
class FakeResponse:
    def __init__(self, status, text=""):
        self.status_code, self.text = status, text

    def json(self):
        return {"choices": [{"message": {"content": self.text}}],
                "usage": {"prompt_tokens": 9000, "completion_tokens": 20}}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def fake_llm(responses):
    now = [0.0]
    llm = LLM("m", post=lambda *a, **k: responses.pop(0), clock=lambda: now[0],
              sleep=lambda s: now.__setitem__(0, now[0] + s))
    return llm, now


def test_llm_waits_for_the_minute_limit():
    llm, now = fake_llm([FakeResponse(200, "a"), FakeResponse(200, "b")])
    long_text = "x" * 4 * 9000
    llm.ask("", long_text)
    assert now[0] == 0
    llm.ask("", long_text)          # 9,000 + 9,000 is over 15,000, so it must wait
    assert now[0] >= 60


def test_llm_retries_when_busy_then_gives_up():
    llm, _ = fake_llm([FakeResponse(429), FakeResponse(200, "ok")])
    assert llm.ask("s", "u").text == "ok"
    llm, _ = fake_llm([FakeResponse(429)] * 6)
    with pytest.raises(RuntimeError):
        llm.ask("s", "u")


def test_llm_retries_when_the_connection_fails():
    replies = [requests.ConnectionError(), FakeResponse(200, "ok")]

    def post(*args, **kwargs):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    assert LLM("m", post=post, sleep=lambda s: None).ask("s", "u").text == "ok"


def test_llm_refuses_a_prompt_that_can_never_fit():
    llm, _ = fake_llm([])
    with pytest.raises(ValueError):
        llm.ask("", "x" * 4 * (config.TOKENS_PER_MINUTE + 1))


# --- plain RAG
def test_answer_case_end_to_end():
    text = 'Here:\n```json\n{"verdict": "Justified", "reason": "OPD.", "citations": [1, 9]}\n```'
    llm, _ = fake_llm([FakeResponse(200, text)])
    answer, chunks, reply = answer_case("outpatient claim 4.23", KeywordSearch(CHUNKS), llm, k=2)
    assert answer.verdict == "justified"
    assert answer.citations == ["p#1"]      # extract 9 does not exist, so it is dropped
    assert reply.input_tokens == 9000


@pytest.mark.parametrize("text", ["no json", "{broken", '{"verdict": "maybe"}', ""])
def test_unreadable_replies_are_not_guessed(text):
    assert parse_answer(text, CHUNKS).verdict == "not enough evidence"


def test_badly_formed_citations_are_ignored():
    assert parse_answer('{"verdict": "justified", "citations": 1}', CHUNKS).citations == []


# --- running cases at the same time
@pytest.mark.parametrize("workers", [1, 4])
def test_run_all_returns_every_result_and_error(workers):
    results = {item: (result, type(error)) for item, result, error in
               run_all(lambda n: 10 // n, [0, 1, 2, 5], workers, max_failures=9)}
    assert results == {0: (None, ZeroDivisionError), 1: (10, type(None)), 2: (5, type(None)), 5: (2, type(None))}


def test_run_all_stops_after_failures_in_a_row():
    assert [item for item, _, _ in run_all(lambda n: 1 // 0, range(10))] == [0, 1, 2]


# --- finding the policy from the letter
POLICIES = [{"doc_id": d, "insurer": i, "product": p, "year": y} for d, i, p, y in [
    ("star-c-2014", "Star Health", "Star Comprehensive Insurance Policy", "2013-2014"),
    ("star-c-2015", "Star Health", "Star Comprehensive Insurance Policy", "2015-2016"),
    ("star-f", "Star Health", "Family Health Optima Insurance Plan", "2013-2014"),
    ("care", "Religare", "Care", "2013-2014"), ("nat", "National", "National Mediclaim Policy", "2013-2014")]]


@pytest.mark.parametrize("letter, doc_id", [
    ("Religare rejected my claim", "care"),                                 # its only policy
    ("Star Health, Family Health Optima", "star-f"),
    ("Star Health Comprehensive policy, 12.01.2015", "star-c-2015"),
    ("Star Health Comprehensive policy, 12.01.2014", "star-c-2014"),
    ("Star Health Comprehensive policy", None),                             # which edition?
    ("Star Health rejected my claim", None),                                # which product?
    ("Star Health and Religare", None),
    ("A national hospital", None), ("National Insurance Co. Ltd", "nat"), ("", None)])
def test_detect_policy_does_not_guess(letter, doc_id):
    assert detect_policy(letter, POLICIES) == doc_id


# --- scoring
def test_outcome_match_counts_unsure_as_a_miss():
    outcomes = {"a": "insurer", "b": "customer", "c": "partial", "d": "insurer"}
    verdicts = {"a": "justified", "b": "justified", "c": "questionable", "d": "not enough evidence"}
    assert outcome_match(verdicts, outcomes) == {
        "n": 4, "matched": 2, "match_rate": 0.5, "not_enough_evidence": 1}


def test_most_common_guess_learns_from_training_cases_only():
    result = most_common_guess({"x": "insurer", "y": "insurer", "z": "customer"}, {"a": "customer"})
    assert (result["guess"], result["matched"]) == ("justified", 0)


def test_clause_found_ignores_spacing_and_quotes():
    assert clause_found(["4.8  Convalescence, “run down” condition"], ['convalescence, "run down"'])
    assert not clause_found(["4.9 Something else"], ["convalescence"])
    assert recall_at_k([True, False]) == {"n": 2, "found": 1, "recall": 0.5}
