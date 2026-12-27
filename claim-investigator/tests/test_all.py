import pytest

from investigator import config
from investigator.chunking import Chunk, fixed_chunks
from investigator.llm import LLM
from investigator.plain_rag import answer_case, parse_answer
from investigator.scoring import clause_found, most_common_guess, outcome_match, recall_at_k
from investigator.search import KeywordSearch, VectorSearch, tokenize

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
    llm, _ = fake_llm([FakeResponse(429)] * 3)
    with pytest.raises(RuntimeError):
        llm.ask("s", "u")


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
