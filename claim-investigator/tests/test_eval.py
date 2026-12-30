import sqlite3
from types import SimpleNamespace

import pytest

import run_eval
from investigator.chunking import Chunk
from run_eval import cited_chunks, clause_precision, judge_faithfulness, parse_score


@pytest.mark.parametrize("text, score", [
    ("4", 4), (" 5\n", 5), ("**3**", 3), ("4/5", 4), ("2.", 2),
    ("0", None), ("6", None), ("", None), ("Clause 4 is relevant, so 2", 2),
    ("<thought>perhaps 4 here</thought>", 4), ("<thought>4 or 5?</thought>3", 3), ("I would rate this a 3.", 3),
    ("I give it 3 out of 5.", 3), ("2 on a scale of 1-5", 2)])
def test_the_last_digit_is_the_score(text, score):
    assert parse_score(text) == score


def test_clause_numbers_must_match_whole():
    assert clause_precision("Under 4.2 and 4.23", ["4.23 Outpatient", "14.2 Other", "4.2.1 Sub"]) == 0.5
    assert clause_precision("Clause 4.2 applies.", ["see clause 4.2."]) == 1
    assert clause_precision("No clause is named", ["4.2"]) is None


def test_cited_chunks_can_come_from_policy_or_rules(monkeypatch):
    policy, rule = Chunk("p#0", "p", 1, "a"), Chunk("r#0", "r", 1, "b")
    monkeypatch.setattr(run_eval, "rules_search", lambda: SimpleNamespace(chunks=[rule]))
    assert cited_chunks(["r#0", "p#0"], [policy]) == [rule, policy]
    with pytest.raises(KeyError):
        cited_chunks(["p#7"], [policy])


class FakeJudge:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def ask(self, system, user):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(text=reply)


def test_judge_resumes_and_rescores_only_what_changed():
    conn = sqlite3.connect(":memory:")
    assert judge_faithfulness({"a": "x", "b": "y"}, conn, FakeJudge("4", "not sure")) == {"a": 4}
    judge = FakeJudge("2")
    assert judge_faithfulness({"a": "x", "b": "y"}, conn, judge) == {"a": 4, "b": 2}
    assert judge.calls == 1
    assert judge_faithfulness({"a": "changed", "b": "y"}, conn, None) == {"b": 2}
    assert judge_faithfulness({"a": "changed", "b": "y"}, conn, FakeJudge("1")) == {"a": 1, "b": 2}


def test_judge_stops_after_repeated_errors():
    judge = FakeJudge(*[RuntimeError("401")] * 5)
    assert judge_faithfulness({c: c for c in "abcde"}, sqlite3.connect(":memory:"), judge) == {}
    assert judge.calls == run_eval.MAX_FAILURES


def test_answers_saved_before_searches_were_kept_can_still_be_read(tmp_path, monkeypatch):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE results (case_id, verdict, reason, citations)")
        conn.execute("INSERT INTO results VALUES ('a', 'justified', 'x', '[]')")
    monkeypatch.setattr(run_eval, "AGENT_DB", path)
    assert run_eval.load_answers()["a"]["searches"] is None
