import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest
import tenacity
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from investigator import agent
from investigator.agent import CallMeter, investigate, make_tools
from investigator.chunking import Chunk
from investigator.llm import LLM
from investigator.search import KeywordSearch

POLICY = [
    Chunk("p#0", "p", 1, "4.1 Pre-existing diseases are excluded for 48 months"),
    Chunk("p#1", "p", 2, "4.23 Outpatient treatment is not covered"),
    Chunk("p#2", "p", 3, "Grievances may be sent to the Ombudsman"),
]
RULES = [
    Chunk("reg2016#0", "reg2016", 1, "Insurers must give reasons for rejecting a claim"),
    Chunk("reg2016#1", "reg2016", 2, "Portability of policies between insurers"),
    Chunk("reg2016#2", "reg2016", 3, "Free look period of fifteen days"),
]
FINAL = 'Thought: done\nFinal Answer: {"verdict": "Justified", "reason": "OPD.", "citations": [1, 99]}'


@pytest.fixture(autouse=True)
def small_search(monkeypatch):
    monkeypatch.setattr(agent, "TOP_K", 1)
    monkeypatch.setattr(agent, "RULES_TOP_K", 1)
    monkeypatch.setattr(agent, "LIMITER", LLM("m"))      # a fresh limit, or the tests wait for each other
    monkeypatch.setattr(agent, "rules_search", lambda year: KeywordSearch(RULES))


def step(tool, query):
    return f"Thought: look\nAction: {tool}\nAction Input: {query}"


class FakeModel(FakeListChatModel):
    prompts: list = []
    disable_streaming: bool = True      # as in make_llm

    def _call(self, messages, *args, **kwargs):
        self.prompts.append(messages[0].content)
        return super()._call(messages, *args, **kwargs)


def run(replies, chunks=POLICY):
    llm = FakeModel(responses=replies, prompts=[])
    return investigate("Outpatient {claim} rejected", chunks, llm=llm), llm.prompts


def test_agent_searches_both_sources_then_answers():
    answer, prompts = run([step("search_policy", "4.23 outpatient"), step("search_rules", "reasons rejecting"), FINAL])
    assert (answer.verdict, answer.citations) == ("justified", ["p#1"])     # 99 was never returned
    assert "[1] (p, page 2) 4.23 Outpatient" in prompts[1]
    assert "[2] (reg2016, page 1) Insurers must give reasons" in prompts[2]


def test_a_chunk_keeps_its_number():
    found, searches = [], []
    policy, rules = make_tools(POLICY, found, searches)
    first = policy.invoke("outpatient")
    rules.invoke("portability")
    assert policy.invoke("outpatient") == first
    assert [c.chunk_id for c in found] == ["p#1", "reg2016#1"]
    assert searches[1] == {"source": "rules", "query": "portability", "chunks": ["reg2016#1"]}


def test_an_answer_without_a_search_is_sent_back():
    answer, prompts = run([FINAL, step("search_policy", "4.23 outpatient"), FINAL])
    assert answer.citations == ["p#1"] and "Search before you answer" in prompts[1]
    answer, _ = run([FINAL])                                            # it never searches
    assert answer.verdict == "not enough evidence" and answer.searches == []


def test_without_a_policy_only_not_enough_evidence_is_accepted_unread():
    unsure = 'Final Answer: {"verdict": "not enough evidence", "reason": "No policy.", "citations": []}'
    answer, prompts = run([step("search_policy", "x"), unsure], chunks=[])
    assert (answer.reason, len(prompts)) == ("No policy.", 2)
    assert len(run([step("search_policy", "x"), FINAL], chunks=[])[1]) == agent.MAX_ITERATIONS     # sent back every time


def test_searches_are_returned_with_the_answer():
    answer, _ = run([step("search_policy", "4.23 outpatient"), FINAL])
    assert answer.searches == [{"source": "policy", "query": "4.23 outpatient", "chunks": ["p#1"]}]


def test_later_rules_are_left_out(monkeypatch):
    monkeypatch.undo()          # use the real rules_search
    chunks = [Chunk(f"{doc}#0", doc, 1, "text") for doc in ("reg2013", "reg2016", "clar", "mc2024")]
    monkeypatch.setattr(agent, "all_rules", lambda: chunks)
    agent.rules_search.cache_clear()
    names = {year: [c.doc_id for c in agent.rules_search(year).chunks] for year in (2015, 2017, None)}
    assert names == {2015: ["reg2013"], 2017: ["reg2013", "reg2016", "clar"],
                     None: ["reg2013", "reg2016", "clar", "mc2024"]}
    assert agent.rules_search(2012) is None
    agent.rules_search.cache_clear()


def test_agent_recovers_from_a_badly_formatted_reply():
    assert run(["I think it is fine.", step("search_policy", "outpatient"), FINAL])[0].verdict == "justified"


@pytest.mark.parametrize("call", [
    'Action: search_policy(query: "4.23 outpatient (OPD)")', "Thought: x\nAction: search_policy('4.23 outpatient (OPD)')\n",
    'Action: search_policy\nAction Input: "4.23 outpatient (OPD)"\n'])
def test_searches_can_be_written_in_other_ways(call):
    answer, prompts = run([call, FINAL])
    assert len(prompts) == 2 and answer.searches[0]["query"] == "4.23 outpatient (OPD)"


def test_running_out_of_steps_is_not_guessed():
    answer, prompts = run([step("search_policy", "outpatient")])        # the fake repeats this forever
    assert answer.verdict == "not enough evidence" and "ran out of steps" in answer.reason
    assert len(prompts) == agent.MAX_ITERATIONS


def test_case_without_a_policy_can_still_use_the_rules():
    answer, prompts = run([step("search_policy", "x"), step("search_rules", "reasons rejecting"), FINAL], chunks=[])
    assert "not available" in prompts[1]
    assert answer.citations == ["reg2016#0"]


def test_a_busy_service_is_tried_again(monkeypatch):
    """Through the real client and agent, because LangChain skips the retries if the agent streams."""
    waits, statuses = [], [503, 429, 200]
    monkeypatch.setattr(tenacity.nap.time, "sleep", waits.append)
    body = {"id": "1", "object": "chat.completion", "created": 1, "model": "m", "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": step("search_policy", "x")}}]}
    final = json.loads(json.dumps(body))
    final["choices"][0]["message"]["content"] = FINAL

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            status = statuses.pop(0) if statuses else 200
            data = json.dumps(final if not statuses and self.server.answered else body).encode()
            self.server.answered = self.server.answered or status == 200
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.answered = False
    Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(agent.config, "LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    agent.make_llm.cache_clear()
    try:
        assert investigate("Outpatient", POLICY).verdict == "justified"
    finally:
        agent.make_llm.cache_clear()
        server.shutdown()
    assert len(waits) == 2 and all(wait >= 10 for wait in waits)


def test_meter_waits_for_the_minute_limit_and_counts_tokens():
    now = [0.0]
    meter = CallMeter(LLM("m", clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s)))
    reply = AIMessage("ok", usage_metadata={"input_tokens": 9000, "output_tokens": 20, "total_tokens": 9020})
    for _ in range(2):
        meter.on_chat_model_start({}, [[HumanMessage("x" * 4 * 9000)]])
        meter.on_llm_end(LLMResult(generations=[[ChatGeneration(message=reply)]]))
    assert now[0] >= 60         # 9,000 + 9,000 is over 15,000, so the second call must wait
    assert (meter.input_tokens, meter.output_tokens, meter.seconds) == (18000, 40, 0)
