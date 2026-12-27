import pytest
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
    monkeypatch.setattr(agent, "rules_search", lambda: KeywordSearch(RULES))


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
    return investigate("Outpatient {claim} rejected", chunks, llm), llm.prompts


def test_agent_searches_both_sources_then_answers():
    answer, prompts = run([step("search_policy", "4.23 outpatient"), step("search_rules", "reasons rejecting"), FINAL])
    assert (answer.verdict, answer.citations) == ("justified", ["p#1"])     # 99 was never returned
    assert "[1] (p, page 2) 4.23 Outpatient" in prompts[1]
    assert "[2] (reg2016, page 1) Insurers must give reasons" in prompts[2]


def test_a_chunk_keeps_its_number():
    found = []
    policy, rules = make_tools(POLICY, found)
    first = policy.invoke("outpatient")
    rules.invoke("portability")
    assert policy.invoke("outpatient") == first
    assert [c.chunk_id for c in found] == ["p#1", "reg2016#1"]


def test_agent_recovers_from_a_badly_formatted_reply():
    assert run(["I think it is fine.", FINAL])[0].verdict == "justified"


def test_running_out_of_steps_is_not_guessed():
    answer, prompts = run([step("search_policy", "outpatient")])        # the fake repeats this forever
    assert answer.verdict == "not enough evidence" and "ran out of steps" in answer.reason
    assert len(prompts) == agent.MAX_ITERATIONS


def test_case_without_a_policy_can_still_use_the_rules():
    answer, prompts = run([step("search_policy", "x"), step("search_rules", "reasons rejecting"), FINAL], chunks=[])
    assert "not available" in prompts[1]
    assert answer.citations == ["reg2016#0"]


def test_meter_waits_for_the_minute_limit_and_counts_tokens():
    now = [0.0]
    meter = CallMeter(LLM("m", clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s)))
    reply = AIMessage("ok", usage_metadata={"input_tokens": 9000, "output_tokens": 20, "total_tokens": 9020})
    for _ in range(2):
        meter.on_chat_model_start({}, [[HumanMessage("x" * 4 * 9000)]])
        meter.on_llm_end(LLMResult(generations=[[ChatGeneration(message=reply)]]))
    assert now[0] >= 60         # 9,000 + 9,000 is over 15,000, so the second call must wait
    assert (meter.input_tokens, meter.output_tokens, meter.seconds) == (18000, 40, 0)
