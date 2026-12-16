"""The Agent contract and the caller's reading of agent speech."""

from voxgate.agents import Agent, AgentTurn, RuleBasedAgent
from voxgate.config import AgentConfig, Condition
from voxgate.domains.entities import normalize
from voxgate.domains.reservations import DOMAIN
from voxgate.models import load_suite
from voxgate.sim import run_trial

SUITE = {s.id: s for s in load_suite("reservations")}


def test_rule_based_agent_satisfies_the_protocol():
    assert isinstance(RuleBasedAgent(), Agent)


def test_normalize_spoken_forms():
    assert normalize("June 15th at 7:00 PM") == "june fifteenth at seven p m".split()
    assert normalize("on June 9, 10am, party of 6") == "on june ninth ten a m party of six".split()


def test_classify_free_form_llm_phrasing():
    classify = DOMAIN.classify
    assert classify("Could I get your full name?")[0] == "ask:name"
    assert classify("What date and time would you like?")[0] == "ask:date+time"
    assert classify("How many guests will there be?")[0] == "ask:party_size"
    act, rb = classify("I have Maria Reid on June 15th at 7 PM for 4 people. Is that correct?")
    assert act == "confirm"
    assert (rb["date"], rb["time"], rb["party_size"]) == ("2027-06-15", "19:00", 4)
    assert {"maria", "reid"} <= set(rb["tokens"])
    assert classify("You're all set. Goodbye!")[0] == "end"


class Mute:
    """An agent that never does anything useful: must fail every scenario, never crash."""

    def start(self, ctx):
        return AgentTurn("hello", think_ms=100)

    def respond(self, heard):
        return AgentTurn("hmm", think_ms=100)


def test_a_useless_agent_fails_cleanly_within_max_turns():
    sc = SUITE["reservations.book.00"]
    tr = run_trial(sc, AgentConfig(), Condition(), trial=0, suite_seed=0, run_seed=0,
                   agent_factory=lambda cfg: Mute())  # fmt: skip
    assert not tr.success and tr.end_reason == "max_turns"
    assert len(tr.turns) <= sc.max_turns


def test_wall_clock_is_recorded_when_agent_declares_no_think_time():
    class Slowish(Mute):
        def respond(self, heard):
            return AgentTurn("hmm")

    tr = run_trial(SUITE["reservations.book.00"], AgentConfig(), Condition(), trial=0, suite_seed=0,
                   run_seed=0, agent_factory=lambda cfg: Slowish())  # fmt: skip
    assert tr.clock == "wall"


def test_agent_infers_intent_from_speech_not_the_scenario():
    sc = SUITE["reservations.cancel.50"]
    tr = run_trial(sc, AgentConfig(giveup_prob=0, slip_prob=0), Condition(mode="text"),
                   trial=0, suite_seed=0, run_seed=0)  # fmt: skip
    assert tr.success and "cancel_reservation" in tr.tool_calls
