"""Regression tests for the 2026-11 review: the loop must survive what real
models do — invent tools, pass bad arguments, emit malformed JSON — and a
reused Harness must get a fresh budget per run."""

from __future__ import annotations

import sys
import types

import pytest

from sre_harness import (
    Action,
    ActionParseError,
    AnthropicModel,
    Guardrails,
    Harness,
    Tracer,
    default_registry,
    parse_action,
)
from sre_harness.tools import ToolSpec


class Scripted:
    """Replays a fixed list of actions (or exceptions), then concludes."""

    def __init__(self, steps):
        self.steps = list(steps)

    def decide(self, context, catalog):
        if not self.steps:
            return Action(final="done")
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def _harness(model, allowed=None, approver=None, registry=None):
    kwargs = {"allowed_tools": allowed or {"list_pods", "get_logs", "restart_pod", "boom"}}
    if approver is not None:
        kwargs["approver"] = approver
    return Harness(
        model=model,
        registry=registry or default_registry(),
        guardrails=Guardrails(**kwargs),
        tracer=Tracer(),
    )


def test_hallucinated_tool_is_refused_not_a_crash():
    h = _harness(Scripted([Action(tool="delete_cluster", args={}), Action(tool="list_pods")]))
    result = h.run("triage")
    assert result.answer == "done"
    refused = h.tracer.of_kind("tool_refused")
    assert refused and "unknown tool" in refused[0].data["reason"]
    assert [e.data["tool"] for e in h.tracer.of_kind("tool_result")] == ["list_pods"]


def test_bad_arguments_become_a_tool_error_observation():
    h = _harness(Scripted([Action(tool="get_logs", args={"pod": "x", "bogus": 1})]))
    result = h.run("triage")
    assert result.answer == "done"
    errors = h.tracer.of_kind("tool_error")
    assert errors and "TypeError" in errors[0].data["error"]


def test_a_tool_that_raises_does_not_end_the_run():
    reg = default_registry()

    def boom():
        raise RuntimeError("backend unavailable")

    reg.register(ToolSpec("boom", "always fails", boom))
    h = _harness(Scripted([Action(tool="boom", args={}), Action(tool="list_pods")]), registry=reg)
    result = h.run("triage")
    assert result.answer == "done"
    assert "backend unavailable" in h.tracer.of_kind("tool_error")[0].data["error"]
    assert result.verified


def test_malformed_model_output_is_retried_and_counts_against_budget():
    h = _harness(Scripted([ActionParseError("reply is not valid JSON")] * 50))
    h.guardrails.step_budget = 4
    result = h.run("triage")
    assert result.answer is None and "budget" in result.stopped_reason
    assert len(h.tracer.of_kind("model_error")) == 4


def test_budget_resets_between_runs():
    h = _harness(Scripted([Action(tool="list_pods")] * 3))
    h.guardrails.step_budget = 3
    h.run("first")
    h.model = Scripted([Action(tool="list_pods")])
    second = h.run("second")
    assert second.answer == "done"


def test_executed_mutation_records_an_approval_event_and_verifies():
    h = _harness(
        Scripted([Action(tool="list_pods"), Action(tool="restart_pod", args={"pod": "p"})]),
        approver=lambda spec, args: True,
    )
    result = h.run("fix")
    granted = h.tracer.of_kind("approval_granted")
    executed = [e for e in h.tracer.of_kind("tool_result") if e.data["mutating"]]
    assert len(granted) == 1 and granted[0].data["call_id"] == executed[0].data["call_id"]
    assert result.verified


@pytest.mark.parametrize(
    "text",
    [
        '{"tool": "list_pods", "args": ',  # truncated
        "[1, 2, 3] {not json}",
        '{"args": {}}',  # no tool, no final
        '{"tool": "list_pods", "args": ["default"]}',
        '{"tool": 42}',
    ],
)
def test_parse_action_rejects_malformed_actions(text):
    with pytest.raises(ActionParseError):
        parse_action(text)


def test_parse_action_keeps_prose_as_final_and_accepts_good_json():
    assert parse_action("It is an OOM.").final == "It is an OOM."
    a = parse_action('Sure: ```json\n{"tool": "get_logs", "args": {"pod": "p"}}\n```')
    assert a.tool == "get_logs" and a.args == {"pod": "p"}
    assert parse_action('{"tool": "list_pods"}').args == {}
    assert parse_action('{"final": "done", "tool": "x"}').final == "done"


def test_anthropic_model_reuses_one_client(monkeypatch):
    built = []

    class FakeAnthropic:
        def __init__(self):
            built.append(self)

    # `anthropic` is an optional extra that CI does not install; stand in a
    # fake module so the test runs either way.
    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=FakeAnthropic))
    m = AnthropicModel()
    assert m._get_client() is m._get_client()
    assert len(built) == 1
