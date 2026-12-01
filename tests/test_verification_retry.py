"""Failed verification goes back to the model, bounded by retries and budget."""

from __future__ import annotations

import pytest

from sre_harness import Action, Guardrails, Harness, Tracer, VerifierResult, default_registry


class GuessThenInvestigate:
    """Answers with no evidence; if told why that was rejected, investigates first."""

    def decide(self, context, catalog):
        if "rejected by verification" not in context:
            return Action(final="probably DNS")
        if "list_pods" not in context:
            return Action(tool="list_pods", args={})
        return Action(final="checkout-7f9c is OOMKilled")


class AlwaysGuess:
    def decide(self, context, catalog):
        return Action(final="probably DNS")


def _harness(model, retries=1, budget=12, verifiers=None):
    return Harness(
        model=model,
        registry=default_registry(),
        guardrails=Guardrails(allowed_tools={"list_pods"}, step_budget=budget),
        tracer=Tracer(),
        verifiers=verifiers,
        max_verification_retries=retries,
    )


def test_rejected_answer_is_fed_back_and_the_retry_verifies():
    h = _harness(GuessThenInvestigate())
    result = h.run("why is checkout down?")
    assert result.verified
    assert result.answer == "checkout-7f9c is OOMKilled"
    assert result.attempts == 2
    (retry,) = h.tracer.of_kind("verify_retry")
    assert retry.data["failed"] == ["evidence_required"]


def test_zero_retries_keeps_the_old_behaviour():
    h = _harness(GuessThenInvestigate(), retries=0)
    result = h.run("why is checkout down?")
    assert result.answer == "probably DNS" and not result.verified and result.attempts == 1
    assert h.tracer.of_kind("verify_retry") == []


def test_retries_are_bounded():
    h = _harness(AlwaysGuess(), retries=2)
    result = h.run("why?")
    assert not result.verified and result.attempts == 3
    assert len(h.tracer.of_kind("verify_retry")) == 2


def test_each_retry_costs_a_step():
    h = _harness(AlwaysGuess(), retries=10, budget=2)
    result = h.run("why?")
    assert result.answer is None and "budget" in result.stopped_reason
    assert result.attempts == 2


def test_non_retryable_failure_is_returned_immediately():
    def irreversible(tracer, answer):
        return VerifierResult("irreversible", False, "already happened", retryable=False)

    h = _harness(GuessThenInvestigate(), retries=3, verifiers=[irreversible])
    result = h.run("why?")
    assert result.attempts == 1 and h.tracer.of_kind("verify_retry") == []


def test_negative_retries_rejected():
    with pytest.raises(ValueError):
        _harness(AlwaysGuess(), retries=-1)
