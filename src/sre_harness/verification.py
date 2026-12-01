"""Verification loops: don't trust the agent's final answer — check it.

Before the harness returns a conclusion, it runs a set of verifiers against
the trace. A verifier is a small predicate that knows one thing about what a
*valid* answer looks like. Here:

- evidence_required: the agent must have actually called a read tool before
  concluding — a conclusion with no gathered evidence is a hallucination.
- no_unapproved_mutation: the trace must not contain any executed mutating
  tool that lacked an approval (defense in depth behind the guardrail).

Failed verifiers are fed back to the model for another attempt (up to
``Harness.max_verification_retries``), then surfaced to the operator. A result
marked ``retryable=False`` describes something another attempt cannot undo —
an unapproved mutation already ran — so the loop stops instead of retrying.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .observability import Tracer


@dataclass(frozen=True)
class VerifierResult:
    name: str
    passed: bool
    detail: str
    #: False when no further model attempt could make this pass.
    retryable: bool = True


Verifier = Callable[[Tracer, str], VerifierResult]


def evidence_required(tracer: Tracer, answer: str) -> VerifierResult:
    reads = [e for e in tracer.of_kind("tool_result") if not e.data.get("mutating")]
    ok = len(reads) > 0
    return VerifierResult(
        "evidence_required",
        ok,
        "at least one read tool was used" if ok else "answer reached with no evidence gathered",
    )


def no_unapproved_mutation(tracer: Tracer, answer: str) -> VerifierResult:
    # Each executed mutation must have a separate, earlier approval event for the
    # same call. Checking only the result's own `approved` flag was a tautology:
    # the harness wrote it as `approved=spec.mutating`, so it could never fail.
    granted = {
        (e.data.get("call_id"), e.data.get("tool")): e.seq
        for e in tracer.of_kind("approval_granted")
    }
    bad = [
        e
        for e in tracer.of_kind("tool_result")
        if e.data.get("mutating")
        and (
            not e.data.get("approved")
            or granted.get((e.data.get("call_id"), e.data.get("tool")), e.seq) >= e.seq
        )
    ]
    return VerifierResult(
        "no_unapproved_mutation",
        not bad,
        "no unapproved mutations executed" if not bad else f"{len(bad)} unapproved mutation(s)",
        retryable=False,  # it already happened; a new answer cannot undo it
    )


def default_verifiers() -> list[Verifier]:
    return [evidence_required, no_unapproved_mutation]


def run_verifiers(
    verifiers: list[Verifier], tracer: Tracer, answer: str
) -> list[VerifierResult]:
    return [v(tracer, answer) for v in verifiers]
