"""The harness loop: Agent = Model + Harness.

This is the ~40 lines that turn a model into a reliable agent. On each step it:

  1. checks the step budget          (guardrail)
  2. asks the model for an Action    (model + context/memory)
  3. authorizes the action           (guardrail: allowlist + approval gate)
  4. executes the tool               (tool orchestration)
  5. records an observation          (context/memory)
  ... and emits a trace event at every decision point (observability).

When the model returns a final answer, the loop runs the verifiers
(verification) before handing the result back. Nothing here is model-specific:
the same loop runs FakeModel offline or a real Claude call.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .guardrails import Guardrails
from .memory import Memory
from .model import ActionParseError, Model
from .observability import Tracer
from .tools import ToolRegistry
from .verification import Verifier, VerifierResult, default_verifiers, run_verifiers


@dataclass
class Result:
    answer: str | None
    verifications: list[VerifierResult] = field(default_factory=list)
    stopped_reason: str = "completed"

    @property
    def verified(self) -> bool:
        return self.answer is not None and all(v.passed for v in self.verifications)


class Harness:
    def __init__(
        self,
        model: Model,
        registry: ToolRegistry,
        guardrails: Guardrails,
        tracer: Tracer | None = None,
        verifiers: list[Verifier] | None = None,
    ) -> None:
        self.model = model
        self.registry = registry
        self.guardrails = guardrails
        self.tracer = tracer or Tracer()
        self.verifiers = verifiers if verifiers is not None else default_verifiers()

    def run(self, task: str) -> Result:
        memory = Memory(task=task)
        catalog = self.registry.catalog()
        # The budget is per run. Without the reset, a Harness reused for a
        # second task started with the first task's steps already spent.
        self.guardrails.reset()
        self.tracer.emit("run_start", task=task, allowed=sorted(self.guardrails.allowed_tools))
        call_id = 0

        while True:
            budget = self.guardrails.check_budget()
            if not budget.allowed:
                self.tracer.emit("stop", reason=budget.reason)
                return Result(answer=None, stopped_reason=budget.reason)

            try:
                action = self.model.decide(memory.render(), catalog)
            except ActionParseError as e:
                # Spend a step so a model stuck emitting garbage still hits the
                # budget, and tell it what went wrong.
                self.guardrails.record_step()
                self.tracer.emit("model_error", error=str(e))
                memory.add_observation(
                    f"your last reply was not a valid action ({e}); reply with one JSON object"
                )
                continue

            if action.is_final:
                self.tracer.emit("final", answer=action.final)
                results = run_verifiers(self.verifiers, self.tracer, action.final or "")
                for r in results:
                    self.tracer.emit("verify", name=r.name, passed=r.passed, detail=r.detail)
                return Result(answer=action.final, verifications=results)

            self.guardrails.record_step()
            call_id += 1
            try:
                spec = self.registry.get(action.tool or "")
            except KeyError:
                # Models invent tool names. That is a refusal the model can
                # recover from, not a crash that loses the whole run.
                reason = f"unknown tool '{action.tool}'"
                self.tracer.emit("tool_refused", tool=action.tool, reason=reason, call_id=call_id)
                memory.add_observation(f"{action.tool} refused: {reason}")
                continue
            args = action.args if action.args is not None else {}
            self.tracer.emit(
                "tool_call", tool=spec.name, args=args, mutating=spec.mutating, call_id=call_id
            )

            decision = self.guardrails.authorize(spec, args)
            if not decision.allowed:
                self.tracer.emit(
                    "tool_refused", tool=spec.name, reason=decision.reason, call_id=call_id
                )
                memory.add_observation(f"{spec.name} refused: {decision.reason}")
                continue
            if spec.mutating:
                # Recorded separately from the result, so the verifier checks an
                # independent event rather than a flag the result writes itself.
                self.tracer.emit("approval_granted", tool=spec.name, call_id=call_id)

            try:
                output = spec(**args)
            except Exception as e:  # noqa: BLE001 - a failing tool is an observation
                error = f"{type(e).__name__}: {e}"
                self.tracer.emit(
                    "tool_error",
                    tool=spec.name,
                    mutating=spec.mutating,
                    error=error,
                    call_id=call_id,
                )
                memory.add_observation(f"{spec.name}({args}) failed: {error}")
                continue
            self.tracer.emit(
                "tool_result",
                tool=spec.name,
                mutating=spec.mutating,
                approved=spec.mutating,  # reached here only if approved
                output=output,
                call_id=call_id,
            )
            memory.add_observation(f"{spec.name}({args}) -> {output}")
