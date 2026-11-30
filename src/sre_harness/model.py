"""The model: the reasoning core the harness wraps.

The harness depends only on the `Model` protocol — one `decide` method that
takes the rendered context plus the tool catalog and returns the next Action.
This is the seam that makes "Agent = Model + Harness" literal: swap the model
and the harness is unchanged.

Two implementations ship here:

- FakeModel: deterministic, offline, and used by the demo and tests. It runs a
  realistic memory-pressure triage (list -> metrics -> logs -> conclude) with
  no API key and no network.
- AnthropicModel: a thin adapter showing where a real Claude call slots in. It
  is import-light so the package works without the SDK installed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol


class ActionParseError(ValueError):
    """The model replied, but not with a usable action.

    The harness turns this into an observation and lets the model try again
    (spending a step), instead of letting one malformed reply end the run.
    """


@dataclass(frozen=True)
class Action:
    """Either a tool call (tool set) or a final answer (final set)."""

    tool: str | None = None
    args: dict[str, Any] | None = None
    final: str | None = None

    @property
    def is_final(self) -> bool:
        return self.final is not None


class Model(Protocol):
    def decide(self, context: str, tool_catalog: str) -> Action:
        """Return the next Action given the rendered context and the tool catalog."""


class FakeModel:
    """Deterministic triage policy driven by what's already in context."""

    def decide(self, context: str, tool_catalog: str) -> Action:
        if "list_pods" not in context:
            return Action(tool="list_pods", args={"namespace": "default"})
        if "get_metrics" not in context:
            return Action(tool="get_metrics", args={"pod": "checkout-7f9c"})
        if "get_logs" not in context:
            return Action(tool="get_logs", args={"pod": "checkout-7f9c", "lines": 5})
        return Action(
            final=(
                "checkout-7f9c is in CrashLoopBackOff from an OOMKill: memory at 97% with "
                "3 OOM kills, and logs show 'OutOfMemoryError: Java heap space' against a "
                "512Mi limit. Likely cause is an undersized heap/limit, not a transient "
                "fault. Recommend raising the memory limit and JVM heap, then redeploying. "
                "A restart alone will not fix it — it will crash again."
            )
        )


class AnthropicModel:
    """Adapter for a real Claude call. Requires `anthropic` to be installed."""

    def __init__(
        self, model: str = "claude-opus-5-5", max_tokens: int = 8000, effort: str = "medium"
    ) -> None:
        self.model = model
        # Thinking counts against max_tokens on current models; leave headroom.
        self.max_tokens = max_tokens
        self.effort = effort
        self._client: Any = None

    def _get_client(self) -> Any:
        # One client per model instance: building one per step threw away the
        # HTTP connection pool on every turn of the loop.
        if self._client is None:
            from anthropic import Anthropic  # imported lazily

            self._client = Anthropic()
        return self._client

    def decide(self, context: str, tool_catalog: str) -> Action:
        client = self._get_client()
        system = (
            "You are an SRE diagnostic agent. You may ONLY act by emitting a single "
            "JSON object and nothing else. To call a tool: "
            '{"tool": "<name>", "args": {...}}. To finish: {"final": "<diagnosis>"}.\n'
            f"Available tools:\n{tool_catalog}\n"
            "Gather evidence with read-only tools before concluding. Never restart or "
            "mutate anything unless the evidence proves it is the fix."
        )
        resp = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": context}],
            output_config={"effort": self.effort},
        )
        if resp.stop_reason == "refusal":
            # A declined step ends the run with an explicit, verifiable answer
            # rather than a parse error the harness would retry.
            return Action(final="Model declined this step; escalate to a human.")
        text = "".join(block.text for block in resp.content if block.type == "text")
        return parse_action(text)


def parse_action(text: str) -> Action:
    """Parse a model's JSON action, tolerating surrounding prose/fences.

    Plain prose with no JSON object is taken as a final answer. Anything that
    looks like an action but is not a valid one raises :class:`ActionParseError`.
    """

    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        body = text.strip().removeprefix("```json").removeprefix("```").lstrip()
        if body.startswith("{"):
            # A JSON action cut off mid-object (e.g. at max_tokens) is a failed
            # action, not a final answer made of half a JSON document.
            raise ActionParseError("reply looks like a truncated JSON action")
        return Action(final=text.strip())
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError as e:
        raise ActionParseError(f"reply is not valid JSON: {e.msg}") from e
    if not isinstance(obj, dict):
        raise ActionParseError(f"expected a JSON object, got {type(obj).__name__}")
    if obj.get("final") is not None:
        return Action(final=str(obj["final"]))
    tool = obj.get("tool")
    if not isinstance(tool, str) or not tool:
        raise ActionParseError('action has neither "final" nor a "tool" name')
    args = obj.get("args")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ActionParseError(f'"args" must be an object, got {type(args).__name__}')
    return Action(tool=tool, args=args)
