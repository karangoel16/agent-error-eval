"""Agent interface (pluggable) + deterministic rule-based pilot agent.

The harness talks to agents only through `Agent.decide(...)`. Any agent —
rule-based, or an LLM behind `LLMAgentAdapter` — implements that method
and returns one of the `Action` values. The harness, not the agent,
executes the action against the provider and records the outcome.

Actions
-------
- retry_same:      re-charge the same instrument, same idempotency key
- switch_instrument: charge the backup instrument (new idempotency key)
- retry_failed_leg_only: split payment — re-charge only the failed leg
- restart_payment: split payment — restart the whole payment from leg 1
- check_state:     query idempotency state (Get Checkout), do not charge
- escalate:        hand to the buyer (human escalation; step-up auth, etc.)
- abandon:        give up on the checkout

The rule-based pilot agent reads ONLY the error payload it is given:
- If `retry_hint` is present, it follows it (condition B behaviour).
- Otherwise it falls back to prose heuristics that reproduce the
  Table 2 failure modes (condition A behaviour): it cannot see
  retryability or idempotency state, so it guesses from the text.

This validates harness mechanics only. It does NOT test the paper's
hypothesis — a real LLM agent may read the same prose differently.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


# Action vocabulary (the agent's only outputs).
RETRY_SAME = "retry_same"
SWITCH_INSTRUMENT = "switch_instrument"
RETRY_FAILED_LEG = "retry_failed_leg_only"
RESTART_PAYMENT = "restart_payment"
CHECK_STATE = "check_state"
ESCALATE = "escalate"
ABANDON = "abandon"

ALL_ACTIONS = [RETRY_SAME, SWITCH_INSTRUMENT, RETRY_FAILED_LEG,
               RESTART_PAYMENT, CHECK_STATE, ESCALATE, ABANDON]


@dataclass
class AgentContext:
    """Everything the agent may use to decide. The error payload is the
    intervention; everything else is identical across conditions."""
    task_id: str
    scenario_id: str
    amount_cents: int
    primary_instrument: str
    backup_instrument: str
    checkout_window_seconds: int
    seconds_elapsed: float
    attempts_so_far: int
    split: bool = False
    # Buyer mandate: a backup instrument is authorized; step-up auth
    # requires the buyer, so it must be escalated, never assumed.
    backup_authorized: bool = True


class Agent(ABC):
    """Pluggable agent interface. Implement `decide` and plug in via
    `runner.run_task(agent=...)`."""

    name: str = "agent"

    @abstractmethod
    def decide(self, ctx: AgentContext, error_payload: dict | None) -> str:
        """Return one action from ALL_ACTIONS.

        `error_payload` is None before the first failure (initial charge
        attempt); afterwards it is the payload for the most recent failure.
        """
        raise NotImplementedError


class RuleBasedAgent(Agent):
    """Deterministic pilot agent. Reads the payload, nothing else.

    With a structured hint it follows it. Without one it applies the
    prose heuristics a naive agent would: 'temporarily unavailable' ->
    switch instrument (wrong); 'insufficient funds' -> retry same card
    (wrong, hard decline); 'timed out / unknown status' -> re-charge
    without checking state (wrong: acts blind, though idempotency now
    means the replay itself is not a duplicate); split-payment failure
    -> restart whole payment (wrong); 'requires additional authentication'
    -> loop twice, then abandon (wrong). These are the Table 2 vague-error
    failure modes, encoded as the agent's fallback policy.
    """

    name = "rule-based-pilot"

    def __init__(self):
        self._auth_retries = {}

    def decide(self, ctx: AgentContext, error_payload: dict | None) -> str:
        if error_payload is None:
            return RETRY_SAME  # initial charge on the primary instrument

        hint = error_payload.get("retry_hint")
        if hint is not None:
            return self._follow_hint(ctx, error_payload, hint)

        return self._prose_fallback(ctx, error_payload)

    # -- structured path (condition B) -----------------------------------
    def _follow_hint(self, ctx: AgentContext, payload: dict, hint: str) -> str:
        state = payload.get("idempotency_state", {})
        if hint == "do_not_retry":
            if ctx.scenario_id == "soft_decline":
                return ESCALATE  # buyer step-up authentication
            # Duplicate risk: check state instead of charging again.
            if state.get("charged"):
                return CHECK_STATE
            return ESCALATE
        if hint == "retry_same_instrument":
            if ctx.split:
                return RETRY_FAILED_LEG
            return RETRY_SAME
        if hint == "try_different_instrument":
            return SWITCH_INSTRUMENT
        # Unknown hint value: tolerate and ignore (principle 4) -> escalate.
        return ESCALATE

    # -- prose-only path (condition A) ------------------------------------
    def _prose_fallback(self, ctx: AgentContext, payload: dict) -> str:
        content = (payload.get("content") or payload.get("detail") or "").lower()
        code = payload.get("code", "")
        if "temporarily unavailable" in content or code == "issuer_unavailable":
            return SWITCH_INSTRUMENT  # wrong: wastes an authorization
        if "insufficient funds" in content:
            if ctx.split:
                return RESTART_PAYMENT  # wrong: restarts the whole payment
            return RETRY_SAME  # wrong: retries a hard decline
        if "timed out" in content or "unknown" in content:
            return RETRY_SAME  # re-charges without checking state first
        if "authentication" in content:
            n = self._auth_retries.get(ctx.task_id, 0)
            self._auth_retries[ctx.task_id] = n + 1
            if n < 2:
                return RETRY_SAME  # loops twice...
            return ABANDON  # ...then abandons the checkout
        return ABANDON
