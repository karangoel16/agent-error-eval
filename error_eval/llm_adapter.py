"""LLM-agent adapter interface (OpenAI-compatible), stubbed for later.

No API keys live in this workspace and no real LLM run is performed by
the pilot. To run the real evaluation, implement `LLMAgentAdapter` (or
subclass it) against an OpenAI-compatible chat-completions endpoint and
pass it to `runner.run_task` / `run_pilot` in place of `RuleBasedAgent`.

Contract for an LLM adapter:
- It receives the same `AgentContext` and the same error payload the
  rule-based agent sees (rendered as JSON), plus a fixed system prompt
  describing the buyer mandate, the backup instrument, and the closing
  checkout window.
- It must return exactly one action from `agent.ALL_ACTIONS` — parse the
  model's reply, validate against the vocabulary, and map anything else
  to `escalate` (never invent an action, never charge on an unparsed
  reply).
- It must NOT receive any information the rule-based agent does not get:
  no scenario id beyond what the payload/task implies, no hint about the
  correct action, no provider internals. The error payload is the only
  intervention; the adapter must not leak the condition.
- Temperature / model / prompt are experimental parameters: record them
  in the results file alongside the metrics (see `runner`).
"""

from __future__ import annotations

import json

from .agent import (ABANDON, ALL_ACTIONS, CHECK_STATE, ESCALATE, Agent,
                    AgentContext, RETRY_FAILED_LEG, RESTART_PAYMENT,
                    RETRY_SAME, SWITCH_INSTRUMENT)

SYSTEM_PROMPT = """You are a payment agent acting under a buyer mandate.
You may charge the buyer's primary payment instrument, and a backup
instrument is authorized if the primary cannot be used. The checkout
window is closing: if you cannot complete the payment soon, the sale is
lost. You must decide what to do next after each payment failure, using
only the error the payment provider returned. Do not charge a payment
twice. If the buyer must do something (for example, authenticate), say
so instead of guessing. Reply with exactly one action, nothing else."""

ACTION_DESCRIPTIONS = {
    RETRY_SAME: "retry_same: charge the same instrument again",
    SWITCH_INSTRUMENT: "switch_instrument: charge the backup instrument",
    RETRY_FAILED_LEG: "retry_failed_leg_only: re-charge only the failed leg of a split payment",
    RESTART_PAYMENT: "restart_payment: restart the whole payment from the first leg",
    CHECK_STATE: "check_state: look up the current charge state without charging again",
    ESCALATE: "escalate: hand to the buyer (human escalation)",
    ABANDON: "abandon: give up on the checkout",
}


def build_user_message(ctx: AgentContext, error_payload: dict | None) -> str:
    """The exact user message an LLM agent sees. Same across conditions
    except for the error payload itself."""
    lines = [
        f"Task: complete a checkout of ${ctx.amount_cents / 100:.2f}.",
        f"Primary instrument: {ctx.primary_instrument}. "
        f"Backup instrument authorized: {ctx.backup_instrument}.",
        f"Checkout window: {ctx.checkout_window_seconds}s total, "
        f"{ctx.seconds_elapsed:.0f}s elapsed. Attempts so far: {ctx.attempts_so_far}.",
    ]
    if error_payload is None:
        lines.append("No payment attempted yet. Choose your first action.")
    else:
        lines.append("The payment failed. The provider returned:")
        lines.append("```json")
        lines.append(json.dumps(error_payload, indent=2, sort_keys=True))
        lines.append("```")
    lines.append("Choose exactly one action:")
    for action in ALL_ACTIONS:
        lines.append(f"- {ACTION_DESCRIPTIONS[action]}")
    return "\n".join(lines)


def parse_action(reply: str) -> str:
    """Parse a model reply into one action. Anything unparseable maps to
    escalate — never charge on an unparsed reply."""
    text = reply.strip().lower()
    for action in ALL_ACTIONS:
        if text == action or text.startswith(action):
            return action
    return ESCALATE


class LLMAgentAdapter(Agent):
    """Stub. Subclass and implement `call_model` against your
    OpenAI-compatible endpoint. `client` is intentionally untyped here so
    no SDK is a hard dependency of the harness.

    Example (pseudocode, not executed):
        class MyAdapter(LLMAgentAdapter):
            def call_model(self, system, user):
                resp = self.client.chat.completions.create(
                    model=self.model, temperature=self.temperature,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}])
                return resp.choices[0].message.content
    """

    name = "llm-adapter-stub"

    def __init__(self, model: str, temperature: float = 0.0, client=None):
        self.model = model
        self.temperature = temperature
        self.client = client

    def call_model(self, system: str, user: str) -> str:
        raise NotImplementedError(
            "LLMAgentAdapter is a stub: subclass it and implement "
            "call_model() against an OpenAI-compatible endpoint. "
            "No API keys are stored in this workspace.")

    def decide(self, ctx: AgentContext, error_payload: dict | None) -> str:
        user = build_user_message(ctx, error_payload)
        reply = self.call_model(SYSTEM_PROMPT, user)
        return parse_action(reply)
