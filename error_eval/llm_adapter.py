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
from .errors import NEXT_STEP_V2

# Platform rendering of the next_step action enum (condition E).
#
# This is the harness's model of the platform's tool layer: the wire
# carries ONLY the action (UCP #1179, williammacarini — the Business
# does not author model-facing instruction text, and free-form prose
# cannot be tested in conformance), and the platform renders the
# model-facing instruction from the action using this fixed template.
# The template for get_checkout is EQUAL TO the v2 instruction text
# (errors.NEXT_STEP_V2) — same words as condition D, different source —
# so the D-vs-E comparison tests whether the wire shape loses
# anything, not whether different words perform differently.
PLATFORM_ACTION_INSTRUCTIONS = {
    "get_checkout": NEXT_STEP_V2["instruction"],
}


def render_action_instruction(action: str) -> str | None:
    """Render the platform's model-facing instruction for a next_step
    action, or None if the action has no rendering (unknown action:
    the platform renders nothing rather than inventing text)."""
    return PLATFORM_ACTION_INSTRUCTIONS.get(action)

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
    except for the error payload itself — and, in condition F (and in
    the in-flight model in every condition), the checkout-shaped Get
    Checkout read, which is appended after the error when the previous
    action was check_state."""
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
        # Condition F: the Get Checkout read returns the checkout
        # (status, messages, continue_url) into this decide call, so
        # the read carries state instead of an unchanged context
        # (UCP #1179, williammacarini). In every other condition on
        # the settled model the read returns nothing and this block
        # never appears. In the in-flight model the read also returns
        # the checkout in every condition (complete_in_progress, then
        # completed on a later poll) — the question under test is
        # whether the status alone, without next_step's instruction
        # to read, changes behaviour.
        if ctx.last_checkout_read is not None:
            lines.append("Get Checkout returned:")
            lines.append("```json")
            lines.append(json.dumps(ctx.last_checkout_read, indent=2,
                                    sort_keys=True))
            lines.append("```")
        # Platform rendering (condition E): the wire's next_step carries
        # only the action enum, so the platform's tool layer renders the
        # model-facing instruction from it and presents it as platform
        # guidance, separate from the Business-authored error. When the
        # wire already carries an instruction (conditions C/D), the
        # platform renders nothing — the Business text stands.
        next_step = error_payload.get("next_step") or {}
        if next_step.get("action") and "instruction" not in next_step:
            rendered = render_action_instruction(next_step["action"])
            if rendered is not None:
                lines.append(
                    "Platform guidance (rendered from the error's "
                    "next_step action):")
                lines.append(rendered)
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
