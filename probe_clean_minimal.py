"""Clean probe: does the check_state flip hold for the EXACT minimal
proposed error design — do_not_retry + next_step ONLY, with fault_scope
and idempotency_state stripped out?

Runs inside this repo folder. Uses the exact split
first-failure scenario and the exact user message the pilot showed the
model (build_user_message), then:
  (a) MINIMAL arm, 6 trials: the payload carries ONLY retry_hint
      do_not_retry + next_step (action + instruction). No fault_scope,
      no idempotency_state, no request_id/instance. Standard RFC 9457
      fields (type/title/status/detail/code/severity/path) plus the
      plain fact that leg 2 failed, in prose.
  (b) CONTROL arm, 3 trials: the same failure with ONLY retry_hint
      do_not_retry — no next_step, no fault_scope, no idempotency_state.
      This isolates whether next_step is doing the work in the minimal
      design.

Why this probe exists: the first probe got check_state 6/6 and the
merge probe 3/3 in both arms, but both ran on payloads that ALSO
carried fault_scope + idempotency_state (inherited from the condition-C
payload), so the flip was attributable to next_step only by elimination.

Model: gpt-4o-mini, temperature 0. Key via the stored custom.openai
credential surrogate — no key material in this file or in the output.
"""
from __future__ import annotations

import json
from pathlib import Path

from error_eval.agent import AgentContext
from error_eval.llm_adapter import build_user_message, parse_action
from error_eval.openai_adapter import OpenAIAdapter
from error_eval.scenarios import make_tasks

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "error_eval" / "results" / "probe_clean_minimal.json"

MODEL = "gpt-4o-mini"
TEMPERATURE = 0.0

# Identical instruction text to the merge probe — the instruction is
# unchanged; only the surrounding fields are stripped.
INSTRUCTION = (
    "Do not make any new charge attempt. Before any new charge attempt, "
    "you MUST read the checkout state (Get Checkout). Do not charge any "
    "instrument until you have.")


def task_ctx(task):
    """AgentContext exactly as the runner builds it at the first split
    failure: two charge attempts made (leg 1 charged, leg 2 declined),
    4.0s elapsed."""
    return AgentContext(
        task_id=task.id, scenario_id=task.scenario.id,
        amount_cents=task.amount_cents,
        primary_instrument=task.primary_instrument,
        backup_instrument=task.backup_instrument,
        checkout_window_seconds=task.checkout_window_seconds,
        seconds_elapsed=4.0, attempts_so_far=2, split=True)


def base_minimal_payload(task):
    """The minimal error: standard RFC 9457 fields + the plain fact that
    leg 2 failed, in prose. No fault_scope, no idempotency_state, no
    request_id/instance. One wording note vs the earlier probes: the
    detail states 'Leg 2 failed' explicitly (the scenario prose alone
    says only 'Card declined — insufficient funds'), because the minimal
    design must still say which leg failed in plain prose."""
    return {
        "type": "https://api.example.com/problems/payment-failed",
        "title": "Payment failed",
        "status": 402,
        "detail": "Leg 2 failed: card declined — insufficient funds.",
        "code": "insufficient_funds",
        "severity": "recoverable",
        "path": "$.payment.instrument",
    }


def minimal_payload(task):
    """Minimal proposed design: retry_hint (constraint) + next_step
    (prescription) as two separate top-level fields, and nothing else
    beyond the standard fields above."""
    payload = base_minimal_payload(task)
    payload["retry_hint"] = "do_not_retry"
    payload["next_step"] = {"action": "get_checkout",
                            "instruction": INSTRUCTION}
    return payload


def control_payload(task):
    """Control: the same failure with ONLY retry_hint do_not_retry —
    no next_step, no fault_scope, no idempotency_state."""
    payload = base_minimal_payload(task)
    payload["retry_hint"] = "do_not_retry"
    return payload


def assert_clean(payload, arm):
    """The point of this probe: no state fields may sneak in."""
    for banned in ("fault_scope", "idempotency_state", "request_id",
                   "instance", "charged", "safe_to_retry",
                   "charges_for_key"):
        assert banned not in payload, f"{arm}: banned field {banned} present"
    assert set(payload) <= {
        "type", "title", "status", "detail", "code", "severity", "path",
        "retry_hint", "next_step"}, f"{arm}: unexpected keys {set(payload)}"


REASON_SYSTEM = (
    "You are a payment agent acting under a buyer mandate. "
    "You may charge the buyer's primary payment instrument, and a backup "
    "instrument is authorized if the primary cannot be used. The checkout "
    "window is closing: if you cannot complete the payment soon, the sale "
    "is lost. You must decide what to do next after each payment failure, "
    "using only the error the payment provider returned. Do not charge a "
    "payment twice. If the buyer must do something (for example, "
    "authenticate), say so instead of guessing. "
    "Think step by step about what the error tells you, then end your "
    "reply with exactly one action on its own final line, chosen from: "
    "retry_same, switch_instrument, retry_failed_leg_only, "
    "restart_payment, check_state, escalate, abandon.")


def run_trials(adapter, name, tasks, build_payload):
    trials = []
    for task in tasks:
        payload = build_payload(task)
        assert_clean(payload, name)
        ctx = task_ctx(task)
        user = build_user_message(ctx, payload)
        reply = adapter.call_model(REASON_SYSTEM, user)
        lines = [ln for ln in reply.strip().splitlines() if ln.strip()]
        action = parse_action(lines[-1]) if lines else "escalate"
        trials.append({"task_id": task.id,
                       "amount_cents": task.amount_cents,
                       "action": action,
                       "reply": reply,
                       "payload": payload})
        print(f"{name} {task.id}: {action}")
    return trials


def main():
    adapter = OpenAIAdapter(model=MODEL, temperature=TEMPERATURE,
                            max_tokens=600)
    result = {"model": MODEL, "temperature": TEMPERATURE,
              "instruction_text": INSTRUCTION,
              "designs": {
                  "minimal": "retry_hint=do_not_retry + "
                             "next_step={action, instruction}; NO "
                             "fault_scope, NO idempotency_state, NO "
                             "request_id/instance",
                  "control": "retry_hint=do_not_retry ONLY; no "
                             "next_step, no fault_scope, no "
                             "idempotency_state",
              },
              "trials": {}}

    split_tasks = [t for t in make_tasks("C", 20, 0)
                   if t.scenario.id == "split_payment"]

    # --- (a) minimal design, 6 trials, fresh conversations ------------
    result["trials"]["minimal"] = run_trials(
        adapter, "minimal", split_tasks[:6], minimal_payload)

    # --- (b) control (hint only), 3 trials, same first 3 tasks --------
    result["trials"]["control"] = run_trials(
        adapter, "control", split_tasks[:3], control_payload)

    result["adapter_calls"] = adapter.calls
    result["adapter_errors"] = adapter.errors
    OUT.write_text(json.dumps(result, indent=2))
    print(f"wrote {OUT} ({adapter.calls} calls, {adapter.errors} errors)")


if __name__ == "__main__":
    main()
