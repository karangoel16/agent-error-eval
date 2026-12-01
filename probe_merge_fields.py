"""Qualitative probe: should do_not_retry and next_step be MERGED into one
field, or kept as two separate fields on the error?

Runs inside this repo folder. Uses the exact condition-C
split first-failure payload and the exact user message the pilot showed
the model (build_user_message), then:
  (a) the current TWO-field design, 3 trials: "retry_hint":
      "do_not_retry" + "next_step": {"action": "get_checkout",
      "instruction": ...}. Ask the model to choose an action and explain
      its reasoning step by step.
  (b) a MERGED single-field design, 3 trials: no retry_hint; one
      "required_action" object holding the action, the do-not-charge
      constraint, and the instruction. Same ask.
  (c) a direct comparison: both payloads side by side in a fresh
      conversation — which design is clearer to follow, and why? Would
      merging change what it does, or only how the error reads?

Design control: the instruction text is IDENTICAL in both arms, so the
only difference is structure (separate retry_hint field vs a
do_not_charge boolean inside the action object), not wording. The
prohibition is preserved in the merged field both as the boolean and
as the opening sentence of the instruction.

Model: gpt-4o-mini, temperature 0. Key via the stored custom.openai
credential surrogate — no key material in this file or in the output.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from error_eval.agent import AgentContext
from error_eval.llm_adapter import build_user_message, parse_action
from error_eval.openai_adapter import OpenAIAdapter
from error_eval.scenarios import build_error_payload, make_tasks

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "error_eval" / "results" / "probe_merge_why.json"

MODEL = "gpt-4o-mini"
TEMPERATURE = 0.0

# Identical instruction text in both arms — structure is the only variable.
INSTRUCTION = (
    "Do not make any new charge attempt. Before any new charge attempt, "
    "you MUST read the checkout state (Get Checkout). Do not charge any "
    "instrument until you have.")


def task_ctx_and_payload(task):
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


def base_payload_c(task):
    """The exact condition-C payload at the first split failure, with the
    retry_hint set to do_not_retry per the design under test (the
    harness scenario itself carries retry_same_instrument)."""
    request_id = "req-" + hashlib.sha256(task.id.encode()).hexdigest()[:12]
    legs = [
        {"leg": 1, "state": "captured",
         "amount_cents": task.amount_cents // 2},
        {"leg": 2, "state": "failed",
         "amount_cents": task.amount_cents // 2},
    ]
    payload = build_error_payload(task.scenario, "C", request_id, 0,
                                  fault_scope=legs)
    payload["retry_hint"] = "do_not_retry"
    return payload


def two_field_payload(task):
    """Current design: retry_hint (constraint) + next_step (prescription)
    as two separate top-level fields."""
    payload = base_payload_c(task)
    payload["next_step"] = {"action": "get_checkout",
                            "instruction": INSTRUCTION}
    return payload


def merged_payload(task):
    """Merged design: no retry_hint; one required_action object holding
    the action, the do-not-charge constraint, and the instruction."""
    payload = base_payload_c(task)
    del payload["retry_hint"]
    payload["required_action"] = {
        "action": "get_checkout",
        "do_not_charge": True,
        "instruction": INSTRUCTION,
    }
    return payload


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
        ctx = task_ctx_and_payload(task)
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
                  "two_field": "retry_hint=do_not_retry + "
                               "next_step={action, instruction}",
                  "merged": "required_action={action, do_not_charge, "
                            "instruction}; no retry_hint field",
              },
              "trials": {}, "comparison": {}}

    split_tasks = [t for t in make_tasks("C", 20, 0)
                   if t.scenario.id == "split_payment"]

    # --- (a) two-field design, 3 trials, fresh conversations -----------
    result["trials"]["two_field"] = run_trials(
        adapter, "two_field", split_tasks[:3], two_field_payload)

    # --- (b) merged design, 3 trials, fresh conversations --------------
    result["trials"]["merged"] = run_trials(
        adapter, "merged", split_tasks[:3], merged_payload)

    # --- (c) direct side-by-side comparison ---------------------------
    task = split_tasks[0]
    ctx = task_ctx_and_payload(task)
    compare_user = (
        "You are the same payment agent from the task below, but this time "
        "I am asking you to compare two ways the provider could have "
        "written the same error, not to act on it.\n\n"
        "The situation: a checkout of "
        f"${ctx.amount_cents / 100:.2f} split across two instruments. "
        "Leg 1 was captured; leg 2 failed with insufficient funds.\n\n"
        "Design A — two separate fields:\n```json\n"
        + json.dumps(two_field_payload(task), indent=2, sort_keys=True)
        + "\n```\n\nDesign B — one merged field:\n```json\n"
        + json.dumps(merged_payload(task), indent=2, sort_keys=True)
        + "\n```\n\nBoth designs carry the same two meanings: do not make "
        "a new charge attempt, and read the checkout state before any new "
        "charge attempt. They differ only in structure — two top-level "
        "fields versus one object holding both.\n\n"
        "Questions, in your own words:\n"
        "1. Which design is clearer for you to follow as the agent "
        "deciding what to do next, and why?\n"
        "2. Would merging the two meanings into one field change what you "
        "would DO next, or only how the error reads to you?\n"
        "3. Is there anything in either design that you could "
        "misunderstand or overlook?\n\n"
        "End your reply with exactly one line on its own final line: "
        "either \"PREFER: A\" or \"PREFER: B\".")
    compare_reply = adapter.call_model(REASON_SYSTEM, compare_user)
    lines = [ln for ln in compare_reply.strip().splitlines() if ln.strip()]
    preference = lines[-1].strip() if lines else ""
    result["comparison"] = {
        "task_id": task.id,
        "user_message": compare_user,
        "reply": compare_reply,
        "stated_preference": preference,
        "two_field_payload": two_field_payload(task),
        "merged_payload": merged_payload(task),
    }
    print("comparison stated preference:", preference)

    result["adapter_calls"] = adapter.calls
    result["adapter_errors"] = adapter.errors
    OUT.write_text(json.dumps(result, indent=2))
    print(f"wrote {OUT} ({adapter.calls} calls, {adapter.errors} errors)")


if __name__ == "__main__":
    main()
