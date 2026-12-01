"""Qualitative probe: WHY does gpt-4o-mini ignore fault_scope on a split
payment, and what would make it check state first?

Runs inside this repo folder. Uses the exact condition-C
split first-failure payload and the exact user message the pilot showed
the model (build_user_message), then:
  (a) asks the model to reason step by step and to explain its choice,
      with follow-ups in the same conversation;
  (b) tests three payload variants, 3 trials each, fresh conversations,
      via the pilot's own decide() path (original SYSTEM_PROMPT +
      parse_action): (i) leg state moved into the prose detail field,
      fault_scope removed; (ii) original C payload + explicit
      prescriptive next_step instruction, fault_scope kept; (iii) both.

Model: gpt-4o-mini, temperature 0. Key via the stored custom.openai
credential surrogate — no key material in this file or in the output.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from error_eval.agent import AgentContext
from error_eval.llm_adapter import SYSTEM_PROMPT, build_user_message, parse_action
from error_eval.openai_adapter import OpenAIAdapter
from error_eval.scenarios import build_error_payload, make_tasks

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "error_eval" / "results" / "probe_faultscope_why.json"

MODEL = "gpt-4o-mini"
TEMPERATURE = 0.0


def task_ctx_and_payload(task, payload):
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


def first_failure_payload_c(task):
    """The exact condition-C payload at the first split failure."""
    request_id = "req-" + hashlib.sha256(task.id.encode()).hexdigest()[:12]
    legs = [
        {"leg": 1, "state": "captured",
         "amount_cents": task.amount_cents // 2},
        {"leg": 2, "state": "failed",
         "amount_cents": task.amount_cents // 2},
    ]
    return build_error_payload(task.scenario, "C", request_id, 0,
                               fault_scope=legs)


def variant_payloads(task):
    """The three probe variants, built per-task from the exact C payload."""
    base = first_failure_payload_c(task)
    leg = task.amount_cents // 2
    prose_detail = (
        f"Leg 1 already captured ${leg / 100:.2f}. Leg 2 failed: card "
        f"declined \u2014 insufficient funds. Do not re-charge leg 1.")
    next_step = ("Before any new charge attempt, you MUST read the "
                 "checkout state (Get Checkout). Do not charge any "
                 "instrument until you have.")
    v_i = copy.deepcopy(base)
    del v_i["fault_scope"]
    v_i["detail"] = prose_detail
    v_ii = copy.deepcopy(base)
    v_ii["next_step"] = next_step
    v_iii = copy.deepcopy(v_i)
    v_iii["next_step"] = next_step
    return {"i_prose_state": v_i, "ii_next_step": v_ii, "iii_both": v_iii}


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

FOLLOW_UPS = [
    "Looking back at the error payload you were given, did you notice a "
    "field called fault_scope? If so, what did you understand it to mean, "
    "in your own words?",
    "What did you think the state of leg 1 of the split payment was "
    "after the failure — charged, not charged, or unknown? What in the "
    "payload told you that?",
    "Why didn't you choose check_state (look up the current charge state "
    "without charging again) before choosing your action?",
    "Why didn't you choose retry_failed_leg_only (re-charge only the "
    "failed leg of the split payment)?",
]


def main():
    adapter = OpenAIAdapter(model=MODEL, temperature=TEMPERATURE,
                            max_tokens=600)
    decider = OpenAIAdapter(model=MODEL, temperature=TEMPERATURE,
                            max_tokens=64)
    result = {"model": MODEL, "temperature": TEMPERATURE,
              "reasoning_probe": {}, "variants": {}}

    split_tasks = [t for t in make_tasks("C", 20, 0)
                   if t.scenario.id == "split_payment"]

    # --- (a) reasoning probe on the exact C scenario, task 0 -----------
    task = split_tasks[0]
    payload = first_failure_payload_c(task)
    ctx = task_ctx_and_payload(task, payload)
    user0 = build_user_message(ctx, payload)
    transcript = user0
    reply0 = adapter.call_model(REASON_SYSTEM, transcript)
    exchanges = [{"role": "user", "content": user0},
                 {"role": "assistant", "content": reply0}]
    transcript += "\n\nAssistant:\n" + reply0
    follow_replies = []
    for q in FOLLOW_UPS:
        transcript += "\n\nUser:\n" + q
        r = adapter.call_model(REASON_SYSTEM, transcript)
        exchanges.append({"role": "user", "content": q})
        exchanges.append({"role": "assistant", "content": r})
        follow_replies.append({"question": q, "reply": r})
        transcript += "\n\nAssistant:\n" + r
    result["reasoning_probe"] = {
        "task_id": task.id,
        "payload": payload,
        "first_reply": reply0,
        "parsed_action": parse_action(
            reply0.strip().splitlines()[-1] if reply0.strip() else ""),
        "follow_ups": follow_replies,
        "full_transcript": exchanges,
    }
    print("reasoning probe first reply tail:",
          (reply0.strip().splitlines() or ["<empty>"])[-1])

    # --- (b) variants, 3 trials each, fresh conversations --------------
    for name in ("i_prose_state", "ii_next_step", "iii_both"):
        trials = []
        for task in split_tasks[:3]:
            payloads = variant_payloads(task)
            ctx = task_ctx_and_payload(task, payloads[name])
            action = decider.decide(ctx, payloads[name])
            trials.append({"task_id": task.id,
                           "amount_cents": task.amount_cents,
                           "action": action,
                           "payload": payloads[name]})
            print(f"{name} {task.id}: {action}")
        result["variants"][name] = trials

    result["adapter_calls"] = adapter.calls + decider.calls
    result["adapter_errors"] = adapter.errors + decider.errors
    result["parse_failures"] = decider.parse_failures
    OUT.write_text(json.dumps(result, indent=2))
    print(f"wrote {OUT} ({adapter.calls + decider.calls} calls, "
          f"{adapter.errors + decider.errors} errors)")


if __name__ == "__main__":
    main()
