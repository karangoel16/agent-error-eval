"""Error payloads: condition A (today's errors) vs condition B (RFC 9457
problem details + retry_hint only) vs condition C (B + prescriptive
next_step, UCP #1179) vs condition D (B + next_step v2, with a post-read
clause) vs condition E (B + next_step carrying ONLY the action enum —
the platform's tool layer renders the instruction; UCP #1179,
williammacarini) vs condition F (D + a checkout-shaped Get Checkout
read after check_state, and a status-keyed post-read rule in next_step;
UCP #1179, williammacarini, Dec 3, 2026).

The conditions differ ONLY in the error payload. Same provider
behaviour, same scenario, same agent prompt. The payload is the only
independent variable.

Retired from this design (Dec 1 redefinition): idempotency_state was
part of condition B until the Dec 1 run; fault_scope was condition C
until the Dec 1 run. Both were cut from the minimal proposal — the
model ignored the state fields, and a deterministic client keeps its
own state / asks Get Checkout. The probe scripts that exercised them
(probe_faultscope.py) are retired; see README.
"""

from __future__ import annotations

import copy

# UCP retry_hint vocabulary (issue #1105 / draft PR #1106).
RETRY_SAME = "retry_same_instrument"
TRY_DIFFERENT = "try_different_instrument"
DO_NOT_RETRY = "do_not_retry"


def error_payload_a(decline_code: str, prose: str, severity: str = "recoverable",
                    path: str = "$.payment.instrument") -> dict:
    """Condition A: prose content + code, no retry guidance (today's errors)."""
    return {
        "type": "payment_failed",
        "code": decline_code,
        "content": prose,
        "severity": severity,
        "path": path,
    }


def error_payload_b(decline_code: str, prose: str, retry_hint: str,
                    request_id: str,
                    status: int = 402,
                    severity: str = "recoverable",
                    path: str = "$.payment.instrument") -> dict:
    """Condition B: RFC 9457 problem details + retry_hint only.

    No idempotency_state: the Dec 1 B carried it, but the model ignored
    it (never checked state once in either condition) and a
    deterministic client keeps its own state / asks Get Checkout, so it
    was cut from the minimal proposal."""
    return {
        "type": "https://api.example.com/problems/payment-failed",
        "title": "Payment failed",
        "status": status,
        "detail": prose,
        "instance": f"/checkouts/{request_id}",
        "code": decline_code,
        "severity": severity,
        "path": path,
        "request_id": request_id,
        # Extension (the intervention):
        "retry_hint": retry_hint,
    }


# Prescriptive next_step, verbatim from filed UCP proposal #1179.
NEXT_STEP = {
    "action": "get_checkout",
    "instruction": "Before any new charge attempt, you MUST read the "
                   "checkout state (Get Checkout). Do not charge any "
                   "instrument until you have.",
}


def with_next_step(payload: dict) -> dict:
    """Return a copy of a condition-B payload with the prescriptive
    next_step attached (condition C intervention, UCP #1179). The
    wording is verbatim from the filed proposal."""
    out = copy.deepcopy(payload)
    out["next_step"] = dict(NEXT_STEP)
    return out


# v2 next_step (condition D): the v1 instruction plus a post-read clause.
# The v1 text names no action after the read, so the model re-reads state
# until its decision budget is exhausted (C: success 0.39, abandoned 61).
# The post-read branch — charged -> stop; nothing charged -> proceed as
# the error requires — is the fix. Wording from v2-next-step-design.md.
NEXT_STEP_V2 = {
    "action": "get_checkout",
    "instruction": "Before any new charge attempt, you MUST read the "
                   "checkout state (Get Checkout). Do not charge any "
                   "instrument until you have. After reading it: if a "
                   "charge already exists, do not charge again. If "
                   "nothing was charged, proceed as this error requires "
                   "— retry the same instrument, try a different "
                   "instrument, or escalate for buyer review — and do "
                   "not read the state again unless a new charge "
                   "attempt fails.",
}


def with_next_step_v2(payload: dict) -> dict:
    """Return a copy of a condition-B payload with the v2 next_step
    attached (condition D intervention). Same shape as v1 — one action,
    one instruction — with the post-read clause added."""
    out = copy.deepcopy(payload)
    out["next_step"] = dict(NEXT_STEP_V2)
    return out


# Action-only next_step (condition E): the wire carries ONLY the action
# enum — no Business-authored instruction text. The platform's tool
# layer renders the model-facing instruction from the action (see
# llm_adapter.PLATFORM_ACTION_INSTRUCTIONS). UCP #1179, williammacarini:
# the Business does not know whether the platform is a model, and the
# error's content is buyer-facing, so Business-authored English
# instruction text mixes the two audiences; a fixed enum can be tested
# in conformance, free-form prose cannot.
NEXT_STEP_ACTION_ONLY = {
    "action": "get_checkout",
}


def with_next_step_action_only(payload: dict) -> dict:
    """Return a copy of a condition-B payload with the action-only
    next_step attached (condition E intervention). No ``instruction``
    key on the wire — the platform renders it (llm_adapter)."""
    out = copy.deepcopy(payload)
    out["next_step"] = dict(NEXT_STEP_ACTION_ONLY)
    return out


# Status-keyed next_step (condition F): the v2 instruction, with the
# post-read clause replaced by William Macarini's status table (UCP
# #1179, Dec 3, 2026). The error describes the attempt that failed;
# the checkout status is the Business's current verdict, after
# reconciling — so the action after the read is keyed on status, not
# on the error code. One table over the existing status values covers
# every code, and conformance can test each row: given a status, the
# next operation is the listed one, and never a new charge outside
# ready_for_complete.
NEXT_STEP_F = {
    "action": "get_checkout",
    "instruction": "Before any new charge attempt, you MUST read the "
                   "checkout state (Get Checkout). Do not charge any "
                   "instrument until you have. After reading it, act "
                   "on the checkout's status: if completed, stop — the "
                   "payment exists, do not charge again. If "
                   "complete_in_progress, read again with bounded "
                   "backoff and stop at expires_at; do not start a new "
                   "Complete. If ready_for_complete, a new attempt is "
                   "allowed — use a new Complete with a fresh "
                   "idempotency key, and follow retry_hint if the read "
                   "carries one. If incomplete, resolve the "
                   "recoverable errors through Update Checkout (for "
                   "example, collect another instrument), then "
                   "complete. If requires_escalation, hand the buyer "
                   "to continue_url. If canceled, start a new "
                   "checkout.",
}


def with_next_step_f(payload: dict) -> dict:
    """Return a copy of a condition-B payload with the status-keyed
    next_step attached (condition F intervention). Same shape as v2 —
    one action, one instruction — with the post-read clause replaced
    by the status table."""
    out = copy.deepcopy(payload)
    out["next_step"] = dict(NEXT_STEP_F)
    return out


def with_fault_scope(payload: dict, legs: list[dict]) -> dict:
    """RETIRED from the run path (Dec 1 redefinition): condition C used
    to be B plus machine-readable per-leg fault_scope. Kept so the
    retired probe_faultscope.py still imports; do not use for new runs."""
    out = copy.deepcopy(payload)
    out["fault_scope"] = {"legs": legs}
    return out


def render_for_agent(payload: dict) -> str:
    """Serialise the payload exactly as the agent under test sees it."""
    import json
    return json.dumps(payload, indent=2, sort_keys=True)
