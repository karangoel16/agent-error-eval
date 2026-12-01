"""Error payloads: condition A (today's errors) vs condition B (RFC 9457
problem details + retry_hint only) vs condition C (B + prescriptive
next_step, UCP #1179).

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
