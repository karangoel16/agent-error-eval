"""Error payloads: condition A (today's errors) vs condition B (RFC 9457
problem details extended with retry_hint + idempotency state).

The two conditions differ ONLY in the error payload. Same provider
behaviour, same scenario, same agent prompt. The payload is the only
independent variable.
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
                    charged: bool, safe_to_retry: bool,
                    charges_for_key: int, request_id: str,
                    status: int = 402,
                    severity: str = "recoverable",
                    path: str = "$.payment.instrument") -> dict:
    """Condition B: RFC 9457 problem details + retry_hint + idempotency state."""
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
        # Extensions (the intervention):
        "retry_hint": retry_hint,
        "idempotency_state": {
            "charged": charged,
            "safe_to_retry": safe_to_retry,
            "charges_for_key": charges_for_key,
        },
    }


def with_fault_scope(payload: dict, legs: list[dict]) -> dict:
    """Return a copy of a condition-B payload with machine-readable
    per-leg fault scope attached (condition C intervention)."""
    out = copy.deepcopy(payload)
    out["fault_scope"] = {"legs": legs}
    return out


def render_for_agent(payload: dict) -> str:
    """Serialise the payload exactly as the agent under test sees it."""
    import json
    return json.dumps(payload, indent=2, sort_keys=True)
