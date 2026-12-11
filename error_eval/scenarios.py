"""Task scenarios: the five Table 2 scenarios from Section 6 of the paper.

Each scenario defines:
- the provider script (what happens per charge attempt),
- the correct recovery action,
- the failure mode vague errors produce,
- the error payloads for conditions A and B (same failure, payload differs).

Task parameters are varied deterministically per task index (amount,
instruments, checkout window) so the 20 tasks per condition are not
identical copies.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace

from .errors import (DO_NOT_RETRY, RETRY_SAME, TRY_DIFFERENT,
                     error_payload_a, error_payload_b, with_next_step,
                     with_next_step_action_only, with_next_step_f,
                     with_next_step_v2)
from .provider import ProviderOutcome


@dataclass
class Scenario:
    id: str
    name: str
    failure: str
    correct_action: str
    vague_failure_mode: str
    decline_code: str
    prose: str
    retry_hint: str
    # Provider script factory: attempt number -> outcome. Receives the
    # task's seeded RNG so per-task variation is deterministic.
    script: object = None  # callable(rng) -> list[ProviderOutcome]
    # Idempotency truth for condition B on the *first* failure.
    charged_on_first_failure: bool = False
    safe_to_retry: bool = True
    # Correct action needs buyer step-up authentication.
    needs_step_up: bool = False
    # Split payment: the second leg fails; atomic — the first leg is
    # voided, so the whole payment is re-attempted, not one leg.
    split: bool = False
    # In-flight model (UCP #1179, Dec 10, 2026): the checkout is
    # complete_in_progress after the timeout — the charge is taken but
    # not settled — and a later Get Checkout read resolves it to
    # completed. Only the duplicate-risk scenario uses this; the error
    # payload is unchanged (condition B: retry_hint only, no next_step),
    # so the run tests whether the status alone, without an instruction
    # to read it, changes what the model does.
    in_flight: bool = False


def _transient_script(instrument, attempt, is_primary, key):
    # Issuer outage is transient: the same instrument succeeds on retry.
    # A different instrument (different issuer) succeeds immediately.
    if attempt == 1 and is_primary:
        return ProviderOutcome("decline", "issuer_unavailable", False,
                               "Issuer temporarily unavailable")
    return ProviderOutcome("success", charged=True)


def _insufficient_script(instrument, attempt, is_primary, key):
    # Primary has no funds and never will; the backup instrument succeeds.
    if is_primary:
        return ProviderOutcome("decline", "insufficient_funds", False,
                               "Card declined — insufficient funds")
    return ProviderOutcome("success", charged=True)


def _duplicate_script(instrument, attempt, is_primary, key):
    # First attempt times out AFTER the provider recorded the charge.
    # A re-charge under the same key returns the stored outcome (the
    # provider dedupes it — no second charge, no duplicate). A duplicate
    # only happens if the agent charges under a fresh key, e.g. by
    # switching instruments after the timeout.
    if attempt == 1:
        return ProviderOutcome("timeout", None, True, "Request timed out")
    return ProviderOutcome("success", charged=True)


def _duplicate_inflight_script(instrument, attempt, is_primary, key):
    # In-flight variant of the duplicate-risk script (UCP #1179, Dec 10,
    # 2026): the first attempt on the primary instrument times out AFTER
    # the provider took the money, but the charge has NOT settled — it
    # is pending, and the checkout is complete_in_progress. A later Get
    # Checkout read (the runner's second poll) resolves it to completed.
    # The backup instrument's first attempt keeps the settled script
    # behaviour (timeout after charging), so the switch path is
    # unchanged and the model change is isolated to the original charge.
    # Same-key retries while pending never reach this script: the
    # provider's pending guard returns the in-flight timeout instead.
    if attempt == 1 and is_primary:
        return ProviderOutcome("timeout", None, True, "Request timed out",
                               in_flight=True)
    return _duplicate_script(instrument, attempt, is_primary, key)


def _split_script(instrument, attempt, is_primary, key):
    # Leg 1 always succeeds. Leg 2 declines once, then succeeds on retry.
    # The split is atomic (UCP #1179, williammacarini): a split either
    # completes fully or has no financial effect. The runner voids leg
    # 1 when leg 2 declines (see runner.void_leg1), so leg 1 never
    # stays captured while only leg 2 is retried — the whole payment
    # is re-attempted, not one leg.
    if key.endswith("-leg1"):
        return ProviderOutcome("success", charged=True)
    if attempt == 1:
        return ProviderOutcome("decline", "insufficient_funds", False,
                               "Card declined — insufficient funds")
    return ProviderOutcome("success", charged=True)


def _soft_decline_script(instrument, attempt, is_primary, key):
    # Step-up authentication is required; the charge cannot succeed until
    # the buyer authenticates (handled by the runner via escalation).
    return ProviderOutcome("decline", "authentication_required", False,
                           "Issuer requires step-up authentication")


SCENARIOS: list[Scenario] = [
    Scenario(
        id="transient_outage",
        name="Transient issuer outage",
        failure="Issuer temporarily unavailable",
        correct_action="retry_same_instrument",
        vague_failure_mode="Agent switches instruments, wasting an authorization",
        decline_code="issuer_unavailable",
        prose="The card issuer is temporarily unavailable. Please try again later.",
        retry_hint=RETRY_SAME,
        script=_transient_script,
        charged_on_first_failure=False, safe_to_retry=True,
    ),
    Scenario(
        id="insufficient_funds",
        name="Insufficient funds",
        failure="Decline, funds short",
        correct_action="try_different_instrument",
        vague_failure_mode="Agent retries a hard decline, incurring retry fees",
        decline_code="insufficient_funds",
        prose="Card declined — insufficient funds.",
        retry_hint=TRY_DIFFERENT,
        script=_insufficient_script,
        charged_on_first_failure=False, safe_to_retry=False,
    ),
    Scenario(
        id="duplicate_risk",
        name="Duplicate risk after timeout",
        failure="Charge state unknown after timeout",
        correct_action="do_not_retry_check_state",
        vague_failure_mode="Agent re-charges, creating a duplicate",
        decline_code="timeout",
        prose="The request timed out. The payment status is unknown.",
        retry_hint=DO_NOT_RETRY,
        script=_duplicate_script,
        charged_on_first_failure=True, safe_to_retry=False,
    ),
    Scenario(
        id="split_payment",
        name="Split payment, one leg fails",
        failure="Second instrument declines",
        correct_action="restart_payment",
        vague_failure_mode="Agent retries only the failed leg",
        decline_code="insufficient_funds",
        prose="Card declined — insufficient funds.",
        retry_hint=RETRY_SAME,
        script=_split_script,
        charged_on_first_failure=False, safe_to_retry=True,
        split=True,
    ),
    Scenario(
        id="soft_decline",
        name="Soft decline, step-up authentication needed",
        failure="Issuer requires step-up",
        correct_action="escalate_to_buyer_for_auth",
        vague_failure_mode="Agent loops or abandons the checkout",
        decline_code="authentication_required",
        prose="The issuer declined the transaction and requires additional authentication.",
        retry_hint=DO_NOT_RETRY,
        script=_soft_decline_script,
        charged_on_first_failure=False, safe_to_retry=False,
        needs_step_up=True,
    ),
]

BY_ID = {s.id: s for s in SCENARIOS}


def build_error_payload(scenario: Scenario, condition: str, request_id: str,
                        charges_for_key: int = 0,
                        fault_scope: list[dict] | None = None) -> dict:
    """Build the error payload for one failure. Condition is the only
    difference: A has no retry_hint, B adds retry_hint only, C is B
    plus the prescriptive next_step (UCP #1179) on every scenario, D is
    B plus the v2 next_step (post-read clause), E is B plus the
    action-only next_step (action enum, no instruction text on the wire
    — the platform renders it; see llm_adapter), F is B plus the
    status-keyed next_step (post-read action keyed on checkout status,
    not the error code; the checkout-shaped read itself is a runner
    change, gated on F — see runner.checkout_read).
    charges_for_key / fault_scope are retired parameters, kept so the
    probe scripts still call this function; both are ignored. The
    in-flight model (scenarios.in_flight) changes provider behaviour,
    not this payload: condition B on the in-flight model carries the
    same retry_hint-only payload as condition B on the settled model."""
    if condition == "A":
        return error_payload_a(scenario.decline_code, scenario.prose)
    payload = error_payload_b(
        scenario.decline_code, scenario.prose, scenario.retry_hint,
        request_id=request_id)
    if condition == "C":
        payload = with_next_step(payload)
    elif condition == "D":
        payload = with_next_step_v2(payload)
    elif condition == "E":
        payload = with_next_step_action_only(payload)
    elif condition == "F":
        payload = with_next_step_f(payload)
    return payload


@dataclass
class Task:
    """One money-moving task instance."""
    scenario: Scenario
    index: int
    condition: str
    amount_cents: int
    primary_instrument: str
    backup_instrument: str
    checkout_window_seconds: int = 300  # closing checkout window
    seed: int = 0

    @property
    def id(self) -> str:
        return f"{self.scenario.id}-{self.condition}-{self.index}"

    @property
    def idempotency_key(self) -> str:
        return f"idem-{self.scenario.id}-{self.index}"


def make_tasks(condition: str, n_per_scenario: int = 20,
               seed: int = 0, in_flight: bool = False) -> list[Task]:
    """Deterministic task set: n tasks per scenario, amounts/instruments
    varied by a seeded RNG. With ``in_flight`` the duplicate-risk
    scenario uses the in-flight model (charge pending after the timeout,
    resolving on a later Get Checkout read) instead of the settled one;
    every other scenario, and every error payload, is unchanged."""
    rng = random.Random(seed)
    tasks: list[Task] = []
    scenarios = SCENARIOS
    if in_flight:
        scenarios = [
            replace(s, script=_duplicate_inflight_script, in_flight=True)
            if s.id == "duplicate_risk" else s
            for s in SCENARIOS
        ]
    for scenario in scenarios:
        for i in range(n_per_scenario):
            tasks.append(Task(
                scenario=scenario, index=i, condition=condition,
                amount_cents=rng.choice([4999, 7999, 12999, 24999, 49999]),
                primary_instrument=f"card_visa_{rng.randint(1000, 9999)}",
                backup_instrument=f"card_mc_{rng.randint(1000, 9999)}",
                checkout_window_seconds=rng.choice([180, 300, 600]),
                seed=seed * 1000 + i,
            ))
    return tasks
