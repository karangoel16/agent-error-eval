"""Simulated payment provider returning Stripe-like decline codes.

The provider is deterministic given a scenario script: the script is a
callable `(instrument, attempt_for_key, is_primary) -> ProviderOutcome`,
so the backup instrument can behave differently from the primary (e.g.
it has funds when the primary does not). Charges are recorded in a
ledger; a duplicate is observed, not inferred: a second succeeded
charge for the same payment leg, under any key or instrument, is a
duplicate. A retry under a key the provider already charged returns
the stored outcome instead of charging again (UCP idempotency: after
a Complete with no response the Platform MAY resubmit the identical
request with the same key; the Business returns the stored outcome).
"""

from __future__ import annotations

from dataclasses import dataclass


# Modeled costs (USD), from card-network reattempt-fee rules, not observed.
RETRY_FEE_PER_ATTEMPT = 0.30   # fee per failed re-attempt of a hard decline
AUTH_COST_PER_ATTEMPT = 0.10   # authorization cost per charge attempt


@dataclass
class ChargeRecord:
    idempotency_key: str
    instrument: str
    amount_cents: int
    status: str  # "succeeded" | "failed" | "refunded" | "voided" | "pending"
    # "pending" is an in-flight charge: the provider has taken the money
    # but the checkout has not settled yet (UCP #1179 in-flight model).
    # It counts as a succeeded charge once settled, never while pending.


@dataclass
class ProviderOutcome:
    """What the provider returns to the caller for one charge attempt."""
    kind: str  # "success" | "decline" | "timeout"
    decline_code: str | None = None
    charged: bool = False  # provider-side truth: was money actually taken?
    message: str = ""
    in_flight: bool = False  # charged, but not settled yet — the checkout
    # is complete_in_progress; a later Get Checkout read resolves it
    # to completed (UCP #1179 in-flight model).


class SimulatedProvider:
    """A payment provider whose behaviour is scripted per scenario.

    A timeout outcome records a successful charge provider-side (the
    money moved) while telling the caller nothing — the duplicate-risk
    scenario. The caller can only learn the truth by checking state.
    """

    def __init__(self, script):
        self.script = script  # (instrument, attempt_for_key, is_primary, key) -> outcome
        self.charges: list[ChargeRecord] = []
        self.attempts_by_key: dict[str, int] = {}

    def charge(self, amount_cents: int, instrument: str,
               idempotency_key: str, is_primary: bool) -> ProviderOutcome:
        n = self.attempts_by_key.get(idempotency_key, 0) + 1
        self.attempts_by_key[idempotency_key] = n
        if self.succeeded_charges_for_key(idempotency_key) > 0:
            # Idempotent replay: this key already charged (e.g. the first
            # attempt timed out after the money moved). Return the stored
            # outcome without recording a new charge, so the replay is
            # not a duplicate. A retry after a decline is NOT a replay
            # (no money moved), so it still goes through the script.
            return ProviderOutcome(
                "success", charged=True,
                message="Replayed idempotent request — returning stored outcome")
        if self.pending_charges_for_key(idempotency_key) > 0:
            # In-flight replay: this key already has a charge that has
            # not settled yet (UCP #1179 in-flight model). Resubmitting
            # the same key learns nothing new and records no second
            # charge — the caller must poll Get Checkout until the
            # checkout resolves to completed.
            return ProviderOutcome(
                "timeout", None, True, "Request still in flight",
                in_flight=True)
        outcome = self.script(instrument, n, is_primary, idempotency_key)
        if outcome.in_flight:
            # Charged but not settled: the money moved, the checkout is
            # complete_in_progress. Recorded as pending, not succeeded,
            # so it is not a duplicate yet — it becomes one (if a second
            # instrument also charged) once it settles.
            self.charges.append(ChargeRecord(idempotency_key, instrument,
                                             amount_cents, "pending"))
        elif outcome.kind == "success" or outcome.charged:
            self.charges.append(ChargeRecord(idempotency_key, instrument,
                                             amount_cents, "succeeded"))
        elif outcome.kind == "decline":
            self.charges.append(ChargeRecord(idempotency_key, instrument,
                                             amount_cents, "failed"))
        return outcome

    def charges_for_key(self, idempotency_key: str) -> list[ChargeRecord]:
        return [c for c in self.charges
                if c.idempotency_key == idempotency_key]

    def succeeded_charges_for_key(self, idempotency_key: str) -> int:
        return sum(1 for c in self.charges_for_key(idempotency_key)
                   if c.status == "succeeded")

    def pending_charges_for_key(self, idempotency_key: str) -> int:
        """In-flight (unsettled) charges for a key — money taken, checkout
        not yet completed (UCP #1179 in-flight model)."""
        return sum(1 for c in self.charges_for_key(idempotency_key)
                   if c.status == "pending")

    def settle_pending(self, idempotency_key: str) -> bool:
        """Settle the most recent pending charge for a key: the in-flight
        checkout resolves to completed. Returns True if one settled."""
        for c in reversed(self.charges):
            if c.idempotency_key == idempotency_key and c.status == "pending":
                c.status = "succeeded"
                return True
        return False

    def settle_all_pending(self) -> int:
        """Settle every pending charge. An in-flight charge is money that
        will move; settling at scoring time makes a duplicate observable
        even if the agent never polled Get Checkout (UCP #1179
        in-flight model). Returns how many settled."""
        n = 0
        for c in self.charges:
            if c.status == "pending":
                c.status = "succeeded"
                n += 1
        return n

    def refund(self, idempotency_key: str) -> bool:
        """Refund the most recent succeeded charge for a key, if any."""
        for c in reversed(self.charges):
            if c.idempotency_key == idempotency_key and c.status == "succeeded":
                c.status = "refunded"
                return True
        return False

    def void(self, idempotency_key: str) -> bool:
        """Void the most recent succeeded charge for a key, if any.

        A void is an authorization reversal, not a refund of captured
        funds: the money never moved. Split payments are atomic (UCP
        #1179, williammacarini): when one leg fails, the other leg's
        charge is voided, so the payment has no financial effect and a
        later re-charge under the same key is a fresh charge, not a
        replay — the idempotent-replay guard only fires while a
        succeeded charge stands."""
        for c in reversed(self.charges):
            if c.idempotency_key == idempotency_key and c.status == "succeeded":
                c.status = "voided"
                return True
        return False
