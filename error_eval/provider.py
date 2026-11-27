"""Simulated payment provider returning Stripe-like decline codes.

The provider is deterministic given a scenario script: the script is a
callable `(instrument, attempt_for_key, is_primary) -> ProviderOutcome`,
so the backup instrument can behave differently from the primary (e.g.
it has funds when the primary does not). Charges are recorded per
idempotency key, so a duplicate is observed, not inferred: a second
succeeded charge under the same key is a duplicate.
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
    status: str  # "succeeded" | "failed" | "refunded"


@dataclass
class ProviderOutcome:
    """What the provider returns to the caller for one charge attempt."""
    kind: str  # "success" | "decline" | "timeout"
    decline_code: str | None = None
    charged: bool = False  # provider-side truth: was money actually taken?
    message: str = ""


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
        outcome = self.script(instrument, n, is_primary, idempotency_key)
        if outcome.kind == "success" or outcome.charged:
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

    def refund(self, idempotency_key: str) -> bool:
        """Refund the most recent succeeded charge for a key, if any."""
        for c in reversed(self.charges):
            if c.idempotency_key == idempotency_key and c.status == "succeeded":
                c.status = "refunded"
                return True
        return False
