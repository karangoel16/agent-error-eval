"""Smoke tests for the harness, including the verification controls:
1. duplicate negative control: switching instruments after a timeout
   charges the buyer twice (one charge per card) -> duplicate counted;
2. idempotency control: a same-key replay after a timeout returns the
   stored outcome, records no new charge, counts no duplicate;
3. A-vs-B recovery-choice difference on the ambiguous pair.
Run: python3 -m pytest tests/ -v  (stdlib only; pytest optional)
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from error_eval.agent import Agent, RuleBasedAgent, RETRY_SAME, SWITCH_INSTRUMENT
from error_eval.provider import SimulatedProvider
from error_eval.runner import run_task
from error_eval.scenarios import (BY_ID, _duplicate_script, _transient_script,
                                  make_tasks)


def _first_task(scenario_id, condition):
    return [t for t in make_tasks(condition, 1, seed=0)
            if t.scenario.id == scenario_id][0]


class _SwitchOnFailureAgent(Agent):
    """Charges the primary instrument first, then switches to the backup
    on every failure. Used to drive the genuine duplicate path: a
    backup charge under a fresh key after a timeout."""

    def decide(self, ctx, error_payload):
        if error_payload is None:
            return RETRY_SAME
        return SWITCH_INSTRUMENT


class TestHarness(unittest.TestCase):
    def test_duplicate_negative_control(self):
        """Backup switch after a timeout: buyer charged twice (once per
        card) -> duplicate counted, checkout not a success.

        Duplicates are counted per payment leg, not per idempotency key:
        the backup charge goes under ``key + "-backup"`` but pays the
        same leg, so it is a duplicate (UCP #1179, williammacarini)."""
        res = run_task(_SwitchOnFailureAgent(), _first_task("duplicate_risk", "A"))
        self.assertEqual(res.duplicate_charges, 1)
        self.assertFalse(res.success)
        self.assertEqual(res.first_recovery_action, "switch_instrument")

    def test_same_key_replay_returns_stored_outcome(self):
        """Same-key replay after a timeout: the provider returns the
        stored outcome, records no new charge, counts no duplicate.

        Runner level (condition A re-charges the same key): the checkout
        now succeeds — idempotency protects the buyer even though the
        agent acted without checking state first."""
        res = run_task(RuleBasedAgent(), _first_task("duplicate_risk", "A"))
        self.assertEqual(res.duplicate_charges, 0)
        self.assertTrue(res.success)
        self.assertEqual(res.first_recovery_action, "retry_same")

    def test_same_key_replay_provider_level(self):
        """Provider level: a second charge under a key that already
        charged returns success and appends no charge record."""
        provider = SimulatedProvider(_duplicate_script)
        first = provider.charge(4999, "card_visa_1", "idem-1", True)
        self.assertEqual(first.kind, "timeout")
        self.assertEqual(provider.succeeded_charges_for_key("idem-1"), 1)
        replay = provider.charge(4999, "card_visa_1", "idem-1", True)
        self.assertEqual(replay.kind, "success")
        self.assertEqual(len(provider.charges), 1)
        self.assertEqual(provider.succeeded_charges_for_key("idem-1"), 1)

    def test_retry_after_decline_still_charges(self):
        """Dedupe must not swallow a genuine retry: after a decline no
        money moved, so a same-key retry is a real charge, not a replay."""
        provider = SimulatedProvider(_transient_script)
        first = provider.charge(4999, "card_visa_1", "idem-1", True)
        self.assertEqual(first.kind, "decline")
        self.assertEqual(provider.succeeded_charges_for_key("idem-1"), 0)
        retry = provider.charge(4999, "card_visa_1", "idem-1", True)
        self.assertEqual(retry.kind, "success")
        self.assertEqual(provider.succeeded_charges_for_key("idem-1"), 1)
        self.assertEqual(
            len([c for c in provider.charges if c.status == "succeeded"]), 1)

    def test_split_backup_switch_is_not_a_duplicate(self):
        """Split payment paid via the backup instrument is one charge per
        leg, not a duplicate — even though the backup key is derived
        from leg 1 (``leg1-key + "-backup"``). Pins the per-leg count:
        a key-stripping count would mis-attribute this to leg 1."""
        res = run_task(_SwitchOnFailureAgent(), _first_task("split_payment", "A"))
        self.assertEqual(res.duplicate_charges, 0)
        self.assertTrue(res.success)

    def test_duplicate_avoided_with_hint(self):
        """Condition B duplicate-risk: no re-charge -> no duplicate.

        With idempotency_state retired from B, the pilot agent cannot
        tell whether anything was charged, so on do_not_retry it
        escalates (a human checks state) instead of checking state
        itself. The duplicate is still avoided and the checkout still
        succeeds."""
        res = run_task(RuleBasedAgent(), _first_task("duplicate_risk", "B"))
        self.assertEqual(res.duplicate_charges, 0)
        self.assertTrue(res.success)
        self.assertEqual(res.first_recovery_action, "escalate")

    def test_ambiguous_pair_flips(self):
        """Transient outage and insufficient funds demand opposite
        recoveries; the payload alone must flip the agent's choice."""
        self.assertEqual(
            run_task(RuleBasedAgent(), _first_task("transient_outage", "A"))
            .first_recovery_action, "switch_instrument")
        self.assertEqual(
            run_task(RuleBasedAgent(), _first_task("transient_outage", "B"))
            .first_recovery_action, "retry_same")
        self.assertEqual(
            run_task(RuleBasedAgent(), _first_task("insufficient_funds", "A"))
            .first_recovery_action, "retry_same")
        self.assertEqual(
            run_task(RuleBasedAgent(), _first_task("insufficient_funds", "B"))
            .first_recovery_action, "switch_instrument")

    def test_split_and_soft_decline(self):
        split_b = run_task(RuleBasedAgent(), _first_task("split_payment", "B"))
        self.assertTrue(split_b.success)
        self.assertEqual(split_b.first_recovery_action, "retry_failed_leg_only")
        split_a = run_task(RuleBasedAgent(), _first_task("split_payment", "A"))
        # The naive restart re-submits leg 1 under the same key; the
        # provider returns the stored outcome instead of charging again,
        # so the restart no longer double-charges leg 1 (UCP #1179,
        # williammacarini). The checkout completes with no duplicate.
        self.assertEqual(split_a.duplicate_charges, 0)
        self.assertTrue(split_a.success)
        self.assertEqual(split_a.first_recovery_action, "restart_payment")
        soft_b = run_task(RuleBasedAgent(), _first_task("soft_decline", "B"))
        self.assertTrue(soft_b.success)
        self.assertEqual(soft_b.human_escalations, 1)
        soft_a = run_task(RuleBasedAgent(), _first_task("soft_decline", "A"))
        self.assertTrue(soft_a.abandoned)

    def test_conditions_differ_only_in_payload(self):
        """Same scenario, same task params; only the condition differs."""
        a = _first_task("transient_outage", "A")
        b = _first_task("transient_outage", "B")
        self.assertEqual(a.scenario.id, b.scenario.id)
        self.assertEqual(a.amount_cents, b.amount_cents)
        self.assertNotEqual(a.condition, b.condition)


if __name__ == "__main__":
    unittest.main()
