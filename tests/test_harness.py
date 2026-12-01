"""Smoke tests for the harness, including the two verification controls:
1. duplicate negative control (condition A re-charge creates a duplicate),
2. A-vs-B recovery-choice difference on the ambiguous pair.
Run: python3 -m pytest tests/ -v  (stdlib only; pytest optional)
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from error_eval.agent import RuleBasedAgent
from error_eval.runner import run_task
from error_eval.scenarios import BY_ID, make_tasks


def _first_task(scenario_id, condition):
    return [t for t in make_tasks(condition, 1, seed=0)
            if t.scenario.id == scenario_id][0]


class TestHarness(unittest.TestCase):
    def test_duplicate_negative_control(self):
        """Condition A duplicate-risk: agent re-charges -> duplicate counted."""
        res = run_task(RuleBasedAgent(), _first_task("duplicate_risk", "A"))
        self.assertEqual(res.duplicate_charges, 1)
        self.assertFalse(res.success)
        self.assertEqual(res.first_recovery_action, "retry_same")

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
        self.assertEqual(split_a.duplicate_charges, 1)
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
