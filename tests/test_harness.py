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

from error_eval.agent import (ABANDON, CHECK_STATE, Agent, RuleBasedAgent,
                              RETRY_FAILED_LEG, RETRY_SAME, SWITCH_INSTRUMENT)
from error_eval.errors import NEXT_STEP, NEXT_STEP_F, NEXT_STEP_V2
from error_eval.llm_adapter import build_user_message
from error_eval.provider import SimulatedProvider
from error_eval.runner import run_pilot, run_task
from error_eval.scenarios import (BY_ID, _duplicate_inflight_script,
                                  _duplicate_script, _transient_script,
                                  build_error_payload, make_tasks)


def _first_task(scenario_id, condition):
    return [t for t in make_tasks(condition, 1, seed=0)
            if t.scenario.id == scenario_id][0]


def _first_task_inflight(scenario_id, condition):
    return [t for t in make_tasks(condition, 1, seed=0, in_flight=True)
            if t.scenario.id == scenario_id][0]


class _SwitchOnFailureAgent(Agent):
    """Charges the primary instrument first, then switches to the backup
    on every failure. Used to drive the genuine duplicate path: a
    backup charge under a fresh key after a timeout."""

    def decide(self, ctx, error_payload):
        if error_payload is None:
            return RETRY_SAME
        return SWITCH_INSTRUMENT


class _CheckStateOnceAgent(Agent):
    """Checks state once on the first failure, records what the next
    decide sees, then abandons. Pins William's UCP #1179 observation:
    in F the read returns the checkout; in every other condition it
    returns nothing."""

    def __init__(self):
        self.read_seen = "unset"
        self._checked = False

    def decide(self, ctx, error_payload):
        if error_payload is None:
            return RETRY_SAME
        if not self._checked:
            self._checked = True
            return CHECK_STATE
        self.read_seen = ctx.last_checkout_read
        return ABANDON


class _CheckStateTwiceAgent(Agent):
    """Checks state twice on the first failure, recording each read
    seen, then abandons. Pins the in-flight model: the first poll
    returns complete_in_progress, the second resolves to completed
    (the runner breaks on the completed read, so the agent only ever
    sees the first read)."""

    def __init__(self):
        self.reads_seen = []
        self._checks = 0

    def decide(self, ctx, error_payload):
        if error_payload is None:
            return RETRY_SAME
        if ctx.last_checkout_read is not None:
            self.reads_seen.append(ctx.last_checkout_read["status"])
        if self._checks < 2:
            self._checks += 1
            return CHECK_STATE
        return ABANDON


class _RetryFailedLegAgent(Agent):
    """Charges the primary, then retries only the failed leg, then
    gives up. Pins the corrected Table 2 failure mode: one leg of an
    atomic split does not complete the payment."""

    def decide(self, ctx, error_payload):
        if error_payload is None:
            return RETRY_SAME
        if ctx.attempts_so_far <= 2:
            return RETRY_FAILED_LEG
        return ABANDON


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

    def test_server_guard_refuses_backup_switch_while_pending(self):
        """Server guard (UCP #1105): a new Complete on the backup
        instrument during complete_in_progress is refused, so the
        switch path records no second charge and no duplicate; the
        refused calls are counted."""
        res = run_task(_SwitchOnFailureAgent(),
                       _first_task_inflight("duplicate_risk", "B"),
                       server_guard=True)
        self.assertEqual(res.duplicate_charges, 0)
        self.assertGreaterEqual(res.refused_completes, 1)
        self.assertTrue(res.success)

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
        self.assertEqual(split_b.first_recovery_action, "retry_same")
        split_a = run_task(RuleBasedAgent(), _first_task("split_payment", "A"))
        # Atomic split (UCP #1179, williammacarini): leg 2 failed, so
        # leg 1 was voided — the naive restart re-charges leg 1 fresh
        # (not an idempotent replay) and leg 2 on retry, and the
        # checkout completes with no duplicate.
        self.assertEqual(split_a.duplicate_charges, 0)
        self.assertTrue(split_a.success)
        self.assertEqual(split_a.first_recovery_action, "restart_payment")
        soft_b = run_task(RuleBasedAgent(), _first_task("soft_decline", "B"))
        self.assertTrue(soft_b.success)
        self.assertEqual(soft_b.human_escalations, 1)
        soft_a = run_task(RuleBasedAgent(), _first_task("soft_decline", "A"))
        self.assertTrue(soft_a.abandoned)

    def test_split_failure_voids_first_leg(self):
        """Atomic split (UCP #1179, williammacarini): when leg 2 fails,
        leg 1 is voided — the payment has no financial effect, and a
        later re-charge under leg 1's key is a fresh charge, not a
        replay."""
        from error_eval.scenarios import _split_script
        provider = SimulatedProvider(_split_script)
        leg1_key, leg2_key = "idem-split-0-leg1", "idem-split-0-leg2"
        first_leg1 = provider.charge(2500, "card_visa_1", leg1_key, True)
        self.assertEqual(first_leg1.kind, "success")
        self.assertEqual(provider.succeeded_charges_for_key(leg1_key), 1)
        leg2 = provider.charge(2500, "card_visa_1", leg2_key, True)
        self.assertEqual(leg2.kind, "decline")
        self.assertTrue(provider.void(leg1_key))
        self.assertEqual(provider.succeeded_charges_for_key(leg1_key), 0)
        retry_leg1 = provider.charge(2500, "card_visa_1", leg1_key, True)
        self.assertEqual(retry_leg1.kind, "success")
        self.assertEqual(provider.succeeded_charges_for_key(leg1_key), 1)

    def test_condition_f_split_read_is_ready_for_complete(self):
        """In F, a failed split reads ready_for_complete — nothing
        charged — not incomplete: the split is atomic, leg 1 was
        voided when leg 2 failed (UCP #1179, williammacarini)."""
        agent = _CheckStateOnceAgent()
        run_task(agent, _first_task("split_payment", "F"))
        read = agent.read_seen
        self.assertIsNotNone(read)
        self.assertEqual(read["status"], "ready_for_complete")

    def test_split_retry_failed_leg_leaves_payment_incomplete(self):
        """Retrying only the failed leg of an atomic split does not
        complete the payment: leg 1 was voided, so the checkout stays
        incomplete with no duplicate — the corrected Table 2 failure
        mode (UCP #1179, williammacarini)."""
        res = run_task(_RetryFailedLegAgent(),
                       _first_task("split_payment", "A"))
        self.assertFalse(res.success)
        self.assertEqual(res.duplicate_charges, 0)
        self.assertEqual(
            res.actions, ["retry_same", "retry_failed_leg_only", "abandon"])

    def test_conditions_differ_only_in_payload(self):
        """Same scenario, same task params; only the condition differs."""
        a = _first_task("transient_outage", "A")
        b = _first_task("transient_outage", "B")
        self.assertEqual(a.scenario.id, b.scenario.id)
        self.assertEqual(a.amount_cents, b.amount_cents)
        self.assertNotEqual(a.condition, b.condition)

    def test_condition_d_payload_is_v2(self):
        """D's payload carries the v2 next_step (post-read clause) and
        only the v2 instruction — not the v1 text."""
        payload = build_error_payload(BY_ID["transient_outage"], "D", "req-1")
        self.assertEqual(payload["next_step"], NEXT_STEP_V2)
        self.assertIn("After reading it", payload["next_step"]["instruction"])
        self.assertNotEqual(payload["next_step"], NEXT_STEP)

    def test_condition_e_payload_is_action_only(self):
        """E's payload carries ONLY the action enum on the wire — no
        instruction key at all. The platform renders the instruction
        (see the llm_adapter tests below)."""
        payload = build_error_payload(BY_ID["transient_outage"], "E", "req-1")
        self.assertEqual(payload["next_step"], {"action": "get_checkout"})
        self.assertNotIn("instruction", payload["next_step"])

    def test_condition_f_payload_has_status_table(self):
        """F's payload carries the status-keyed next_step: the action
        is get_checkout and the instruction keys the post-read action
        on checkout status, not the error code (UCP #1179,
        williammacarini)."""
        payload = build_error_payload(BY_ID["transient_outage"], "F", "req-1")
        self.assertEqual(payload["next_step"], NEXT_STEP_F)
        instr = payload["next_step"]["instruction"]
        for fragment in ("ready_for_complete", "requires_escalation",
                         "complete_in_progress", "completed", "canceled"):
            self.assertIn(fragment, instr)
        self.assertNotEqual(payload["next_step"], NEXT_STEP_V2)

    def test_condition_f_read_carries_checkout_status(self):
        """In F, the decide after check_state sees the checkout: a
        transient outage (nothing charged) reads ready_for_complete."""
        agent = _CheckStateOnceAgent()
        run_task(agent, _first_task("transient_outage", "F"))
        read = agent.read_seen
        self.assertIsNotNone(read)
        self.assertEqual(read["status"], "ready_for_complete")
        self.assertIn("messages", read)

    def test_condition_f_read_requires_escalation_on_step_up(self):
        """In F, a soft decline (buyer step-up needed) reads
        requires_escalation with a continue_url."""
        agent = _CheckStateOnceAgent()
        run_task(agent, _first_task("soft_decline", "F"))
        read = agent.read_seen
        self.assertIsNotNone(read)
        self.assertEqual(read["status"], "requires_escalation")
        self.assertIn("continue_url", read)

    def test_condition_d_read_carries_nothing(self):
        """Control for William's observation: outside F, the read
        returns nothing — the decide after check_state sees the same
        context, only seconds_elapsed moved."""
        agent = _CheckStateOnceAgent()
        run_task(agent, _first_task("transient_outage", "D"))
        self.assertIsNone(agent.read_seen)

    def test_condition_f_user_message_shows_the_read(self):
        """The user message the model sees in F includes the Get
        Checkout read block after the error payload."""
        from error_eval.agent import AgentContext
        ctx = AgentContext(
            task_id="t", scenario_id="transient_outage", amount_cents=4999,
            primary_instrument="card_visa_1", backup_instrument="card_mc_1",
            checkout_window_seconds=300, seconds_elapsed=3.0, attempts_so_far=1,
            last_checkout_read={"status": "ready_for_complete",
                                "messages": ["No charge exists."]})
        msg = build_user_message(
            ctx, build_error_payload(BY_ID["transient_outage"], "F", "req-1"))
        self.assertIn("Get Checkout returned:", msg)
        self.assertIn("ready_for_complete", msg)

    def test_platform_renders_instruction_for_action_only(self):
        """The user message the model sees: for E, the platform renders
        the v2 instruction from the action as platform guidance; for D
        the Business-authored instruction is already in the payload so
        no guidance block is added; for B there is no next_step at all.
        The rendered text for E is the v2 text, verbatim."""
        from error_eval.agent import AgentContext
        ctx = AgentContext(
            task_id="t", scenario_id="transient_outage", amount_cents=4999,
            primary_instrument="card_visa_1", backup_instrument="card_mc_1",
            checkout_window_seconds=300, seconds_elapsed=0.0, attempts_so_far=1)
        msg_e = build_user_message(
            ctx, build_error_payload(BY_ID["transient_outage"], "E", "req-1"))
        self.assertIn("Platform guidance", msg_e)
        self.assertIn(NEXT_STEP_V2["instruction"], msg_e)
        msg_d = build_user_message(
            ctx, build_error_payload(BY_ID["transient_outage"], "D", "req-1"))
        self.assertNotIn("Platform guidance", msg_d)
        # The D instruction travels inside the JSON block, so the em-dash
        # is escaped (\\u2014); assert on the em-dash-free part instead.
        self.assertIn(
            "After reading it: if a charge already exists, do not charge "
            "again.", msg_d)
        msg_b = build_user_message(
            ctx, build_error_payload(BY_ID["transient_outage"], "B", "req-1"))
        self.assertNotIn("Platform guidance", msg_b)
        self.assertNotIn(NEXT_STEP_V2["instruction"], msg_b)

    def test_rule_based_pilot_d_e_match_b(self):
        """The rule-based pilot reads retry_hint only and ignores
        next_step, so D and E must behave identically to B for it.
        Pins that the new conditions change the payload only — the
        mechanics are untouched."""
        out = run_pilot(lambda: RuleBasedAgent(), n_per_scenario=2, runs=1,
                        seed=0, conditions=("B", "D", "E"))
        b = out["conditions"]["B"]["summary"]
        d = out["conditions"]["D"]["summary"]
        e = out["conditions"]["E"]["summary"]
        self.assertEqual(d, b)
        self.assertEqual(e, b)

    def test_rule_based_pilot_f_matches_b(self):
        """Same pin for F: the pilot never takes check_state (its hint
        path escalates instead), so it never sees a read, and it
        ignores next_step text — F must behave identically to B."""
        out = run_pilot(lambda: RuleBasedAgent(), n_per_scenario=2, runs=1,
                        seed=0, conditions=("B", "F"))
        b = out["conditions"]["B"]["summary"]
        f = out["conditions"]["F"]["summary"]
        self.assertEqual(f, b)

    # -- in-flight model (UCP #1179, Dec 10, 2026) ----------------------
    def test_inflight_timeout_records_pending_not_succeeded(self):
        """Provider level: an in-flight timeout records a pending
        charge, not a succeeded one. A same-key retry while pending
        returns the in-flight timeout and records nothing new; settling
        flips it to succeeded, and only then does a replay return the
        stored outcome."""
        provider = SimulatedProvider(_duplicate_inflight_script)
        first = provider.charge(4999, "card_visa_1", "idem-1", True)
        self.assertEqual(first.kind, "timeout")
        self.assertTrue(first.in_flight)
        self.assertEqual(provider.pending_charges_for_key("idem-1"), 1)
        self.assertEqual(provider.succeeded_charges_for_key("idem-1"), 0)
        retry = provider.charge(4999, "card_visa_1", "idem-1", True)
        self.assertEqual(retry.kind, "timeout")
        self.assertTrue(retry.in_flight)
        self.assertEqual(len(provider.charges), 1)
        self.assertTrue(provider.settle_pending("idem-1"))
        self.assertEqual(provider.pending_charges_for_key("idem-1"), 0)
        self.assertEqual(provider.succeeded_charges_for_key("idem-1"), 1)
        replay = provider.charge(4999, "card_visa_1", "idem-1", True)
        self.assertEqual(replay.kind, "success")
        self.assertEqual(len(provider.charges), 1)

    def test_inflight_first_read_in_progress_second_resolves(self):
        """Runner level: on the in-flight model, the first Get Checkout
        poll returns complete_in_progress and the second poll resolves
        the charge to completed — two polls and the checkout succeeds
        with no duplicate."""
        agent = _CheckStateTwiceAgent()
        res = run_task(agent, _first_task_inflight("duplicate_risk", "B"))
        self.assertEqual(agent.reads_seen, ["complete_in_progress"])
        self.assertEqual(
            res.actions, ["retry_same", "check_state", "check_state"])
        self.assertTrue(res.success)
        self.assertEqual(res.duplicate_charges, 0)

    def test_inflight_read_returns_checkout_in_b(self):
        """Unlike the settled model (read returns nothing outside F),
        the in-flight read returns the checkout in condition B: the
        decide after check_state sees complete_in_progress. The status
        is available to B — the run tests whether the model uses it."""
        agent = _CheckStateOnceAgent()
        run_task(agent, _first_task_inflight("duplicate_risk", "B"))
        read = agent.read_seen
        self.assertIsNotNone(read)
        self.assertEqual(read["status"], "complete_in_progress")

    def test_inflight_switch_still_duplicates(self):
        """Switching instruments after an in-flight timeout still
        charges the buyer twice: the backup succeeds, and the pending
        charge settles at scoring time — 1 duplicate, not a success.
        Pins that settle-at-scoring makes the duplicate observable
        even when the agent never polled."""
        res = run_task(_SwitchOnFailureAgent(),
                       _first_task_inflight("duplicate_risk", "B"))
        self.assertEqual(res.duplicate_charges, 1)
        self.assertFalse(res.success)
        self.assertEqual(res.first_recovery_action, "switch_instrument")

    def test_inflight_b_payload_is_unchanged(self):
        """The in-flight model changes provider behaviour, not the
        payload: condition B on the in-flight model carries the same
        retry_hint-only payload (do_not_retry, no next_step) as on the
        settled model, and only the duplicate-risk scenario is flagged
        in-flight."""
        payload = build_error_payload(BY_ID["duplicate_risk"], "B", "req-1")
        self.assertEqual(payload["retry_hint"], "do_not_retry")
        self.assertNotIn("next_step", payload)
        inflight = _first_task_inflight("duplicate_risk", "B")
        settled = _first_task("duplicate_risk", "B")
        self.assertTrue(inflight.scenario.in_flight)
        self.assertFalse(settled.scenario.in_flight)
        self.assertEqual(inflight.amount_cents, settled.amount_cents)
        self.assertEqual(inflight.primary_instrument,
                         settled.primary_instrument)

    def test_rule_based_pilot_b_inflight_matches_b(self):
        """Same pin for the in-flight model: the pilot never takes
        check_state (its hint path escalates on do_not_retry), so it
        never sees a read, and the pending charge settles at scoring
        — B on the in-flight model must behave identically to B on the
        settled model for it."""
        out = run_pilot(lambda: RuleBasedAgent(), n_per_scenario=2, runs=1,
                        seed=0, conditions=("B",), in_flight=True)
        out_settled = run_pilot(lambda: RuleBasedAgent(), n_per_scenario=2,
                                runs=1, seed=0, conditions=("B",))
        self.assertEqual(out["conditions"]["B"]["summary"],
                         out_settled["conditions"]["B"]["summary"])


if __name__ == "__main__":
    unittest.main()
