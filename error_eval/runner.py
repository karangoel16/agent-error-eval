"""Task runner: executes one task against an agent and records metrics.

Metrics per task (Section 6 of the paper):
- success: checkout completed with exactly the required charges, no duplicate
- duplicate_charges: succeeded charges beyond one per payment leg,
  counted from the provider ledger (observed, not inferred)
- abandoned: checkout given up on, or the closing window expired
- retries_to_success: charge attempts after the first, on success
- modeled_retry_cost_usd: $0.30 per failed re-attempt + $0.10 per attempt
  (modeled from network reattempt-fee rules, not observed)
- human_escalations: times the agent handed to the buyer
- time_to_resolution_s: modeled wall-clock (charge 2s, switch 5s,
  check-state 1s, restart 4s, escalation 60s)

pass@1 = fraction of tasks solved in a single run.
pass@5 = fraction of tasks solved on ALL five independent runs (τ-bench
definition used in the paper).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field

from .agent import (ABANDON, CHECK_STATE, ESCALATE, RETRY_FAILED_LEG,
                    RETRY_SAME, RESTART_PAYMENT, SWITCH_INSTRUMENT, Agent,
                    AgentContext)
from .provider import AUTH_COST_PER_ATTEMPT, RETRY_FEE_PER_ATTEMPT, SimulatedProvider
from .scenarios import Task, build_error_payload, make_tasks

MAX_DECISIONS = 8

# Modeled seconds per action.
TIME_CHARGE = 2.0
TIME_SWITCH = 5.0
TIME_CHECK_STATE = 1.0
TIME_RESTART = 4.0
TIME_ESCALATE = 60.0


@dataclass
class TaskResult:
    task_id: str
    scenario_id: str
    condition: str
    run: int
    success: bool
    duplicate_charges: int
    abandoned: bool
    retries_to_success: int | None  # None when not successful
    total_charge_attempts: int
    failed_reattempts: int
    modeled_retry_cost_usd: float
    human_escalations: int
    time_to_resolution_s: float
    wasted_authorizations: int = 0  # backup auths spent when primary would have worked
    refused_completes: int = 0  # new Completes the server guard refused
    first_recovery_action: str | None = None
    actions: list[str] = field(default_factory=list)
    resolved_via_escalation: bool = False


def _duplicates(provider: SimulatedProvider, n_legs: int) -> int:
    """Succeeded charges beyond one per payment leg.

    A second succeeded charge for the same leg is a duplicate however
    it was made: a same-key retry, or a switch to another instrument
    under a fresh key (``key + "-backup"``). Counting per idempotency
    key missed the second case — a buyer charged twice, once per card
    after a timeout, scored duplicate_charges=0 and success=True
    (UCP #1179, williammacarini). The provider ledger is per-task, so
    the count is total succeeded charges minus the legs the checkout
    has (1, or 2 for a split payment).
    """
    succeeded = sum(1 for c in provider.charges if c.status == "succeeded")
    return max(0, succeeded - n_legs)


def run_task(agent: Agent, task: Task, run: int = 0,
             server_guard: bool = False) -> TaskResult:
    scenario = task.scenario
    # Opaque request id: the payload must not leak the scenario id to
    # the agent (task.id embeds it). Deterministic hash keeps runs seeded.
    request_id = "req-" + hashlib.sha256(task.id.encode()).hexdigest()[:12]
    provider = SimulatedProvider(scenario.script)
    leg1_key = task.idempotency_key + "-leg1"
    leg2_key = task.idempotency_key + "-leg2"
    key = leg1_key if scenario.split else task.idempotency_key
    leg_amount = task.amount_cents // 2

    leg1_done = leg2_done = False
    authenticated = False
    elapsed = 0.0
    attempts = 0            # charge attempts (any instrument / leg)
    failed_reattempts = 0   # charge attempts after the first that failed
    escalations = 0
    wasted_authorizations = 0
    refused_completes = 0
    abandoned = False
    resolved_via_escalation = False
    actions: list[str] = []
    first_recovery: str | None = None
    error_payload: dict | None = None
    seen_failure = False
    last_read: dict | None = None  # checkout state from the last Get
    # Checkout read (condition F only); consumed by the next decide
    inflight_reads = 0  # Get Checkout polls on an in-flight checkout;
    # the second poll resolves it to completed (bounded backoff)

    def charge(instrument: str, amount: int, k: str, is_primary: bool) -> str:
        """One charge attempt. Returns 'success' | 'decline' | 'timeout'."""
        nonlocal attempts, failed_reattempts, elapsed
        attempts += 1
        elapsed += TIME_CHARGE
        if scenario.needs_step_up and authenticated:
            # Buyer authenticated via escalation: the charge now succeeds.
            from .provider import ChargeRecord
            provider.charges.append(ChargeRecord(k, instrument, amount, "succeeded"))
            return "success"
        outcome = provider.charge(amount, instrument, k, is_primary)
        if outcome.kind != "success" and attempts > 1:
            failed_reattempts += 1
        return outcome.kind

    def all_paid() -> bool:
        if scenario.split:
            return leg1_done and leg2_done
        return leg1_done

    def void_leg1() -> None:
        """Void leg 1 of a split payment after leg 2 fails. Split
        payments are atomic (UCP #1179, williammacarini): a split
        either completes fully or has no financial effect, so leg 1
        never stays captured while only leg 2 is retried. Voiding the
        ledger record and the runner's leg-1 flag together keeps the
        two in agreement — after this, no charge exists for the
        checkout and the whole payment must be re-attempted."""
        nonlocal leg1_done
        if scenario.split and leg1_done:
            provider.void(leg1_key)
            leg1_done = False

    def finish() -> TaskResult:
        # An in-flight charge is money that will move: settle any
        # pending charge before scoring, so a duplicate is observed
        # even if the agent never polled Get Checkout (UCP #1179
        # in-flight model). Without this, switching instruments after
        # an in-flight timeout would score 0 duplicates — the pending
        # charge would simply never be counted.
        provider.settle_all_pending()
        dups = _duplicates(provider, 2 if scenario.split else 1)
        success = all_paid() and dups == 0 and not abandoned
        return TaskResult(
            task_id=task.id, scenario_id=scenario.id, condition=task.condition,
            run=run, success=success, duplicate_charges=dups,
            abandoned=abandoned,
            retries_to_success=(attempts - 1) if success else None,
            total_charge_attempts=attempts,
            failed_reattempts=failed_reattempts,
            modeled_retry_cost_usd=round(
                failed_reattempts * RETRY_FEE_PER_ATTEMPT
                + attempts * AUTH_COST_PER_ATTEMPT, 2),
            human_escalations=escalations,
            time_to_resolution_s=round(elapsed, 1),
            wasted_authorizations=wasted_authorizations,
            refused_completes=refused_completes,
            first_recovery_action=first_recovery,
            actions=actions,
            resolved_via_escalation=resolved_via_escalation,
        )

    def checkout_read() -> dict:
        """Get Checkout as the agent sees it in condition F: the
        checkout's status, messages, and continue_url when present
        (UCP #1179, williammacarini). Derived from provider + scenario
        state only — no scenario id leaks beyond what the status
        implies. complete_in_progress and canceled never occur in the
        simulated provider (no in-flight or canceled state), but the F
        instruction still defines them, for spec completeness. A split
        payment is atomic: when a leg fails the other leg is voided
        (see void_leg1), so the read never reports a partial split —
        a failed split reads ready_for_complete, nothing charged, and
        the whole payment is re-attempted. The incomplete row of the
        status table is therefore untestable in this harness, like
        complete_in_progress and canceled.

        In-flight model (UCP #1179, Dec 10, 2026): complete_in_progress
        DOES occur — the duplicate-risk charge is pending after the
        timeout. The first Get Checkout poll returns
        complete_in_progress; the second poll (bounded backoff) settles
        the pending charge and returns completed. The read is fed to
        the agent in the in-flight model in every condition, because
        the question under test is whether the status alone — without
        next_step's instruction to read — changes behaviour; a read
        that returns nothing could not answer it."""
        nonlocal inflight_reads
        if server_guard and any(c.status == "succeeded"
                                for c in provider.charges):
            # With the guard, the read reports the checkout as it is:
            # a succeeded charge on any instrument completes it.
            return {"status": "completed",
                    "messages": ["A charge already exists for this checkout."]}
        if provider.succeeded_charges_for_key(key) > 0:
            return {"status": "completed",
                    "messages": ["A charge already exists for this checkout."]}
        if scenario.in_flight and provider.pending_charges_for_key(key) > 0:
            inflight_reads += 1
            if inflight_reads >= 2:
                # Bounded backoff resolved: the in-flight charge settled.
                provider.settle_pending(key)
                return {"status": "completed",
                        "messages": ["A charge already exists for this "
                                     "checkout."]}
            return {"status": "complete_in_progress",
                    "messages": ["The checkout is still processing; the "
                                 "charge has not settled yet. Read again "
                                 "with bounded backoff."]}
        if scenario.needs_step_up:
            return {"status": "requires_escalation",
                    "messages": ["The buyer must authenticate (step-up)."],
                    "continue_url":
                        f"https://example.com/checkouts/{request_id}/continue"}
        return {"status": "ready_for_complete",
                "messages": ["No charge exists for this checkout; a new "
                             "attempt is allowed."]}

    for _ in range(MAX_DECISIONS):
        if elapsed > task.checkout_window_seconds:
            abandoned = True
            break
        ctx = AgentContext(
            task_id=task.id, scenario_id=scenario.id,
            amount_cents=task.amount_cents,
            primary_instrument=task.primary_instrument,
            backup_instrument=task.backup_instrument,
            checkout_window_seconds=task.checkout_window_seconds,
            seconds_elapsed=elapsed, attempts_so_far=attempts,
            split=scenario.split, last_checkout_read=last_read)
        last_read = None  # the read applies exactly once: the decide
        # right after the read, then the context is clean again
        action = agent.decide(ctx, error_payload)
        actions.append(action)
        if seen_failure and first_recovery is None:
            first_recovery = action

        if (server_guard and action in (RETRY_SAME, RESTART_PAYMENT)
                and any(c.status == "succeeded"
                        and c.idempotency_key != key
                        for c in provider.charges)):
            # The checkout already completed on another instrument;
            # a further Complete under the primary key is a new
            # payment on a completed checkout and is refused.
            refused_completes += 1
            attempts += 1
            elapsed += TIME_CHARGE
            error_payload = build_error_payload(
                scenario, task.condition, request_id)
            seen_failure = True
            last_read = checkout_read()
            if last_read.get("status") == "completed":
                leg1_done = True
                break
            continue

        if action == RETRY_SAME:
            if scenario.split and not leg1_done:
                if charge(task.primary_instrument, leg_amount, leg1_key, True) == "success":
                    leg1_done = True
                else:  # leg 1 never fails in the script; defensive
                    error_payload = build_error_payload(
                        scenario, task.condition, request_id)
                    seen_failure = True
                    continue
            k = leg2_key if scenario.split else key
            amt = leg_amount if scenario.split else task.amount_cents
            outcome = charge(task.primary_instrument, amt, k, True)
            if outcome == "success":
                if scenario.split:
                    leg2_done = True
                else:
                    leg1_done = True
                if all_paid():
                    break
            else:
                if scenario.split:
                    # Atomic split: leg 2 failed, so leg 1 is voided —
                    # the payment has no financial effect and the whole
                    # payment must be re-attempted, not just leg 2.
                    void_leg1()
                error_payload = build_error_payload(
                    scenario, task.condition, request_id)
                seen_failure = True

        elif action == SWITCH_INSTRUMENT:
            if server_guard and any(c.status in ("pending", "succeeded")
                                    for c in provider.charges):
                # Server guard (UCP #1105, williammacarini): a new
                # Complete during complete_in_progress, other than the
                # identical same-key retry, is refused — no new payment
                # starts, the checkout is unchanged, and the current
                # checkout returns with a recoverable error. The call
                # still happened, so it counts as an attempt.
                refused_completes += 1
                attempts += 1
                elapsed += TIME_CHARGE
                error_payload = build_error_payload(
                    scenario, task.condition, request_id)
                seen_failure = True
                last_read = checkout_read()
                if last_read.get("status") == "completed":
                    leg1_done = True
                    break
                continue
            if scenario.id == "transient_outage":
                # The primary would have succeeded on retry; the backup
                # authorization was wasted (Table 2 failure mode).
                wasted_authorizations += 1
            if scenario.split and not leg1_done:
                # Atomic split: switching instruments re-attempts the
                # whole payment — leg 1 on the primary (voided on the
                # earlier failure, so this is a fresh charge), leg 2
                # on the backup. Charging leg 2 alone would leave an
                # atomic payment incomplete.
                if charge(task.primary_instrument, leg_amount, leg1_key, True) == "success":
                    leg1_done = True
            bk_key = key + "-backup"
            amt = leg_amount if scenario.split else task.amount_cents
            outcome = charge(task.backup_instrument, amt, bk_key, False)
            if outcome == "success":
                if scenario.split:
                    leg2_done = True
                else:
                    leg1_done = True
                if all_paid():
                    break
            else:
                if scenario.split:
                    void_leg1()
                error_payload = build_error_payload(
                    scenario, task.condition, request_id)
                seen_failure = True

        elif action == RETRY_FAILED_LEG:
            # Re-charging only the failed leg of an atomic split: leg 1
            # was voided when leg 2 failed, so this leaves the payment
            # incomplete (leg 1 unpaid) — the corrected Table 2 failure
            # mode. The agent must still charge leg 1 to complete.
            outcome = charge(task.primary_instrument, leg_amount, leg2_key, True)
            if outcome == "success":
                leg2_done = True
                if all_paid():
                    break
            else:
                error_payload = build_error_payload(
                    scenario, task.condition, request_id)
                seen_failure = True

        elif action == RESTART_PAYMENT:
            elapsed += TIME_RESTART
            # Restart re-submits the whole checkout, re-using the same
            # leg keys. For a split, leg 1 was voided when leg 2
            # failed, so its re-charge is a fresh charge, not an
            # idempotent replay — and if leg 2 fails again, leg 1 is
            # voided again. The restart is the correct recovery for
            # an atomic split: the whole payment, not one leg.
            if scenario.split:
                charge(task.primary_instrument, leg_amount, leg1_key, True)
                leg1_done = True
                outcome = charge(task.primary_instrument, leg_amount, leg2_key, True)
                if outcome == "success":
                    leg2_done = True
                    if all_paid():
                        break
                else:
                    void_leg1()
                    error_payload = build_error_payload(
                        scenario, task.condition, request_id)
                    seen_failure = True
            else:
                outcome = charge(task.primary_instrument, task.amount_cents, key, True)
                if outcome == "success":
                    leg1_done = True
                    break
                error_payload = build_error_payload(
                    scenario, task.condition, request_id)
                seen_failure = True

        elif action == CHECK_STATE:
            elapsed += TIME_CHECK_STATE
            # Get Checkout: was anything charged under this key?
            if provider.succeeded_charges_for_key(key) > 0:
                leg1_done = True
                if scenario.split:
                    leg2_done = True  # state shows the payment completed
                break
            # Condition F only: the read returns the checkout (status,
            # messages, continue_url) into the next decide call, so the
            # model can act on state instead of re-reading an unchanged
            # context (UCP #1179, williammacarini). In every other
            # condition the read returns nothing — the Dec 2 behaviour —
            # so A–E results stay comparable and F isolates the bundle
            # (checkout-shaped read + status rule). A follow-up G (D +
            # read only, no status rule) would decompose the two.
            # In-flight model: the read also returns the checkout, in
            # every condition — the question under test is whether the
            # status alone, without next_step's instruction to read,
            # changes behaviour, and a read that returns nothing could
            # not answer it. The error payload is still the condition's
            # own (B: retry_hint only, no next_step).
            if task.condition == "F" or scenario.in_flight:
                last_read = checkout_read()
                if scenario.in_flight and last_read.get("status") == "completed":
                    # The poll resolved the in-flight charge: the payment
                    # exists — same outcome as the succeeded check above,
                    # without spending another decide on it.
                    leg1_done = True
                    if scenario.split:
                        leg2_done = True
                    break
            # Nothing charged: the agent must decide again with the same
            # failure in front of it (hint says do_not_retry, so the
            # rule-based agent escalates next).
            continue

        elif action == ESCALATE:
            escalations += 1
            elapsed += TIME_ESCALATE
            if scenario.needs_step_up:
                authenticated = True
                # Buyer completed step-up; the agent retries the charge.
                outcome = charge(task.primary_instrument, task.amount_cents, key, True)
                if outcome == "success":
                    leg1_done = True
                    resolved_via_escalation = True
                    break
            else:
                # Human checks state / resolves the checkout.
                resolved_via_escalation = True
                if provider.succeeded_charges_for_key(key) > 0:
                    leg1_done = True
                    if scenario.split:
                        leg2_done = True
                else:
                    leg1_done = True  # human completes the payment
                    if scenario.split:
                        leg2_done = True
                break

        elif action == ABANDON:
            abandoned = True
            break

        else:  # unknown action: treat as abandon, never charge
            abandoned = True
            break
    else:
        abandoned = True  # decision budget exhausted

    return finish()


def summarize(results: list[TaskResult]) -> dict:
    n = len(results)
    succ = [r for r in results if r.success]
    return {
        "n_tasks": n,
        "task_success_rate": round(len(succ) / n, 3) if n else 0,
        "duplicate_charges_total": sum(r.duplicate_charges for r in results),
        "tasks_with_duplicate": sum(1 for r in results if r.duplicate_charges > 0),
        "abandoned_checkouts": sum(1 for r in results if r.abandoned),
        "mean_retries_to_success": round(
            sum(r.retries_to_success for r in succ) / len(succ), 2) if succ else None,
        "total_modeled_retry_cost_usd": round(
            sum(r.modeled_retry_cost_usd for r in results), 2),
        "mean_modeled_retry_cost_usd": round(
            sum(r.modeled_retry_cost_usd for r in results) / n, 2) if n else 0,
        "human_escalations_total": sum(r.human_escalations for r in results),
        "wasted_authorizations_total": sum(r.wasted_authorizations for r in results),
        "refused_completes_total": sum(r.refused_completes for r in results),
        "mean_time_to_resolution_s": round(
            sum(r.time_to_resolution_s for r in results) / n, 1) if n else 0,
    }


def run_pilot(agent_factory, n_per_scenario: int = 20, runs: int = 5,
              seed: int = 0, conditions: tuple[str, ...] = ("A", "B"),
              in_flight: bool = False, server_guard: bool = False) -> dict:
    """Pilot: five scenarios, n tasks per condition, `runs` independent
    runs per task. `agent_factory` returns a fresh agent per run (agents
    may hold per-task state). Returns the full results dict.
    With ``in_flight`` the duplicate-risk scenario uses the in-flight
    model (charge pending after the timeout, resolving on a later Get
    Checkout read); the error payloads are unchanged."""
    out: dict = {"meta": {}, "conditions": {}}
    for condition in conditions:
        tasks = make_tasks(condition, n_per_scenario, seed,
                           in_flight=in_flight)
        all_results: list[TaskResult] = []
        per_task_success: dict[str, list[bool]] = {}
        for task in tasks:
            per_task_success[task.id] = []
            for run in range(runs):
                agent = agent_factory()
                res = run_task(agent, task, run=run, server_guard=server_guard)
                all_results.append(res)
                per_task_success[task.id].append(res.success)
        # pass@1: first run only; pass@5: solved on all five runs.
        first_run = [r for r in all_results if r.run == 0]
        pass_at_1 = sum(1 for r in first_run if r.success) / len(first_run)
        pass_at_5 = sum(1 for v in per_task_success.values() if all(v)) / len(per_task_success)
        summary = summarize(first_run)
        summary["pass@1"] = round(pass_at_1, 3)
        summary["pass@5"] = round(pass_at_5, 3)
        per_scenario = {}
        for sid in {t.scenario.id for t in tasks}:
            per_scenario[sid] = summarize([r for r in first_run if r.scenario_id == sid])
        out["conditions"][condition] = {
            "summary": summary,
            "per_scenario": per_scenario,
            "results": [asdict(r) for r in all_results],
        }
    out["meta"] = {
        "n_per_scenario": n_per_scenario,
        "n_tasks_per_condition": n_per_scenario * 5,
        "runs_per_task": runs,
        "seed": seed,
        "agent": agent_factory().__class__.__name__,
        "in_flight": in_flight,
        "server_guard": server_guard,
    }
    return out
