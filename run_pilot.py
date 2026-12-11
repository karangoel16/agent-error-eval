#!/usr/bin/env python3
"""Run the pilot: five scenarios, 20 tasks per condition, 5 runs per task.

Usage:
    python3 run_pilot.py [--n 20] [--runs 5] [--seed 0]
                         [--out error_eval/results/pilot_results.json]

Writes the full results JSON (per-task results for all runs, per-scenario
and per-condition summaries) and prints a compact table.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from error_eval.agent import RuleBasedAgent
from error_eval.runner import run_pilot


_CONDITION_LABELS = {
    "A": "today's errors: prose + code, no retry guidance",
    "B": "RFC 9457 + retry_hint only",
    "C": "B + next_step (get_checkout), UCP #1179",
    "D": "B + next_step v2 (post-read clause), Business-authored",
    "E": "B + action-only next_step, platform renders instruction",
    "F": "D + checkout-shaped read + status-keyed post-read rule, UCP #1179",
}


def _print_table(results: dict) -> None:
    for cond in results["conditions"]:
        s = results["conditions"][cond]["summary"]
        print(f"\nCondition {cond} ({_CONDITION_LABELS.get(cond, cond)})")
        print(f"  tasks: {s['n_tasks']}  pass@1: {s['pass@1']}  pass@5: {s['pass@5']}  "
              f"success: {s['task_success_rate']}")
        print(f"  duplicate charges: {s['duplicate_charges_total']} "
              f"(in {s['tasks_with_duplicate']} tasks)  "
              f"abandoned: {s['abandoned_checkouts']}  "
              f"escalations: {s['human_escalations_total']}  "
              f"wasted auths: {s['wasted_authorizations_total']}")
        print(f"  mean retries to success: {s['mean_retries_to_success']}  "
              f"total modeled retry cost: ${s['total_modeled_retry_cost_usd']}  "
              f"mean time to resolution: {s['mean_time_to_resolution_s']}s")
        for sid, ps in results["conditions"][cond]["per_scenario"].items():
            print(f"    {sid:20s} success {ps['task_success_rate']:.2f}  "
                  f"dups {ps['duplicate_charges_total']}  "
                  f"abandoned {ps['abandoned_checkouts']}  "
                  f"escalations {ps['human_escalations_total']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=20, help="tasks per scenario per condition")
    ap.add_argument("--runs", type=int, default=5, help="independent runs per task")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conditions", default="A,B,C",
                    help="comma-separated conditions to run, e.g. A,B,C")
    ap.add_argument("--inflight", action="store_true",
                    help="use the in-flight model for duplicate risk "
                         "(charge pending after the timeout, resolving "
                         "on a later Get Checkout read)")
    ap.add_argument("--out", default="error_eval/results/pilot_results.json")
    args = ap.parse_args()

    conditions = tuple(c.strip() for c in args.conditions.split(",") if c.strip())
    results = run_pilot(lambda: RuleBasedAgent(), n_per_scenario=args.n,
                        runs=args.runs, seed=args.seed, conditions=conditions,
                        in_flight=args.inflight)
    results["meta"]["pilot_agent"] = "RuleBasedAgent (deterministic; validates harness mechanics only)"
    out = HERE / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out}")
    _print_table(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
