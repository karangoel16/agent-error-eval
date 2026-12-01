#!/usr/bin/env python3
"""Paired analysis of one pilot results file.

Reads the JSON written by run_pilot.py / run_llm.py and prints what the
paper can claim, with the statistics that back it:

- per-condition success, duplicate charges, escalations, abandonments
- the paired A-vs-B table on first-run outcomes (each (scenario, index)
  task exists in both conditions with identical amounts, instruments
  and windows — only the error payload differs), with McNemar's exact
  test and a 95% Wald interval for the success-rate difference
- per-scenario success rates, A vs B
- LLM call / error / parse-failure counts (missing on runs made before
  run_llm.py recorded them; calls are then recomputed from the recorded
  action lists, one call per decision)

Usage:
    python3 analyze_pilot.py error_eval/results/llm_gpt-4o-mini_results.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value. b = A fail / B success,
    c = A success / B fail. Under H0, b ~ Binomial(b + c, 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_diff_ci(b: int, c: int, n: int) -> tuple[float, float, float]:
    """Difference in success rates (B - A) with a 95% Wald interval.
    Variance of the paired difference uses the discordant cells only."""
    d = (b - c) / n
    se = math.sqrt(b + c) / n if n else 0.0
    return d, d - 1.96 * se, d + 1.96 * se


def main() -> int:
    path = Path(sys.argv[1])
    data = json.loads(path.read_text())
    meta = data["meta"]
    print(f"model: {meta.get('model', meta.get('agent'))}  "
          f"temperature: {meta.get('temperature', 'n/a')}  "
          f"seed: {meta.get('seed')}  runs/task: {meta.get('runs_per_task')}")

    first: dict[str, dict[str, dict]] = {}
    for cond in ("A", "B"):
        rows = [r for r in data["conditions"][cond]["results"] if r["run"] == 0]
        s = data["conditions"][cond]["summary"]
        print(f"\nCondition {cond}: n={s['n_tasks']}  success {s['task_success_rate']}  "
              f"pass@1 {s['pass@1']}  pass@5 {s['pass@5']}  "
              f"duplicate charges {s['duplicate_charges_total']}  "
              f"escalations {s['human_escalations_total']}  "
              f"abandoned {s['abandoned_checkouts']}")
        for r in rows:
            key = (r["scenario_id"], r["task_id"].rsplit("-", 1)[-1])
            first.setdefault(cond, {})[key] = r

    keys = sorted(set(first["A"]) & set(first["B"]))
    a = b = c = d = 0
    for key in keys:
        sa, sb = first["A"][key]["success"], first["B"][key]["success"]
        if sa and sb:
            a += 1
        elif not sa and sb:
            b += 1
        elif sa and not sb:
            c += 1
        else:
            d += 1
    n = len(keys)
    diff, lo, hi = paired_diff_ci(b, c, n)
    print(f"\nPaired tasks (run 0): n={n}  both succeed {a}  "
          f"A-only {c}  B-only {b}  both fail {d}")
    print(f"Success-rate difference (B - A): {diff:+.3f}  "
          f"95% CI [{lo:+.3f}, {hi:+.3f}]  "
          f"McNemar exact p = {mcnemar_exact(b, c):.4f}")

    print("\nPer-scenario success (A vs B, run 0):")
    for sid in sorted({k[0] for k in keys}):
        sa = sum(1 for k in keys if k[0] == sid and first["A"][k]["success"])
        sb = sum(1 for k in keys if k[0] == sid and first["B"][k]["success"])
        m = sum(1 for k in keys if k[0] == sid)
        print(f"  {sid:20s} A {sa}/{m}  B {sb}/{m}")

    calls = meta.get("llm_calls_total")
    if calls is None:
        calls = sum(len(r["actions"])
                    for cond in ("A", "B")
                    for r in data["conditions"][cond]["results"])
        print(f"\nLLM calls (recomputed from action lists): {calls}")
    else:
        print(f"\nLLM calls: {calls}")
    print(f"LLM errors: {meta.get('llm_errors_total', 'not recorded for this run')}")
    print(f"LLM parse failures: "
          f"{meta.get('llm_parse_failures_total', 'not recorded for this run')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
