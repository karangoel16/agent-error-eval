#!/usr/bin/env python3
"""Run the pilot with a real OpenAI model.

Usage:
    python3 run_llm.py --model gpt-4o-mini [--temperature 0] [--n 20]
                       [--runs 5] [--seed 0]
                       [--out error_eval/results/llm_<model>_results.json]
    python3 run_llm.py --list-models

Same task set, seeds, and conditions as run_pilot.py; only the agent
changes (real model instead of the rule-based agent). Model and
temperature are recorded in the results meta. The results file's
pass@5 label carries tau-bench pass^5 semantics (solved on ALL five
independent runs) — see runner.py.

The API key is never read from the workspace: OpenAIAdapter applies
the ``custom.openai`` dynamic-credential surrogate to each request.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from error_eval.openai_adapter import OpenAIAdapter, list_models
from error_eval.runner import run_pilot
from run_pilot import _print_table


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=None, help="OpenAI model id")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=20, help="tasks per scenario per condition")
    ap.add_argument("--runs", type=int, default=5, help="independent runs per task")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conditions", default="A,B",
                    help="comma-separated conditions to run, e.g. A,B or C")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-tokens", type=int, default=64)
    args = ap.parse_args()

    if args.list_models:
        for model_id in list_models():
            print(model_id)
        return 0

    if not args.model:
        ap.error("--model is required (or use --list-models to see choices)")

    out = args.out or f"error_eval/results/llm_{args.model}_results.json"
    adapters: list[OpenAIAdapter] = []

    def factory():
        adapter = OpenAIAdapter(args.model, temperature=args.temperature,
                                max_tokens=args.max_tokens)
        adapters.append(adapter)
        return adapter

    conditions = tuple(c.strip() for c in args.conditions.split(",") if c.strip())
    if not conditions:
        ap.error("--conditions must name at least one condition")
    if any(c not in ("A", "B", "C") for c in conditions):
        ap.error("--conditions must be a subset of A,B,C")

    results = run_pilot(factory, n_per_scenario=args.n,
                        runs=args.runs, seed=args.seed, conditions=conditions)
    results["meta"]["pilot_agent"] = "OpenAIAdapter (real model)"
    results["meta"]["provider"] = "openai"
    results["meta"]["model"] = args.model
    results["meta"]["temperature"] = args.temperature
    if "C" in conditions:
        results["meta"]["condition_c"] = (
            "B + fault_scope on split_payment only"
        )
    results["meta"]["pass@5_semantics"] = (
        "tau-bench pass^5: fraction of tasks solved on ALL runs "
        "(the results key is labelled pass@5 by the runner)"
    )
    results["meta"]["llm_calls_total"] = sum(a.calls for a in adapters)
    results["meta"]["llm_errors_total"] = sum(a.errors for a in adapters)
    results["meta"]["llm_parse_failures_total"] = sum(
        a.parse_failures for a in adapters)
    out_path = HERE / out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out_path}")
    _print_table(results)
    print(f"\nLLM calls: {results['meta']['llm_calls_total']}  "
          f"errors: {results['meta']['llm_errors_total']}  "
          f"parse failures: {results['meta']['llm_parse_failures_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
