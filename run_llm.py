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

Checkpointing: after each condition finishes its runs, its results
are written to a per-condition checkpoint file next to the output
(e.g. ``<out>.checkpoint_A.json``). If the run is killed, completed
conditions survive. Re-running the same command resumes: a checkpoint
is reused only when its recorded run parameters (model, temperature,
n, runs, seed, max_tokens) match this invocation exactly; otherwise
it is ignored and the condition re-runs. A resumed run produces the
same final file as an uninterrupted run. If the harness code itself
changes (payloads, prompts, runner), delete the checkpoint files
before re-running — parameter matching does not detect code changes.
Checkpoint writes are atomic (temp file + rename) so a kill mid-write
cannot leave a torn checkpoint behind.

The API key is never read from the workspace: OpenAIAdapter applies
the ``custom.openai`` dynamic-credential surrogate to each request.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from error_eval.openai_adapter import OpenAIAdapter, list_models
from error_eval.runner import run_pilot
from run_pilot import _print_table

CHECKPOINT_VERSION = 1


def _checkpoint_path(out_path: Path, condition: str) -> Path:
    """Per-condition checkpoint next to the final output file."""
    return out_path.with_name(
        f"{out_path.stem}.checkpoint_{condition}{out_path.suffix}")


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _adapter_totals(adapters: list[OpenAIAdapter]) -> tuple[int, int, int]:
    return (
        sum(a.calls for a in adapters),
        sum(a.errors for a in adapters),
        sum(a.parse_failures for a in adapters),
    )


def _read_checkpoint(path: Path, params: dict) -> dict | None:
    """Load a checkpoint only if it matches this invocation's params."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if data.get("checkpoint_version") != CHECKPOINT_VERSION:
        return None
    if data.get("params") != params:
        return None
    if "data" not in data or "condition" not in data:
        return None
    if data["condition"] not in data["data"].get("conditions", {}):
        return None
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=None, help="OpenAI model id")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=20, help="tasks per scenario per condition")
    ap.add_argument("--runs", type=int, default=5, help="independent runs per task")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conditions", default="A,B,C",
                    help="comma-separated conditions to run, e.g. A,B,C")
    ap.add_argument("--inflight", action="store_true",
                    help="use the in-flight model for duplicate risk: the "
                         "charge is pending after the timeout "
                         "(complete_in_progress) and a later Get Checkout "
                         "read resolves it to completed. Payloads unchanged.")
    ap.add_argument("--server-guard", action="store_true",
                    help="refuse a new Complete (backup-instrument switch) "
                         "while a charge is pending: no new payment, "
                         "checkout unchanged, current checkout returned "
                         "with a recoverable error (UCP #1105)")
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
    if any(c not in ("A", "B", "C", "D", "E", "F") for c in conditions):
        ap.error("--conditions must be a subset of A,B,C,D,E,F")

    out_path = HERE / out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    params = {
        "model": args.model,
        "temperature": args.temperature,
        "n": args.n,
        "runs": args.runs,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "in_flight": args.inflight,
        "server_guard": args.server_guard,
    }

    results: dict = {"meta": {}, "conditions": {}}
    total_calls = total_errors = total_parse_failures = 0

    for condition in conditions:
        ckpt_path = _checkpoint_path(out_path, condition)
        ckpt = _read_checkpoint(ckpt_path, params)
        if ckpt is not None:
            print(f"Condition {condition}: loaded checkpoint {ckpt_path}")
            results["conditions"][condition] = ckpt["data"]["conditions"][condition]
            if not results["meta"]:
                results["meta"] = ckpt["data"]["meta"]
            total_calls += ckpt["llm_calls"]
            total_errors += ckpt["llm_errors"]
            total_parse_failures += ckpt["llm_parse_failures"]
            continue

        before = _adapter_totals(adapters)
        cond_results = run_pilot(factory, n_per_scenario=args.n,
                                 runs=args.runs, seed=args.seed,
                                 conditions=(condition,),
                                 in_flight=args.inflight,
                                 server_guard=args.server_guard)
        after = _adapter_totals(adapters)
        cond_calls = after[0] - before[0]
        cond_errors = after[1] - before[1]
        cond_parse = after[2] - before[2]
        results["conditions"][condition] = cond_results["conditions"][condition]
        if not results["meta"]:
            results["meta"] = cond_results["meta"]
        total_calls += cond_calls
        total_errors += cond_errors
        total_parse_failures += cond_parse

        ckpt_doc = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "condition": condition,
            "params": params,
            "llm_calls": cond_calls,
            "llm_errors": cond_errors,
            "llm_parse_failures": cond_parse,
            "data": cond_results,
        }
        _atomic_write(ckpt_path, json.dumps(ckpt_doc, indent=2))
        print(f"Condition {condition}: checkpoint written to {ckpt_path} "
              f"({cond_calls} calls)")

    results["meta"]["pilot_agent"] = "OpenAIAdapter (real model)"
    results["meta"]["provider"] = "openai"
    results["meta"]["model"] = args.model
    results["meta"]["temperature"] = args.temperature
    if "C" in conditions:
        results["meta"]["condition_c"] = (
            "B + next_step (get_checkout) on every payment_failed error, "
            "UCP #1179"
        )
    if "D" in conditions:
        results["meta"]["condition_d"] = (
            "B + next_step v2 (get_checkout + post-read clause: charged "
            "-> stop, nothing charged -> proceed as the error requires), "
            "Business-authored instruction text"
        )
    if "E" in conditions:
        results["meta"]["condition_e"] = (
            "B + action-only next_step ({\"action\": \"get_checkout\"}, "
            "no instruction on the wire); the platform renders the "
            "instruction from the action using a fixed template equal "
            "to the v2 text (llm_adapter.PLATFORM_ACTION_INSTRUCTIONS), "
            "UCP #1179 williammacarini"
        )
    if "F" in conditions:
        results["meta"]["condition_f"] = (
            "D + checkout-shaped Get Checkout read after check_state "
            "(status, messages, continue_url fed into the next decide; "
            "runner.checkout_read, gated on F so A-E stay comparable) "
            "+ status-keyed post-read rule in next_step (act on the "
            "checkout's status, not the error code), UCP #1179 "
            "williammacarini"
        )
    if args.inflight:
        results["meta"]["in_flight_model"] = (
            "Duplicate-risk timeout leaves the charge pending "
            "(complete_in_progress), not settled: a Get Checkout read "
            "first returns complete_in_progress and a second poll "
            "resolves it to completed (the charge exists). Same-key "
            "resubmission while pending returns the in-flight timeout "
            "and records no new charge; any pending charge settles at "
            "scoring time, so a duplicate is observed even if the agent "
            "never polled. The Get Checkout read returns the checkout "
            "in every condition on this model (the status alone is what "
            "is under test); the error payloads are unchanged "
            "(condition B: retry_hint only, no next_step), UCP #1179"
        )
    if args.server_guard:
        results["meta"]["server_guard_model"] = (
            "A new Complete during complete_in_progress, other than "
            "the identical same-key retry, is refused: no new payment "
            "starts, the checkout is unchanged, and the current "
            "checkout returns with a recoverable error (UCP #1105, "
            "williammacarini). Refused calls count as attempts and "
            "are tallied as refused_completes."
        )
    results["meta"]["pass@5_semantics"] = (
        "tau-bench pass^5: fraction of tasks solved on ALL runs "
        "(the results key is labelled pass@5 by the runner)"
    )
    results["meta"]["llm_calls_total"] = total_calls
    results["meta"]["llm_errors_total"] = total_errors
    results["meta"]["llm_parse_failures_total"] = total_parse_failures
    _atomic_write(out_path, json.dumps(results, indent=2))
    print(f"Wrote {out_path}")
    _print_table(results)
    print(f"\nLLM calls: {results['meta']['llm_calls_total']}  "
          f"errors: {results['meta']['llm_errors_total']}  "
          f"parse failures: {results['meta']['llm_parse_failures_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
